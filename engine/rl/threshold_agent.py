"""
engine/rl/threshold_agent.py
──────────────────────────────
Reinforcement Learning agent that adaptively sets the fraud detection threshold.

The agent observes 11 context features (time, volume, threat level, etc.)
and outputs an optimal threshold between 0.3 and 0.95.

Training: PPO via Stable Baselines3
Inference: <0.1ms (3-layer MLP)

Usage:
    # Train
    python engine/rl/threshold_agent.py --train --timesteps 300000

    # Test
    python engine/rl/threshold_agent.py --test
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

PROJECT_ROOT  = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

RL_MODEL_PATH = os.path.join(PROJECT_ROOT, "engine", "rl", "threshold_policy.zip")


# ── Environment ───────────────────────────────────────────────────────────────

try:
    import gymnasium as gym
    from gymnasium import spaces

    class FraudThresholdEnv(gym.Env):
        """
        Custom Gymnasium environment.

        State (11 features):
          0  current_hour_sin      (cyclical encoding of hour)
          1  current_hour_cos
          2  day_of_week_sin       (cyclical encoding of weekday)
          3  day_of_week_cos
          4  tx_volume_norm        (transactions in last 5 min, normalized)
          5  avg_fraud_score       (mean fraud score in last 5 min)
          6  false_positive_rate   (FPR in last hour)
          7  active_ring_count     (detected rings in last 10 min)
          8  new_account_ratio     (fraction of txs from new accounts)
          9  model_confidence_var  (variance of fraud scores — low = model uncertain)
          10 recent_fraud_loss_norm (normalized ₹ lost in last hour)

        Action: threshold ∈ [0.30, 0.95]  (continuous)

        Reward:
          +10 per true positive  (caught fraud)
          +0.1 per true negative (allowed legitimate)
          -1   per false positive (blocked legitimate)
          -50  per false negative (missed fraud)
        """

        metadata = {"render_modes": []}

        def __init__(self, fraud_scores_path: str = None):
            super().__init__()
            self.observation_space = spaces.Box(
                low=-3.0, high=3.0, shape=(11,), dtype=np.float32
            )
            self.action_space = spaces.Box(
                low=0.30, high=0.95, shape=(1,), dtype=np.float32
            )

            # Load pre-computed fraud scores for simulation
            self._scores = self._load_scores(fraud_scores_path)
            self._cursor  = 0
            self._episode_len = 2000
            self._step    = 0

            # Running state
            self._fp_count = 0
            self._fn_count = 0
            self._tp_count = 0
            self._tn_count = 0
            self._recent_scores = []
            self._ring_count    = 0

        def _load_scores(self, path: Optional[str]):
            """Load fraud scores from CSV or generate synthetic ones."""
            if path and os.path.exists(path):
                import pandas as pd
                df = pd.read_csv(path)
                return df[["fraud_score", "is_fraud"]].values.astype(np.float32)

            # Synthetic: 98% legitimate (score ~ 0.1) + 2% fraud (score ~ 0.75)
            n = 100_000
            is_fraud  = np.random.rand(n) < 0.02
            scores    = np.where(
                is_fraud,
                np.clip(np.random.normal(0.75, 0.15, n), 0, 1),
                np.clip(np.random.normal(0.10, 0.08, n), 0, 1),
            )
            return np.stack([scores, is_fraud.astype(np.float32)], axis=1)

        def _get_state(self) -> np.ndarray:
            import math, time
            t  = time.time()
            hr = (t % 86400) / 3600         # hour of day
            dw = (t % 604800) / 86400       # day of week

            recent = self._recent_scores[-300:] if self._recent_scores else [0.0]
            volume_norm        = min(len(recent) / 300, 1.0)
            avg_score          = float(np.mean(recent))
            score_var          = float(np.var(recent)) if len(recent) > 1 else 0.0
            fp_rate            = self._fp_count / max(self._fp_count + self._tn_count, 1)
            fraud_loss_norm    = min(self._fn_count * 10000 / 1_000_000, 1.0)
            new_acct_ratio     = np.random.uniform(0.05, 0.3)   # simulated

            return np.array([
                math.sin(2 * math.pi * hr / 24),
                math.cos(2 * math.pi * hr / 24),
                math.sin(2 * math.pi * dw / 7),
                math.cos(2 * math.pi * dw / 7),
                volume_norm,
                avg_score,
                fp_rate,
                min(self._ring_count / 10, 1.0),
                new_acct_ratio,
                score_var,
                fraud_loss_norm,
            ], dtype=np.float32)

        def step(self, action):
            threshold = float(np.clip(action[0], 0.30, 0.95))
            reward = 0.0
            n_steps = 100   # process 100 transactions per RL step

            for _ in range(n_steps):
                if self._cursor >= len(self._scores):
                    self._cursor = 0

                score, is_fraud = self._scores[self._cursor]
                self._cursor   += 1
                blocked         = score >= threshold

                self._recent_scores.append(float(score))
                if len(self._recent_scores) > 500:
                    self._recent_scores.pop(0)

                if is_fraud and blocked:
                    reward += 10.0;  self._tp_count += 1
                elif is_fraud and not blocked:
                    reward -= 50.0;  self._fn_count += 1
                elif not is_fraud and blocked:
                    reward -= 1.0;   self._fp_count += 1
                else:
                    reward += 0.1;   self._tn_count += 1

            self._step += 1
            done = self._step >= self._episode_len

            # Simulate occasional ring detections
            if np.random.rand() < 0.01:
                self._ring_count += 1

            return self._get_state(), reward, done, False, {}

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self._step     = 0
            self._fp_count = self._fn_count = self._tp_count = self._tn_count = 0
            self._recent_scores = []
            self._ring_count    = 0
            return self._get_state(), {}

        def render(self): pass

except ImportError:
    FraudThresholdEnv = None


# ── Threshold Agent ───────────────────────────────────────────────────────────

class ThresholdAgent:
    """
    Wraps the trained RL policy for inference.
    Falls back to a rule-based threshold if the RL model isn't trained.
    """

    def __init__(self, model_path: str = RL_MODEL_PATH):
        self._policy = None
        self._model_path = model_path

        if os.path.exists(model_path):
            self._load_policy(model_path)
        else:
            logger.warning(
                f"RL policy not found at {model_path}. "
                "Using rule-based fallback. Run --train to train the agent."
            )

    def _load_policy(self, path: str):
        try:
            from stable_baselines3 import PPO
            self._policy = PPO.load(path)
            logger.success(f"RL threshold agent loaded: {path}")
        except ImportError:
            logger.warning("stable-baselines3 not installed. Using rule-based fallback.")

    def get_threshold(self, context: dict) -> float:
        """
        Get the optimal fraud detection threshold for the current context.

        Args:
            context: dict with keys matching state features

        Returns:
            threshold: float in [0.30, 0.95]
        """
        if self._policy is None:
            return self._rule_based_threshold(context)

        import math, time
        t  = time.time()
        hr = (t % 86400) / 3600
        dw = (t % 604800) / 86400

        obs = np.array([
            math.sin(2 * math.pi * hr / 24),
            math.cos(2 * math.pi * hr / 24),
            math.sin(2 * math.pi * dw / 7),
            math.cos(2 * math.pi * dw / 7),
            min(context.get("tx_volume_5min", 100) / 1000, 1.0),
            context.get("avg_fraud_score",        0.1),
            context.get("false_positive_rate",    0.005),
            min(context.get("active_ring_count",  0) / 10, 1.0),
            context.get("new_account_ratio",      0.1),
            context.get("score_variance",         0.05),
            min(context.get("fraud_loss_norm",    0.0), 1.0),
        ], dtype=np.float32)

        action, _ = self._policy.predict(obs, deterministic=True)
        return float(np.clip(action[0], 0.30, 0.95))

    def _rule_based_threshold(self, context: dict) -> float:
        """Deterministic rule-based fallback threshold."""
        import time
        hour = (time.time() % 86400) / 3600

        base = 0.60

        # Night hours (10 PM – 4 AM): tighten
        if hour >= 22 or hour <= 4:
            base -= 0.10

        # High volume: loosen slightly to reduce FP
        volume = context.get("tx_volume_5min", 100)
        if volume > 5000:
            base += 0.10
        elif volume > 2000:
            base += 0.05

        # Active rings detected: tighten
        rings = context.get("active_ring_count", 0)
        if rings >= 3:
            base -= 0.10
        elif rings >= 1:
            base -= 0.05

        return float(np.clip(base, 0.30, 0.95))


# ── Training ──────────────────────────────────────────────────────────────────

def train_agent(timesteps: int = 300_000):
    if FraudThresholdEnv is None:
        logger.error("gymnasium not installed. pip install gymnasium stable-baselines3")
        return

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
    except ImportError:
        logger.error("stable-baselines3 not installed. pip install stable-baselines3")
        return

    env = FraudThresholdEnv()
    check_env(env, warn=True)

    os.makedirs("engine/rl", exist_ok=True)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs={"net_arch": [64, 64, 32]},  # small and fast
        tensorboard_log="engine/rl/tb_logs",
    )

    logger.info(f"Training RL threshold agent for {timesteps:,} timesteps...")
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(RL_MODEL_PATH)
    logger.success(f"RL agent saved: {RL_MODEL_PATH}")

    # Quick eval
    obs, _ = env.reset()
    for _ in range(10):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        if done:
            obs, _ = env.reset()
        logger.info(f"  Threshold: {action[0]:.3f} | Reward: {reward:.1f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",      action="store_true")
    parser.add_argument("--test",       action="store_true")
    parser.add_argument("--timesteps",  type=int, default=300_000)
    args = parser.parse_args()

    os.makedirs("engine/rl", exist_ok=True)

    if args.train:
        train_agent(args.timesteps)
    elif args.test:
        agent = ThresholdAgent()
        for scenario in [
            {"tx_volume_5min": 100,  "active_ring_count": 0, "avg_fraud_score": 0.1},
            {"tx_volume_5min": 8000, "active_ring_count": 0, "avg_fraud_score": 0.1},
            {"tx_volume_5min": 50,   "active_ring_count": 3, "avg_fraud_score": 0.4},
        ]:
            t = agent.get_threshold(scenario)
            print(f"  Context: {scenario}")
            print(f"  → Threshold: {t:.3f}\n")
    else:
        parser.print_help()

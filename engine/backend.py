"""
engine/backend.py
──────────────────
Dual-runtime fraud detection engine.

Auto-detects NVIDIA CUDA GPU and runs identical Temporal Graph Network (TGN)
+ IncrementalGraph + Fraud DNA + Causal Analysis on either:
  - GPU mode: PyTorch CUDA (RTX 5070) + batched tensor inference (+ cuGraph if on Linux/WSL2)
  - CPU mode: PyTorch CPU / ONNX Runtime + NetworkX IncrementalGraph

The API is IDENTICAL regardless of backend — same method signatures, same outputs.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time
import uuid
import zlib
import math
import asyncio
from dataclasses import dataclass
from typing import Optional, Callable
import numpy as np
import torch
from loguru import logger

from engine.graph.incremental_graph import IncrementalGraph
from engine.model.tgn import FraudTGN
from engine.fraud_dna.extractor import extract_fraud_dna
from engine.fraud_dna.matcher import FraudDNAMatcher, FamilyMatch
from engine.causal.ring_analysis import analyze_ring, CausalAnalysis
from engine.explainer.llm_explainer import AsyncExplainerQueue
from engine.rl.threshold_agent import ThresholdAgent

# Detection thresholds
PROJECT_ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUSPICION_THRESHOLD   = 0.35   # Pre-filter: transactions >= 0.5*this enter GNN
FRAUD_SCORE_THRESHOLD = 0.60   # Default BLOCK threshold (overridden by RL agent)
DNA_RING_MIN_NODES    = 4      # Minimum subgraph size for Fraud DNA + Causal Analysis
BEST_MODEL_PATH       = os.path.join(PROJECT_ROOT, "engine", "model", "fraud_tgn_best.pt")
DEFAULT_TGN_NODES     = 250_000
NUM_NEIGHBORS         = 10


@dataclass
class FraudDecision:
    tx_id:           str
    sender_id:       str
    receiver_id:     str
    amount:          float
    timestamp:       float
    action:          str            # "BLOCK", "ALLOW", "REVIEW"
    fraud_score:     float          # 0.0 -> 1.0
    suspicion:       float          # Rule-based pre-filter score
    gnn_score:       float          # Neural TGN score
    latency_ms:      float
    alert_id:        Optional[str]  = None
    ring_id:         Optional[str]  = None
    dna_match:       Optional[FamilyMatch] = None
    causal_analysis: Optional[CausalAnalysis] = None
    explanation:     Optional[str]  = None
    mode:            str            = "CPU"


class FraudEngine:
    """
    Main entry point. Auto-selects GPU (CUDA) or CPU backend.
    Supports both single-transaction scoring and high-throughput batched scoring.
    """

    def __init__(
        self,
        force_cpu:           bool = False,
        enable_llm:          bool = True,
        llm_model:           str  = "llama3.1:8b",
        gnn_threshold:       float = FRAUD_SCORE_THRESHOLD,
        suspicion_threshold: float = SUSPICION_THRESHOLD,
        on_explanation:      Optional[Callable] = None,
    ):
        self.gnn_threshold       = gnn_threshold
        self.suspicion_threshold = suspicion_threshold
        self.enable_llm          = enable_llm
        self.on_explanation      = on_explanation

        # --- Hardware detection ---
        self.cuda_available = torch.cuda.is_available()
        self.gpu_name       = torch.cuda.get_device_name(0) if self.cuda_available else "None"
        self.gpu_available  = (not force_cpu) and self.cuda_available
        self.device         = torch.device("cuda:0" if self.gpu_available else "cpu")
        self.mode           = "GPU" if self.gpu_available else "CPU"
        logger.info(f"FraudEngine starting in {self.mode} mode (device={self.device}, gpu={self.gpu_name})")

        # --- Shared graph & vector store ---
        self.graph   = IncrementalGraph(window_minutes=30)
        self.matcher = FraudDNAMatcher()
        if self.matcher._n_added == 0:
            self.matcher.add_seed_families()

        # --- Load PyTorch TGN model (runs on self.device: CPU or RTX 5070 CUDA) ---
        self.t0_ref       = time.time()
        self.scaler_mean  = None
        self.scaler_scale = None
        self.tgn_trained  = False
        self.tgn, self.tgn_num_nodes = self._load_tgn_model()
        self.tgn.to(self.device)
        self.tgn.eval()

        # --- Optional RAPIDS cuGraph (Linux/WSL2) & ONNX fallback ---
        self._cugraph = None
        if self.gpu_available:
            self._init_gpu_extras()

        # --- LLM explainer (async, non-blocking) ---
        self.explainer_queue = AsyncExplainerQueue(model=llm_model) if enable_llm else None

        # --- RL threshold agent ---
        self.threshold_agent = ThresholdAgent()
        self._rl_context: dict = {}

        # --- Metrics & alert cooldown ---
        self._n_scored  = 0
        self._n_blocked = 0
        self._n_alerts  = 0
        self._latencies = []
        self._gnn_latencies = []
        self._recent_ring_alerts: dict[str, float] = {}
        self._ring_analysis_cache: dict[str, tuple[float, object, object]] = {}

        logger.success(f"FraudEngine ready ({self.mode} mode · TGN trained={self.tgn_trained})")

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_tgn_model(self) -> tuple[FraudTGN, int]:
        if os.path.exists(BEST_MODEL_PATH):
            try:
                ckpt = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=False)
                state = ckpt["model_state"]
                num_nodes = state["memory.memory"].shape[0]
                model = FraudTGN(
                    num_nodes     = num_nodes,
                    node_feat_dim = 9,
                    edge_feat_dim = 5,
                    memory_dim    = 128,
                    time_dim      = 64,
                    gnn_dim       = 128,
                    n_heads       = 4,
                )
                model.load_state_dict(state)
                if "scaler_mean" in ckpt and "scaler_scale" in ckpt:
                    self.scaler_mean  = np.array(ckpt["scaler_mean"],  dtype=np.float32)
                    self.scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
                self.tgn_trained = True
                logger.success(f"Loaded trained FraudTGN checkpoint ({BEST_MODEL_PATH}, nodes={num_nodes:,})")
                return model, num_nodes
            except Exception as e:
                logger.warning(f"Failed to load {BEST_MODEL_PATH} ({e}). Initializing fresh FraudTGN.")

        model = FraudTGN(
            num_nodes     = DEFAULT_TGN_NODES,
            node_feat_dim = 9,
            edge_feat_dim = 5,
            memory_dim    = 128,
            time_dim      = 64,
            gnn_dim       = 128,
            n_heads       = 4,
        )
        logger.warning("Using untrained FraudTGN weights (run engine/model/train.py to train).")
        return model, DEFAULT_TGN_NODES

    def _init_gpu_extras(self):
        try:
            import cudf
            import cugraph
            self._cudf    = cudf
            self._cugraph = cugraph
            logger.info("RAPIDS cuGraph active")
        except ImportError:
            # Expected on native Windows; PyTorch CUDA handles GPU acceleration
            logger.info(f"Using PyTorch CUDA backend on {self.gpu_name}")

    # ── Feature tensorization (matches dataset.py) ────────────────────────────

    def _encode_id(self, account_id: str) -> int:
        return zlib.crc32(account_id.encode("utf-8")) % self.tgn_num_nodes

    def _build_feature_row(self, node_features: dict) -> np.ndarray:
        row = np.array([
            float(node_features.get("account_age_hrs", 0.0)),
            math.log1p(max(0.0, float(node_features.get("total_sent", 0.0)))),
            math.log1p(max(0.0, float(node_features.get("total_received", 0.0)))),
            min(float(node_features.get("tx_count", 0)) / 100.0, 1.0),
            float(node_features.get("velocity_5m", 0.0)),
            float(node_features.get("velocity_1h", 0.0)),
            float(node_features.get("n_devices", 1)),
            float(node_features.get("suspicion", 0.0)),
            math.log1p(max(0.0, float(node_features.get("amount", 0.0)))),
        ], dtype=np.float32)

        if self.scaler_mean is not None and self.scaler_scale is not None:
            row = (row - self.scaler_mean) / np.where(self.scaler_scale == 0, 1.0, self.scaler_scale)
        return row

    def _build_edge_row(self, tx: dict) -> np.ndarray:
        amt   = math.log1p(max(0.0, float(tx.get("amount", 0.0))))
        dlat  = float(tx.get("receiver_lat", 0.0)) - float(tx.get("sender_lat", 0.0))
        dlon  = float(tx.get("receiver_lon", 0.0)) - float(tx.get("sender_lon", 0.0))
        sess  = min(max(0.0, float(tx.get("session_duration_sec", 30.0))), 300.0)
        cross = 1.0 if tx.get("sender_bank", "") != tx.get("receiver_bank", "") else 0.0
        return np.array([amt, dlat, dlon, sess, cross], dtype=np.float32)

    def _get_neighbor_tensors(self, src_id: str, src_feat_row: np.ndarray) -> tuple:
        state = self.graph._nodes.get(src_id)
        hist  = list(state.recent_neighbors) if state else []
        k     = NUM_NEIGHBORS

        n_ids   = np.zeros((k,), dtype=np.int64)
        n_feats = np.zeros((k, 9), dtype=np.float32)
        n_efeat = np.zeros((k, 5), dtype=np.float32)
        n_times = np.zeros((k,), dtype=np.float32)

        if hist:
            while len(hist) < k:
                hist = [hist[0]] + hist
            hist = hist[-k:]
            for idx, (dst, amt, ts, dlat, dlon, sess, cross) in enumerate(hist):
                n_ids[idx]   = self._encode_id(dst)
                n_feats[idx] = src_feat_row
                n_efeat[idx] = np.array([math.log1p(max(0.0, amt)), dlat, dlon, min(sess, 300.0), cross], dtype=np.float32)
                n_times[idx] = max(0.0, ts - self.t0_ref)

        return n_ids, n_feats, n_efeat, n_times

    @torch.no_grad()
    def _run_tgn_batch(self, items: list[tuple[dict, dict]]) -> tuple[np.ndarray, float]:
        """
        Run a real PyTorch FraudTGN forward pass over a batch of (tx, node_features)
        on self.device (CPU or RTX 5070 CUDA).
        Returns (probabilities, pure_model_ms).
        """
        B = len(items)
        if B == 0:
            return np.zeros((0,), dtype=np.float32), 0.0

        src_ids   = np.empty((B,), dtype=np.int64)
        dst_ids   = np.empty((B,), dtype=np.int64)
        ts_arr    = np.empty((B,), dtype=np.float32)
        src_feats = np.empty((B, 9), dtype=np.float32)
        dst_feats = np.empty((B, 9), dtype=np.float32)
        edge_feats = np.empty((B, 5), dtype=np.float32)
        neigh_ids   = np.empty((B, NUM_NEIGHBORS), dtype=np.int64)
        neigh_feats = np.empty((B, NUM_NEIGHBORS, 9), dtype=np.float32)
        neigh_efeat = np.empty((B, NUM_NEIGHBORS, 5), dtype=np.float32)
        neigh_times = np.empty((B, NUM_NEIGHBORS), dtype=np.float32)

        for i, (tx, nf) in enumerate(items):
            src_ids[i]    = self._encode_id(tx["sender_id"])
            dst_ids[i]    = self._encode_id(tx["receiver_id"])
            ts_arr[i]     = max(0.0, float(tx.get("timestamp", time.time())) - self.t0_ref)
            row           = self._build_feature_row(nf)
            src_feats[i]  = row
            dst_feats[i]  = row
            edge_feats[i] = self._build_edge_row(tx)
            ni, nfe, nef, nt = self._get_neighbor_tensors(tx["sender_id"], row)
            neigh_ids[i]   = ni
            neigh_feats[i] = nfe
            neigh_efeat[i] = nef
            neigh_times[i] = nt

        dev = self.device
        t_src = torch.from_numpy(src_ids).to(dev)
        t_dst = torch.from_numpy(dst_ids).to(dev)
        t_ts  = torch.from_numpy(ts_arr).to(dev)
        t_sf  = torch.from_numpy(src_feats).to(dev)
        t_df  = torch.from_numpy(dst_feats).to(dev)
        t_ef  = torch.from_numpy(edge_feats).to(dev)
        t_ni  = torch.from_numpy(neigh_ids).to(dev)
        t_nf  = torch.from_numpy(neigh_feats).to(dev)
        t_ne  = torch.from_numpy(neigh_efeat).to(dev)
        t_nt  = torch.from_numpy(neigh_times).to(dev)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        tm0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            probs = self.tgn(t_src, t_dst, t_ts, t_sf, t_df, t_ef, t_ni, t_nf, t_ne, t_nt)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        model_ms = (time.perf_counter() - tm0) * 1000
        return probs.float().cpu().numpy().reshape(-1), model_ms

    # ── Single-transaction scoring ────────────────────────────────────────────

    def score_transaction(self, tx: dict) -> FraudDecision:
        """
        Score a single transaction end-to-end (<100ms).
        """
        t0 = time.perf_counter()

        # ── Step 1: Incremental graph update + Basic Goal rules ────────────
        node_features = self.graph.add_transaction(tx)
        suspicion     = node_features.get("suspicion", 0.0)

        # ── Step 2: RL adaptive threshold ─────────────────────────────────
        self._rl_context.update({
            "tx_volume_5min":      node_features.get("velocity_5m", 0) * 60,
            "avg_fraud_score":     suspicion,
            "active_ring_count":   self._n_alerts,
            "new_account_ratio":   0.1,
            "score_variance":      0.05,
            "fraud_loss_norm":     0.0,
            "false_positive_rate": 0.005,
        })
        self.gnn_threshold = self.threshold_agent.get_threshold(self._rl_context)

        # Fast-path early exit for ultra-low-risk normal traffic
        if suspicion < self.suspicion_threshold * 0.45:
            latency_ms = (time.perf_counter() - t0) * 1000
            self._latencies.append(latency_ms)
            self._n_scored += 1
            return FraudDecision(
                tx_id       = tx.get("tx_id", ""),
                sender_id   = tx.get("sender_id", ""),
                receiver_id = tx.get("receiver_id", ""),
                amount      = float(tx.get("amount", 0)),
                timestamp   = float(tx.get("timestamp", 0)),
                action      = "ALLOW",
                fraud_score = round(suspicion * 0.4, 4),
                suspicion   = round(suspicion, 4),
                gnn_score   = 0.0,
                latency_ms  = round(latency_ms, 2),
                mode        = self.mode,
            )

        # ── Step 3: Temporal Graph Network (TGN) neural inference ─────────
        probs, _ = self._run_tgn_batch([(tx, node_features)])
        gnn_prob = float(probs[0])

        # Blend trained neural score + rule signals
        if self.tgn_trained:
            fraud_score = max(suspicion * 0.9, 0.35 * suspicion + 0.65 * gnn_prob)
        else:
            fraud_score = max(suspicion, 0.70 * suspicion + 0.30 * gnn_prob)

        # ── Step 4: Decision ──────────────────────────────────────────────
        if fraud_score >= self.gnn_threshold:
            action = "BLOCK"
        elif fraud_score >= self.gnn_threshold * 0.7:
            action = "REVIEW"
        else:
            action = "ALLOW"

        # ── Step 5: Fraud DNA + Causal Analysis + Async LLM ───────────────
        alert_id  = None
        ring_id   = tx.get("ring_id")
        dna_match = None
        causal    = None

        if action in ("BLOCK", "REVIEW"):
            if action == "BLOCK":
                self._n_blocked += 1
            alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            self._n_alerts += 1

            sender_id = tx.get("sender_id", "")
            dedup_key = ring_id or sender_id
            now_t     = time.time()
            cached    = self._ring_analysis_cache.get(dedup_key)

            if cached and (now_t - cached[0]) < 10.0:
                dna_match, causal = cached[1], cached[2]
            else:
                subgraph = self.graph.get_ego_subgraph(sender_id, hops=2)
                if subgraph.number_of_nodes() > 60:
                    subgraph = self.graph.get_ego_subgraph(sender_id, hops=1)

                if subgraph.number_of_nodes() >= DNA_RING_MIN_NODES:
                    dna       = extract_fraud_dna(subgraph, self.graph._nodes, ring_id)
                    dna_match = self.matcher.best_match(dna.vector)
                    causal    = analyze_ring(subgraph, ring_id, self.graph._nodes)
                    self._ring_analysis_cache[dedup_key] = (now_t, dna_match, causal)

                    if self.enable_llm and self.explainer_queue and (now_t - self._recent_ring_alerts.get(dedup_key, 0.0) >= 15.0):
                        self._recent_ring_alerts[dedup_key] = now_t
                        context = {
                            "alert_id":           alert_id,
                            "ring_id":            ring_id or "DETECTED-RING",
                            "n_nodes":            subgraph.number_of_nodes(),
                            "n_edges":            subgraph.number_of_edges(),
                            "total_volume":       causal.total_volume if causal else 0,
                            "hub_account":        sender_id,
                            "dna_match_name":     dna_match.family_name if dna_match else "Unknown",
                            "dna_similarity":     dna_match.similarity if dna_match else 0.0,
                            "burst_duration_sec": round(dna.metadata["temporal"][0], 1) if dna.metadata.get("temporal") else 0,
                            "n_shared_devices":   node_features.get("shared_device_accts", 1),
                            "ringleaders":        causal.ringleaders if causal else [],
                            "min_intervention":   causal.min_intervention if causal else 0,
                            "disruption_pct":     causal.disruption_at_min if causal else 0,
                            "fraud_score":        fraud_score,
                        }
                        try:
                            loop = asyncio.get_running_loop()
                            if self.on_explanation:
                                self.explainer_queue.register_callback(alert_id, self.on_explanation)
                            loop.create_task(self.explainer_queue.submit(context, alert_id))
                        except RuntimeError:
                            pass

        # ── Step 6: Record latency ────────────────────────────────────────
        latency_ms = (time.perf_counter() - t0) * 1000
        self._latencies.append(latency_ms)
        self._gnn_latencies.append(latency_ms)
        self._n_scored += 1

        return FraudDecision(
            tx_id           = tx.get("tx_id", ""),
            sender_id       = tx.get("sender_id", ""),
            receiver_id     = tx.get("receiver_id", ""),
            amount          = float(tx.get("amount", 0)),
            timestamp       = float(tx.get("timestamp", 0)),
            action          = action,
            fraud_score     = round(fraud_score, 4),
            suspicion       = round(suspicion, 4),
            gnn_score       = round(gnn_prob, 4),
            latency_ms      = round(latency_ms, 2),
            alert_id        = alert_id,
            ring_id         = ring_id,
            dna_match       = dna_match,
            causal_analysis = causal,
            mode            = self.mode,
        )

    # ── High-throughput batched scoring (CPU vs RTX 5070 GPU benchmark) ───────

    def score_batch(self, txs: list[dict], batch_size: int = 512) -> dict:
        """
        High-throughput batched scoring over N transactions.
        Runs full PyTorch TGN forward passes across all transactions in batches
        on self.device (CPU vs RTX 5070 CUDA) so real hardware utilization and
        throughput differences can be observed directly.
        """
        t_start        = time.perf_counter()
        n_total        = len(txs)
        n_blocked      = 0
        n_review       = 0
        total_model_ms = 0.0
        batch_lats     = []
        normal_samples: list[FraudDecision] = []
        ring_samples:   list[FraudDecision] = []

        for offset in range(0, n_total, batch_size):
            chunk = txs[offset:offset + batch_size]
            tb0   = time.perf_counter()

            # Graph update + features
            items = [(tx, self.graph.add_transaction(tx)) for tx in chunk]

            # Real batched TGN inference on CPU or CUDA
            gnn_probs, model_ms = self._run_tgn_batch(items)
            total_model_ms += model_ms

            chunk_ms = (time.perf_counter() - tb0) * 1000
            per_tx_ms = chunk_ms / max(len(chunk), 1)
            batch_lats.append(per_tx_ms)
            self._latencies.append(per_tx_ms)

            for idx, (tx, nf) in enumerate(items):
                susp = nf.get("suspicion", 0.0)
                prob = float(gnn_probs[idx])
                score = max(susp * 0.9, 0.35 * susp + 0.65 * prob) if self.tgn_trained else max(susp, 0.70 * susp + 0.30 * prob)
                if score >= self.gnn_threshold:
                    action = "BLOCK"
                    n_blocked += 1
                    self._n_blocked += 1
                elif score >= self.gnn_threshold * 0.7:
                    action = "REVIEW"
                    n_review += 1
                else:
                    action = "ALLOW"

                self._n_scored += 1
                is_ring = bool(tx.get("ring_id"))
                if is_ring or (idx == 0 and len(normal_samples) < 40):
                    dec = FraudDecision(
                        tx_id       = tx.get("tx_id", ""),
                        sender_id   = tx.get("sender_id", ""),
                        receiver_id = tx.get("receiver_id", ""),
                        amount      = float(tx.get("amount", 0)),
                        timestamp   = float(tx.get("timestamp", 0)),
                        action      = action,
                        fraud_score = round(score, 4),
                        suspicion   = round(susp, 4),
                        gnn_score   = round(prob, 4),
                        latency_ms  = round(per_tx_ms, 3),
                        ring_id     = tx.get("ring_id"),
                        mode        = self.mode,
                    )
                    if is_ring:
                        ring_samples.append(dec)
                    else:
                        normal_samples.append(dec)

        total_ms  = (time.perf_counter() - t_start) * 1000
        tps       = n_total / max(total_ms / 1000.0, 1e-6)
        model_tps = n_total / max(total_model_ms / 1000.0, 1e-6)

        return {
            "mode":         self.mode,
            "device":       str(self.device),
            "gpu_name":     self.gpu_name if self.gpu_available else "CPU",
            "n_total":      n_total,
            "n_blocked":    n_blocked,
            "n_review":     n_review,
            "total_ms":     round(total_ms, 1),
            "model_ms":     round(total_model_ms, 1),
            "per_tx_ms":    round(total_ms / max(n_total, 1), 3),
            "batch_p50_ms": round(float(np.percentile(batch_lats, 50)), 3) if batch_lats else 0.0,
            "tps":          round(tps, 1),
            "model_tps":    round(model_tps, 1),
            "samples":      normal_samples + ring_samples,
        }

    # ── Metrics & Mode Toggle ─────────────────────────────────────────────────

    def get_metrics(self) -> dict:
        lat = self._latencies[-1000:] if self._latencies else [0.0]
        gnn_lat = self._gnn_latencies[-300:] if self._gnn_latencies else []
        return {
            "mode":           self.mode,
            "device":         str(self.device),
            "gpu_name":       self.gpu_name,
            "tgn_trained":    self.tgn_trained,
            "threshold":      round(self.gnn_threshold, 3),
            "n_scored":       self._n_scored,
            "n_blocked":      self._n_blocked,
            "n_alerts":       self._n_alerts,
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
            "gnn_p50_ms":     round(float(np.percentile(gnn_lat, 50)), 2) if gnn_lat else None,
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            "latency_p99_ms": round(float(np.percentile(lat, 99)), 2),
            "graph_stats":    self.graph.stats(),
            "dna_stats":      self.matcher.stats(),
        }

    def toggle_mode(self, force_cpu: bool):
        """Live toggle between CPU and RTX 5070 CUDA GPU modes."""
        if force_cpu:
            self.gpu_available = False
            self.device        = torch.device("cpu")
            self.mode          = "CPU"
        else:
            self.gpu_available = self.cuda_available
            self.device        = torch.device("cuda:0" if self.gpu_available else "cpu")
            self.mode          = "GPU" if self.gpu_available else "CPU"

        self.tgn.to(self.device)
        if force_cpu and self.cuda_available:
            torch.cuda.empty_cache()
        logger.info(f"Switched FraudEngine to {self.mode} mode (device={self.device})")

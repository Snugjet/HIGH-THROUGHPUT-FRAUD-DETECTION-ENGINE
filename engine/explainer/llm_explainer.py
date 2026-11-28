"""
engine/explainer/llm_explainer.py
───────────────────────────────────
Local LLM-powered fraud explanation via Ollama.

Runs ASYNC and NON-BLOCKING — the fraud decision is never delayed.
The explanation is generated after the block/allow and attached to the alert.

Requirements:
    ollama serve          (run in background)
    ollama pull llama3.1:8b   (or phi3:mini for lower VRAM)
"""

import asyncio
import httpx
import json
import time
from dataclasses import dataclass
from typing import Optional
from loguru import logger

OLLAMA_URL   = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1:8b"   # swap to "phi3:mini" for 2.5GB VRAM
TIMEOUT_SEC  = 15
_OLLAMA_OFFLINE_UNTIL = 0.0     # Avoid 2s TCP timeout per alert when Ollama is offline


@dataclass
class FraudExplanation:
    alert_id:   str
    model_used: str
    text:       str
    latency_ms: float
    generated_at: float


SYSTEM_PROMPT = """You are an expert UPI fraud analyst for a major Indian payment network.
Given structured detection context, write a concise 4-6 sentence fraud alert report.
Be specific, use the data provided, mention rupee amounts and account IDs.
End with a clear recommended action. Write in plain English for human analysts."""


def _build_prompt(context: dict) -> str:
    """Build a structured prompt from detection context."""
    ring_size    = context.get("n_nodes", "?")
    n_edges      = context.get("n_edges", "?")
    volume       = context.get("total_volume", 0)
    hub_account  = context.get("hub_account", "Unknown")
    dna_match    = context.get("dna_match_name", "Unknown")
    dna_sim      = context.get("dna_similarity", 0) * 100
    burst_secs   = context.get("burst_duration_sec", "?")
    n_devices    = context.get("n_shared_devices", "?")
    ringleaders  = context.get("ringleaders", [])
    min_freeze   = context.get("min_intervention", len(ringleaders))
    disruption   = context.get("disruption_pct", 0) * 100
    fraud_score  = context.get("fraud_score", 0) * 100
    ring_id      = context.get("ring_id", "UNKNOWN")
    alert_id     = context.get("alert_id", "ALT-?")

    ringleader_str = ", ".join(ringleaders[:3]) if ringleaders else "Unknown"

    return f"""Detection Alert ID: {alert_id}

RING OVERVIEW:
- Ring ID: {ring_id}
- Scale: {ring_size} accounts, {n_edges} transactions
- Total volume at risk: ₹{volume:,.2f}
- Burst window: {burst_secs} seconds
- Fraud score: {fraud_score:.1f}%

PATTERN MATCH:
- DNA Family: {dna_match}
- Similarity: {dna_sim:.1f}%

BEHAVIORAL SIGNALS:
- Shared devices across ring accounts: {n_devices}
- Central hub account: {hub_account}

INTERVENTION:
- Ringleaders (highest causal impact): {ringleader_str}
- Freeze {min_freeze} account(s) → {disruption:.0f}% ring disruption

Write the fraud alert report now:"""


async def generate_explanation_async(
    context: dict,
    alert_id: str,
    model: str = DEFAULT_MODEL,
) -> FraudExplanation:
    """
    Async: generate a fraud explanation using the local Ollama LLM.
    Does NOT block the main fraud-scoring pipeline.
    """
    global _OLLAMA_OFFLINE_UNTIL
    start = time.perf_counter()
    prompt = _build_prompt(context)

    def _fallback_text() -> str:
        return (
            f"Ring {context.get('ring_id', '?')} ({context.get('n_nodes', '?')} accounts, "
            f"₹{context.get('total_volume', 0):,.0f} volume): matched '{context.get('dna_match_name', 'Unknown')}' "
            f"at {context.get('dna_similarity', 0)*100:.1f}% DNA similarity. "
            f"Freeze {context.get('min_intervention', 1)} causal hub(s): "
            f"{', '.join(context.get('ringleaders', [])[:3])} for {context.get('disruption_pct', 0)*100:.0f}% ring disruption."
        )

    if time.time() < _OLLAMA_OFFLINE_UNTIL:
        return FraudExplanation(
            alert_id=alert_id, model_used="rule-summary (Ollama offline)",
            text=_fallback_text(), latency_ms=round((time.perf_counter() - start) * 1000, 1),
            generated_at=time.time(),
        )

    payload = {
        "model":  model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 200,
            "top_p": 0.9,
        },
    }

    text = ""
    model_used = model
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SEC) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            text = data.get("response", "").strip()
    except httpx.ConnectError:
        _OLLAMA_OFFLINE_UNTIL = time.time() + 30.0
        model_used = "rule-summary (Ollama offline)"
        text = _fallback_text()
        logger.warning("Ollama not running — using instant fallback summary for 30s.")
    except Exception as e:
        text = f"[Explanation generation failed: {e}]"
        logger.error(f"LLM error: {e}")

    latency_ms = (time.perf_counter() - start) * 1000

    return FraudExplanation(
        alert_id     = alert_id,
        model_used   = model_used,
        text         = text,
        latency_ms   = round(latency_ms, 1),
        generated_at = time.time(),
    )


class AsyncExplainerQueue:
    """
    Non-blocking explanation queue.
    Accepts explanation jobs and runs them in the background.
    When done, calls the provided callback with the FraudExplanation.
    """

    def __init__(self, model: str = DEFAULT_MODEL, max_concurrent: int = 3):
        self.model          = model
        self.semaphore      = asyncio.Semaphore(max_concurrent)
        self._callbacks     = {}

    def register_callback(self, alert_id: str, callback):
        """Register a function to call when explanation is ready."""
        self._callbacks[alert_id] = callback

    async def submit(self, context: dict, alert_id: str):
        """
        Submit an explanation job. Returns immediately.
        The callback is called when the LLM finishes.
        """
        asyncio.create_task(self._run(context, alert_id))

    async def _run(self, context: dict, alert_id: str):
        async with self.semaphore:
            explanation = await generate_explanation_async(context, alert_id, self.model)
            cb = self._callbacks.pop(alert_id, None)
            if cb:
                await cb(explanation)

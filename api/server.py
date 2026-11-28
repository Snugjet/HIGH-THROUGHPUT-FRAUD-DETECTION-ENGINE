"""
api/server.py
──────────────
FastAPI WebSocket server.

Endpoints:
  GET  /              -> health check
  GET  /metrics       -> engine metrics JSON
  POST /toggle        -> toggle CPU/GPU mode
  POST /transaction   -> score a single transaction (REST)
  POST /inject_ring   -> inject a 3-phase ring (WARMING -> FORMING -> BURST)
  POST /live_stream   -> toggle continuous background transaction stream
  POST /stress_test   -> run high-throughput batched benchmark on CPU or RTX 5070 GPU
  WS   /stream        -> real-time transaction + alert + explanation stream to dashboard
"""

import asyncio
import json
import time
import random
import sys
import os
from typing import Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from loguru import logger

from engine.backend import FraudEngine, FraudDecision
from data.simulator import FraudRingGenerator, AccountPool, make_normal_tx

# ── App setup ─────────────────────────────────────────────────────────────────

app    = FastAPI(title="High-Throughput Fraud Detection Engine", version="1.2.0")
engine: Optional[FraudEngine] = None
kafka_connected: bool = False
live_stream_enabled: bool = False
_live_stream_tps: int = 25
_rule_counters = {"velocity": 0, "pairings": 0, "bot_sessions": 0}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHBOARD_DIR = os.path.join(PROJECT_ROOT, "dashboard")
if os.path.exists(DASHBOARD_DIR):
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")


# ── WebSocket connection manager ──────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, data: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


# ── Pydantic models ───────────────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    tx_id:                str
    sender_id:            str
    receiver_id:          str
    amount:               float
    timestamp:            float
    sender_bank:          str = "UNKNOWN"
    receiver_bank:        str = "UNKNOWN"
    sender_device:        str = "UNKNOWN"
    sender_lat:           float = 0.0
    sender_lon:           float = 0.0
    receiver_lat:         float = 0.0
    receiver_lon:         float = 0.0
    session_duration_sec: float = 30.0
    is_fraud:             bool = False
    ring_id:              Optional[str] = None


class ToggleRequest(BaseModel):
    force_cpu: bool


class StressRequest(BaseModel):
    n_tx:       int = 50_000
    batch_size: int = 2048


class RingRequest(BaseModel):
    size:   int  = 20
    warmup: bool = True


class LiveStreamRequest(BaseModel):
    enabled: bool = True
    tps:     int  = 25


# ── Explanation callback ──────────────────────────────────────────────────────

async def on_llm_explanation(explanation):
    await manager.broadcast({
        "type": "explanation",
        "payload": {
            "alert_id":   explanation.alert_id,
            "model_used": explanation.model_used,
            "text":       explanation.text,
            "latency_ms": explanation.latency_ms,
        }
    })


# ── Startup / shutdown ────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global engine
    logger.info("Initializing FraudEngine...")
    engine = FraudEngine(enable_llm=True, on_explanation=on_llm_explanation)
    logger.success(f"Server ready ({engine.mode} mode).")


@app.on_event("shutdown")
async def shutdown():
    if engine and engine.matcher:
        engine.matcher.save()


def _enriched_metrics() -> dict:
    m = engine.get_metrics() if engine else {}
    m["kafka_connected"]     = kafka_connected
    m["live_stream_enabled"] = live_stream_enabled
    m["rule_counters"]       = dict(_rule_counters)
    return m


def _update_rule_counters(tx_dict: dict, decision: FraudDecision):
    if decision.suspicion >= 0.35 or decision.action != "ALLOW":
        if tx_dict.get("session_duration_sec", 30.0) < 5.0:
            _rule_counters["bot_sessions"] += 1
        nf = engine.graph._nodes.get(tx_dict.get("sender_id"))
        if nf and len([t for t in nf.recent_sends if t >= tx_dict.get("timestamp", 0) - 300]) >= 4:
            _rule_counters["velocity"] += 1
        dev = tx_dict.get("sender_device", "")
        if len(engine.graph._device_accounts.get(dev, ())) >= 2:
            _rule_counters["pairings"] += 1


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/")
async def health():
    return {
        "status": "ok",
        "mode": engine.mode if engine else "not_ready",
        "kafka_connected": kafka_connected,
    }


@app.get("/metrics")
async def metrics():
    if not engine:
        return {"error": "engine not initialized"}
    return _enriched_metrics()


@app.post("/toggle")
async def toggle_mode(req: ToggleRequest):
    if engine:
        engine.toggle_mode(req.force_cpu)
        await manager.broadcast({"type": "metrics", "payload": _enriched_metrics()})
    return {"mode": engine.mode if engine else "unknown", "device": str(engine.device) if engine else "cpu"}


@app.post("/live_stream")
async def set_live_stream(req: LiveStreamRequest):
    global live_stream_enabled, _live_stream_tps
    live_stream_enabled = req.enabled
    _live_stream_tps    = max(5, min(100, req.tps))
    await manager.broadcast({"type": "metrics", "payload": _enriched_metrics()})
    return {"live_stream_enabled": live_stream_enabled, "tps": _live_stream_tps}


@app.post("/transaction")
async def score_transaction(tx: TransactionRequest):
    if not engine:
        return {"error": "engine not initialized"}

    tx_dict  = tx.model_dump()
    decision = engine.score_transaction(tx_dict)
    _update_rule_counters(tx_dict, decision)
    result   = _decision_to_ws_event(decision)
    await manager.broadcast(result)
    return result


@app.post("/inject_ring")
async def inject_ring(req: RingRequest):
    """
    Inject a 3-phase fraud ring live:
      Phase 1 (WARMING): low-amount peer links with human-like sessions -> amber glow
      Phase 2 (FORMING): shared devices + fast bot sessions -> orange glow + tightening web
      Phase 3 (BURST):   coordinated cash-out burst -> red BLOCK + pulsing radar alerts
    """
    if not engine:
        return {"error": "engine not initialized"}

    ring = FraudRingGenerator(ring_size=req.size)
    now  = time.time()
    staged: list[tuple[str, dict]] = []

    if req.warmup:
        warmup_txs = ring.generate_warmup_txs(now - 600, n_days=1)
        split_idx  = max(1, len(warmup_txs) // 2)
        for i, tx in enumerate(warmup_txs):
            tx.timestamp = now - random.uniform(30, 300)
            d = tx.to_dict()
            if i < split_idx:
                # Phase 1: early warming looks mostly normal (individual device, human session)
                d["sender_device"]        = f"DEV_WARM_{i:04d}"
                d["session_duration_sec"] = random.uniform(18.0, 42.0)
                d["sender_lat"]          += random.uniform(0.05, 0.20)
                staged.append(("WARMING", d))
            else:
                # Phase 2: ring forming (shared devices + faster sessions)
                staged.append(("FORMING", d))

    cashout_txs = ring.generate_cashout_txs(now)
    for tx in cashout_txs:
        tx.timestamp = now + random.uniform(0, 3)
        staged.append(("BURST", tx.to_dict()))

    n_blocked = 0
    for phase, tx_dict in staged:
        decision = engine.score_transaction(tx_dict)
        _update_rule_counters(tx_dict, decision)
        if decision.action == "BLOCK":
            n_blocked += 1
        ev = _decision_to_ws_event(decision, phase=phase)
        await manager.broadcast(ev)
        await asyncio.sleep(0.045 if phase != "BURST" else 0.03)

    await manager.broadcast({"type": "metrics", "payload": _enriched_metrics()})
    return {
        "ring_id":   ring.ring_id,
        "n_txs":     len(staged),
        "n_blocked": n_blocked,
    }


@app.post("/stress_test")
async def stress_test(req: StressRequest):
    """
    Generate N synthetic transactions (mixed normal + fraud rings) and score
    them in batches on the active runtime (CPU or RTX 5070 CUDA GPU).
    """
    if not engine:
        return {"error": "engine not initialized"}

    pool = AccountPool(size=100_000)
    now  = time.time()
    txs  = []

    ring = FraudRingGenerator(ring_size=22)
    ring_tx_dicts = []
    for tx in ring.generate_warmup_txs(now - 300, n_days=1):
        tx.timestamp = now - random.uniform(10, 200)
        d = tx.to_dict()
        txs.append(d)
        ring_tx_dicts.append(d)
    for tx in ring.generate_cashout_txs(now):
        tx.timestamp = now + random.uniform(0, 2)
        d = tx.to_dict()
        txs.append(d)
        ring_tx_dicts.append(d)

    while len(txs) < req.n_tx:
        txs.append(make_normal_tx(pool, now + random.uniform(-1200, 0)).to_dict())

    random.shuffle(txs)
    txs = txs[:req.n_tx]

    res = await asyncio.to_thread(engine.score_batch, txs, req.batch_size)

    # Broadcast clean normal sample + complete connected ring (prevents orphan dots)
    normal_samples = [d for d in res["samples"] if not d.ring_id and d.action == "ALLOW"][:25]
    for d in normal_samples:
        await manager.broadcast(_decision_to_ws_event(d, phase="NORMAL"))
    for d in res["samples"]:
        if d.ring_id:
            await manager.broadcast(_decision_to_ws_event(d, phase="BURST" if d.action == "BLOCK" else "FORMING"))

    summary = {k: v for k, v in res.items() if k != "samples"}
    await manager.broadcast({"type": "stress_result", "payload": summary})
    await manager.broadcast({"type": "metrics", "payload": _enriched_metrics()})
    return summary


# ── WebSocket stream ──────────────────────────────────────────────────────────

@app.websocket("/stream")
async def websocket_stream(ws: WebSocket):
    await manager.connect(ws)
    logger.info(f"Dashboard connected. Total clients: {len(manager.active)}")
    if engine:
        await ws.send_json({"type": "metrics", "payload": _enriched_metrics()})
    try:
        while True:
            await asyncio.sleep(1)
            if engine:
                await ws.send_json({
                    "type":    "metrics",
                    "payload": _enriched_metrics(),
                })
    except WebSocketDisconnect:
        manager.disconnect(ws)
        logger.info("Dashboard disconnected.")


# ── Background streams (Kafka + optional Live Stream) ─────────────────────────

async def background_live_stream():
    """Streams background normal UPI transactions when live_stream_enabled is True."""
    pool = AccountPool(size=50_000)
    while True:
        if live_stream_enabled and engine and manager.active:
            tx = make_normal_tx(pool, time.time()).to_dict()
            decision = engine.score_transaction(tx)
            _update_rule_counters(tx, decision)
            await manager.broadcast(_decision_to_ws_event(decision, phase="NORMAL"))
            await asyncio.sleep(1.0 / max(_live_stream_tps, 1))
        else:
            await asyncio.sleep(0.25)


async def consume_kafka(topic: str = "upi-transactions", broker: str = "localhost:9092"):
    global kafka_connected
    try:
        from kafka import KafkaConsumer
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=broker,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest",
            group_id="fraud-engine",
            fetch_max_wait_ms=10,
            max_poll_records=500,
        )
        kafka_connected = True
        logger.info(f"Kafka consumer connected -> topic '{topic}'")
    except Exception as e:
        kafka_connected = False
        logger.warning(f"Kafka not running ({e}). Stream bridge & REST endpoints active.")
        return

    loop = asyncio.get_event_loop()

    def _poll():
        return consumer.poll(timeout_ms=50, max_records=100)

    while True:
        try:
            records = await loop.run_in_executor(None, _poll)
            for _, msgs in records.items():
                for msg in msgs:
                    tx = msg.value
                    if engine:
                        decision = engine.score_transaction(tx)
                        _update_rule_counters(tx, decision)
                        phase = "BURST" if decision.action == "BLOCK" else ("FORMING" if decision.action == "REVIEW" else "NORMAL")
                        await manager.broadcast(_decision_to_ws_event(decision, phase=phase))
        except Exception as e:
            logger.error(f"Kafka consumer error: {e}")
            await asyncio.sleep(1)

        await asyncio.sleep(0)


@app.on_event("startup")
async def start_background_tasks():
    asyncio.create_task(consume_kafka())
    asyncio.create_task(background_live_stream())


# ── Helpers ───────────────────────────────────────────────────────────────────

def _decision_to_ws_event(d: FraudDecision, phase: Optional[str] = None) -> dict:
    if phase is None:
        if d.action == "BLOCK":
            phase = "BURST"
        elif d.action == "REVIEW":
            phase = "FORMING"
        elif d.ring_id:
            phase = "WARMING"
        else:
            phase = "NORMAL"

    dna = None
    if d.dna_match:
        dna = {
            "family_name":    d.dna_match.family_name,
            "similarity":     d.dna_match.similarity,
            "verdict":        d.dna_match.verdict,
            "confidence_pct": d.dna_match.confidence_pct,
        }

    causal = None
    if d.causal_analysis:
        ca = d.causal_analysis
        causal = {
            "n_nodes":          ca.n_nodes,
            "ringleaders":      ca.ringleaders[:5],
            "min_intervention": ca.min_intervention,
            "disruption_pct":   ca.disruption_at_min * 100,
            "total_volume":     ca.total_volume,
        }

    return {
        "type": "transaction",
        "payload": {
            "tx_id":       d.tx_id,
            "sender_id":   d.sender_id,
            "receiver_id": d.receiver_id,
            "amount":      d.amount,
            "timestamp":   d.timestamp,
            "action":      d.action,
            "phase":       phase,
            "fraud_score": d.fraud_score,
            "suspicion":   d.suspicion,
            "gnn_score":   d.gnn_score,
            "latency_ms":  d.latency_ms,
            "alert_id":    d.alert_id,
            "ring_id":     d.ring_id,
            "dna_match":   dna,
            "causal":      causal,
            "mode":        d.mode,
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)

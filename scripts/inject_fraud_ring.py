"""
scripts/inject_fraud_ring.py
─────────────────────────────
Manually inject a fraud ring into the running engine for demo purposes.
Sends a pre-staged ring burst directly to the FastAPI /transaction endpoint.

Usage:
    python scripts/inject_fraud_ring.py
    python scripts/inject_fraud_ring.py --size 30 --burst-secs 180
"""

import sys
import os
import time
import uuid
import random
import argparse
import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.simulator import FraudRingGenerator

API_BASE = "http://localhost:8000"


def inject_ring(ring_size: int = 20, burst_secs: int = 120, warmup: bool = True):
    ring     = FraudRingGenerator(ring_size=ring_size)
    now      = time.time()

    all_txs = []
    if warmup:
        # Keep warmup inside the 30-min sliding window so ring edges stay connected
        warmup_txs  = ring.generate_warmup_txs(now - 600, n_days=1)
        for tx in warmup_txs:
            tx.timestamp = now - random.uniform(60, 500)
        all_txs.extend(warmup_txs)

    cashout_txs = ring.generate_cashout_txs(now)
    for tx in cashout_txs:
        tx.timestamp = now + random.uniform(0, 5)
    all_txs.extend(cashout_txs)

    all_txs.sort(key=lambda x: x.timestamp)

    print(f"\n🔴 Injecting fraud ring {ring.ring_id}")
    print(f"   Size:    {ring_size} accounts")
    print(f"   Burst:   {burst_secs}s window")
    print(f"   Warmup:  {'yes' if warmup else 'no'}")
    print(f"   Total transactions: {len(all_txs)}\n")

    with httpx.Client(base_url=API_BASE, timeout=10) as client:
        for i, tx in enumerate(all_txs):
            payload = tx.to_dict()
            try:
                resp = client.post("/transaction", json=payload)
                data = resp.json().get("payload", {})
                action = data.get("action", "?")
                latency = data.get("latency_ms", 0)
                symbol = "🔴" if action == "BLOCK" else "🟡" if action == "REVIEW" else "🟢"
                print(f"  {symbol} TX {i+1:3d}/{len(all_txs)} | {action:6s} | {latency:.1f}ms | "
                      f"₹{payload['amount']:>8.2f}")
            except Exception as e:
                print(f"  ✗ Error: {e}")

            # Throttle smoothly so the full ring builds live in ~3-4 seconds
            if i + 1 < len(all_txs):
                time.sleep(0.04)

    print(f"\n✓ Ring injection complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",       type=int,  default=20)
    parser.add_argument("--burst-secs", type=int,  default=120)
    parser.add_argument("--no-warmup",  action="store_true")
    args = parser.parse_args()

    inject_ring(args.size, args.burst_secs, warmup=not args.no_warmup)

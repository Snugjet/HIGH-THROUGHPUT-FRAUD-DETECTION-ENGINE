"""
streaming/consumer.py
──────────────────────
Kafka consumer that ties the full pipeline together:
  Kafka → IncrementalGraph → TGN/ONNX → FraudDNA → Causal → LLM → WebSocket

Runs as a standalone process (alternative to the in-server background task).
Use this for higher throughput when running the engine separately from the API.

Usage:
    python streaming/consumer.py
    python streaming/consumer.py --group fraud-engine-2 --topic upi-transactions
"""

import sys
import os
import json
import time
import asyncio
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable
from loguru import logger
import httpx

from engine.backend import FraudEngine

KAFKA_BROKER  = "localhost:9092"
TOPIC         = "upi-transactions"
API_BASE      = "http://localhost:8000"
BATCH_SIZE    = 50     # Process N transactions per Kafka poll
PRINT_EVERY   = 500    # Log stats every N transactions


def run_consumer(
    broker:     str  = KAFKA_BROKER,
    topic:      str  = TOPIC,
    group:      str  = "fraud-engine",
    force_cpu:  bool = False,
    no_api:     bool = False,
):
    """
    Main consumer loop. Reads from Kafka, scores via FraudEngine,
    and POSTs results to the API WebSocket broadcaster.
    """

    # ── Init engine ──────────────────────────────────────────────────────────
    logger.info("Initializing FraudEngine...")
    engine = FraudEngine(force_cpu=force_cpu, enable_llm=True)
    logger.success(f"Engine ready in {engine.mode} mode")

    # ── Connect to Kafka ──────────────────────────────────────────────────────
    for attempt in range(15):
        try:
            consumer = KafkaConsumer(
                topic,
                bootstrap_servers=broker,
                group_id=group,
                auto_offset_reset="latest",
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                fetch_max_wait_ms=20,
                max_poll_records=BATCH_SIZE * 2,
                consumer_timeout_ms=5000,
            )
            logger.success(f"Connected to Kafka at {broker}")
            break
        except NoBrokersAvailable:
            logger.warning(f"Kafka not ready (attempt {attempt+1}/15). Retrying...")
            time.sleep(3)
    else:
        logger.error("Could not connect to Kafka after 15 attempts.")
        return

    # ── HTTP client for broadcasting to API ───────────────────────────────────
    http_client = httpx.Client(base_url=API_BASE, timeout=5) if not no_api else None

    # ── Metrics ───────────────────────────────────────────────────────────────
    n_total  = 0
    n_block  = 0
    t_start  = time.perf_counter()
    lat_buf  = []

    logger.info(f"Consuming from topic '{topic}'... Press Ctrl+C to stop.")

    try:
        for msg in consumer:
            tx = msg.value
            t0 = time.perf_counter()

            # Score transaction
            decision = engine.score_transaction(tx)
            lat_ms   = (time.perf_counter() - t0) * 1000
            lat_buf.append(lat_ms)

            n_total += 1
            if decision.action == "BLOCK":
                n_block += 1

            # Broadcast to API (non-critical — don't crash on failure)
            if http_client and decision.action in ("BLOCK", "REVIEW"):
                try:
                    http_client.post("/transaction", json=tx, timeout=1)
                except Exception:
                    pass

            # Periodic stats
            if n_total % PRINT_EVERY == 0:
                elapsed = time.perf_counter() - t_start
                tps     = n_total / elapsed
                import numpy as np
                p50 = np.percentile(lat_buf[-1000:], 50) if lat_buf else 0
                p99 = np.percentile(lat_buf[-1000:], 99) if lat_buf else 0
                logger.info(
                    f"Scored {n_total:,} | Blocked {n_block} "
                    f"({n_block/n_total*100:.2f}%) | "
                    f"TPS: {tps:.0f} | "
                    f"P50: {p50:.1f}ms P99: {p99:.1f}ms | "
                    f"Mode: {engine.mode} | "
                    f"Graph: {engine.graph.stats()['n_nodes']} nodes"
                )

    except KeyboardInterrupt:
        logger.info("Consumer stopped by user.")
    finally:
        consumer.close()
        if http_client:
            http_client.close()
        # Print final stats
        import numpy as np
        elapsed = time.perf_counter() - t_start
        logger.success(
            f"\nFinal stats:\n"
            f"  Total scored:  {n_total:,}\n"
            f"  Total blocked: {n_block} ({n_block/max(n_total,1)*100:.3f}%)\n"
            f"  Runtime:       {elapsed:.1f}s\n"
            f"  Avg TPS:       {n_total/max(elapsed,1):.1f}\n"
            f"  P50 latency:   {np.percentile(lat_buf,50):.2f}ms\n"
            f"  P95 latency:   {np.percentile(lat_buf,95):.2f}ms\n"
            f"  P99 latency:   {np.percentile(lat_buf,99):.2f}ms"
        )
        engine.matcher.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--broker",    default=KAFKA_BROKER)
    parser.add_argument("--topic",     default=TOPIC)
    parser.add_argument("--group",     default="fraud-engine")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--no-api",    action="store_true",
                        help="Don't broadcast to API (standalone mode)")
    args = parser.parse_args()

    run_consumer(args.broker, args.topic, args.group, args.force_cpu, args.no_api)

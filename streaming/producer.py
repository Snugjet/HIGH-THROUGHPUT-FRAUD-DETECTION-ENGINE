"""
streaming/producer.py
──────────────────────
Kafka producer: reads from the transaction stream and publishes to Kafka.

Usage:
    python streaming/producer.py --tps 1000
    python streaming/producer.py --mode replay --file data/transactions.csv
"""

import argparse
import json
import sys
import time
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
from loguru import logger
from data.simulator import transaction_stream, Transaction

TOPIC         = "upi-transactions"
KAFKA_BROKER  = "localhost:9092"


def get_producer(retries: int = 10) -> KafkaProducer:
    for attempt in range(retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                # Tune for throughput
                batch_size=65536,          # 64 KB batches
                linger_ms=5,               # Wait up to 5ms to fill a batch
                compression_type="lz4",
                acks=1,                    # Leader ack only (speed > durability for demo)
            )
            logger.success(f"Connected to Kafka at {KAFKA_BROKER}")
            return producer
        except NoBrokersAvailable:
            logger.warning(f"Kafka not ready (attempt {attempt+1}/{retries}). Retrying in 3s...")
            time.sleep(3)
    raise RuntimeError("Could not connect to Kafka. Is docker-compose up?")


def stream_to_kafka(tps: int = 1000):
    producer = get_producer()
    tx_count = 0
    fraud_count = 0
    start = time.time()

    logger.info(f"Streaming at {tps} TPS → topic '{TOPIC}'")

    try:
        for tx in transaction_stream(tps):
            producer.send(TOPIC, tx.to_dict())
            tx_count += 1
            if tx.is_fraud:
                fraud_count += 1

            if tx_count % 5000 == 0:
                elapsed = time.time() - start
                actual_tps = tx_count / elapsed
                logger.info(
                    f"Sent {tx_count:,} tx | Fraud: {fraud_count} | "
                    f"TPS: {actual_tps:.0f}"
                )
    except KeyboardInterrupt:
        logger.info("Producer stopped.")
    finally:
        producer.flush()
        producer.close()


def replay_csv(file_path: str, speed_multiplier: float = 1.0):
    """Replay a CSV dataset to Kafka at the original speed (optionally multiplied)."""
    import pandas as pd
    producer = get_producer()
    df = pd.read_csv(file_path).sort_values("timestamp")

    logger.info(f"Replaying {len(df):,} transactions from {file_path}")

    t0_real   = time.time()
    t0_data   = df["timestamp"].iloc[0]

    for _, row in df.iterrows():
        tx_dict = row.to_dict()
        # Throttle to match original timing
        data_elapsed  = row["timestamp"] - t0_data
        real_elapsed  = time.time() - t0_real
        wait = (data_elapsed / speed_multiplier) - real_elapsed
        if wait > 0:
            time.sleep(wait)

        producer.send(TOPIC, tx_dict)

    producer.flush()
    producer.close()
    logger.success("Replay complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",   choices=["stream", "replay"], default="stream")
    parser.add_argument("--tps",    type=int, default=1000)
    parser.add_argument("--file",   default="data/transactions.csv")
    parser.add_argument("--speed",  type=float, default=10.0,
                        help="Speed multiplier for replay (10 = 10x faster)")
    args = parser.parse_args()

    if args.mode == "stream":
        stream_to_kafka(args.tps)
    else:
        replay_csv(args.file, args.speed)

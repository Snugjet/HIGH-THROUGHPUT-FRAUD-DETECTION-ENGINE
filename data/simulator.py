"""
data/simulator.py
─────────────────
Synthetic UPI transaction generator.
Produces realistic transaction streams including multi-phase fraud rings.

Usage:
    python data/simulator.py --mode stream --tps 1000
    python data/simulator.py --mode dataset --n_tx 500000 --output data/transactions.csv
"""

import random
import time
import json
import uuid
import hashlib
import math
import zlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Generator, Optional
import numpy as np

# ── Config ──────────────────────────────────────────────────────────────────

FRAUD_RING_PROB     = 0.002   # 0.2% of batches trigger a fraud ring
NORMAL_TX_PER_SEC   = 1000    # legitimate transactions/second
DEVICE_POOL_SIZE    = 50_000  # pool of legitimate device fingerprints
ACCOUNT_POOL_SIZE   = 500_000 # pool of legitimate accounts

BANKS = ["SBI", "HDFC", "PAYTM", "ICICI", "AXIS"]
UPI_HANDLES = ["oksbi", "okhdfcbank", "paytm", "okicici", "okaxis"]
FIRST_NAMES = [
    "aarav", "ananya", "aditya", "diya", "rohan", "priya", "vikram", "sneha",
    "arjun", "kavya", "karthik", "meera", "rahul", "neha", "siddharth", "pooja",
    "nikhil", "isha", "varun", "tanvi", "manish", "ritika", "akash", "shreya",
]
LAST_NAMES = [
    "sharma", "verma", "patel", "nair", "gupta", "rao", "reddy", "iyer",
    "mehta", "joshi", "kulkarni", "singh", "das", "kapoor", "malhotra", "bose",
]


def _make_upi_id(seed_num: int) -> str:
    fn = FIRST_NAMES[seed_num % len(FIRST_NAMES)]
    ln = LAST_NAMES[(seed_num // len(FIRST_NAMES)) % len(LAST_NAMES)]
    handle = UPI_HANDLES[(seed_num // 384) % len(UPI_HANDLES)]
    tag = (seed_num * 2654435761) % 10000
    return f"{fn}.{ln}{tag:04d}@{handle}"
CITIES = [
    ("Mumbai",    19.0760, 72.8777),
    ("Delhi",     28.6139, 77.2090),
    ("Bangalore", 12.9716, 77.5946),
    ("Chennai",   13.0827, 80.2707),
    ("Hyderabad", 17.3850, 78.4867),
    ("Pune",      18.5204, 73.8567),
    ("Kolkata",   22.5726, 88.3639),
]

# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Transaction:
    tx_id:          str
    sender_id:      str
    receiver_id:    str
    amount:         float
    timestamp:      float          # Unix epoch
    sender_bank:    str
    receiver_bank:  str
    sender_device:  str
    sender_lat:     float
    sender_lon:     float
    receiver_lat:   float
    receiver_lon:   float
    session_duration_sec: float    # How long the user spent in the app
    is_fraud:       bool = False
    ring_id:        Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ── Account / device pools ───────────────────────────────────────────────────

class AccountPool:
    def __init__(self, size: int = ACCOUNT_POOL_SIZE):
        self.size = size

    def random_account(self) -> str:
        return _make_upi_id(random.randrange(self.size))

    def device_for(self, account_id: str) -> str:
        """Each legitimate account owns its own consistent personal device."""
        return f"DEV_{zlib.crc32(account_id.encode('utf-8')):08X}"

    def random_device(self) -> str:
        return f"DEV_{random.randrange(1 << 32):08X}"

    def new_account(self) -> str:
        """Fresh synthetic UPI handle."""
        return _make_upi_id(random.randint(1_000_000, 9_999_999))

    def new_device(self) -> str:
        uid = uuid.uuid4().hex[:8].upper()
        return f"DEV_{uid}"


# ── Normal transaction generator ─────────────────────────────────────────────

def _random_city():
    return random.choice(CITIES)

def _jitter_location(lat, lon, radius_km=5.0):
    """Add Gaussian noise to a location (simulate user moving)."""
    deg_per_km = 1.0 / 111.0
    return (
        lat + random.gauss(0, radius_km * deg_per_km),
        lon + random.gauss(0, radius_km * deg_per_km),
    )

def make_normal_tx(pool: AccountPool, t: float) -> Transaction:
    sender   = pool.random_account()
    receiver = pool.random_account()
    while receiver == sender:
        receiver = pool.random_account()

    s_city = _random_city()
    r_city = _random_city()
    slat, slon = _jitter_location(s_city[1], s_city[2])
    rlat, rlon = _jitter_location(r_city[1], r_city[2])

    # Amount: log-normal distribution (₹50 to ₹50,000)
    amount = min(50_000, max(50, random.lognormvariate(6.5, 1.2)))

    # Human session: 20–90 seconds
    session = random.uniform(20, 90)

    return Transaction(
        tx_id              = str(uuid.uuid4()),
        sender_id          = sender,
        receiver_id        = receiver,
        amount             = round(amount, 2),
        timestamp          = t,
        sender_bank        = random.choice(BANKS),
        receiver_bank      = random.choice(BANKS),
        sender_device      = pool.device_for(sender),
        sender_lat         = slat,
        sender_lon         = slon,
        receiver_lat       = rlat,
        receiver_lon       = rlon,
        session_duration_sec = session,
        is_fraud           = False,
    )


# ── Fraud ring generator ──────────────────────────────────────────────────────

class FraudRingGenerator:
    """
    Generates multi-phase UPI fraud rings:
    Phase 1 — SEEDING:   Create N synthetic accounts (spread over days)
    Phase 2 — WARMING:   Small legitimate-looking transactions to build history
    Phase 3 — CASH-OUT:  Coordinated burst in a 2–5 minute window
    """

    def __init__(self, ring_size: int = None):
        self.ring_size   = ring_size or random.randint(10, 60)
        self.ring_id     = str(uuid.uuid4())[:8]
        base_seed        = random.randint(2_000_000, 9_000_000)
        self.accounts    = [_make_upi_id(base_seed + i * 17) for i in range(self.ring_size)]
        self.cash_outs   = self.accounts[:random.randint(2, 4)]  # first 2-4 are exits
        self.sources     = self.accounts[4:]                     # rest are sources
        # All ring accounts share a small device pool (key multi-modal signal)
        n_shared_devices = random.randint(1, max(1, self.ring_size // 10))
        self.devices     = [f"DEV_{uuid.uuid4().hex[:8].upper()}" for _ in range(n_shared_devices)]
        # They're all in the same city (geo co-location signal)
        self.city        = random.choice(CITIES)

    def generate_warmup_txs(self, start_time: float, n_days: int = 7) -> list[Transaction]:
        """Small legitimate-looking transactions over n_days."""
        txs = []
        t = start_time
        for _ in range(self.ring_size * random.randint(3, 8)):
            sender   = random.choice(self.sources)
            receiver = random.choice(self.sources + self.cash_outs)
            while receiver == sender:
                receiver = random.choice(self.sources + self.cash_outs)

            # Small amounts, random within days
            t += random.uniform(60, 3600)  # 1 min to 1 hour apart
            slat, slon = _jitter_location(self.city[1], self.city[2], radius_km=0.5)
            rlat, rlon = _jitter_location(self.city[1], self.city[2], radius_km=0.5)

            txs.append(Transaction(
                tx_id              = str(uuid.uuid4()),
                sender_id          = sender,
                receiver_id        = receiver,
                amount             = round(random.uniform(100, 500), 2),
                timestamp          = t,
                sender_bank        = random.choice(BANKS),
                receiver_bank      = random.choice(BANKS),
                sender_device      = random.choice(self.devices),
                sender_lat         = slat,
                sender_lon         = slon,
                receiver_lat       = rlat,
                receiver_lon       = rlon,
                session_duration_sec = random.uniform(1.5, 4.0),  # bot-fast sessions
                is_fraud           = False,  # warmup looks "normal"
                ring_id            = self.ring_id,
            ))
        return txs

    def generate_cashout_txs(self, burst_time: float) -> list[Transaction]:
        """Coordinated burst in a 2–5 minute window (the actual fraud event)."""
        burst_duration = random.uniform(120, 300)  # 2–5 minutes
        txs = []

        for source in self.sources:
            cash_out = random.choice(self.cash_outs)
            # All within the burst window
            t = burst_time + random.uniform(0, burst_duration)
            slat, slon = _jitter_location(self.city[1], self.city[2], radius_km=0.1)
            rlat, rlon = _jitter_location(self.city[1], self.city[2], radius_km=0.1)

            txs.append(Transaction(
                tx_id              = str(uuid.uuid4()),
                sender_id          = source,
                receiver_id        = cash_out,
                amount             = round(random.uniform(5000, 25000), 2),
                timestamp          = t,
                sender_bank        = random.choice(BANKS),
                receiver_bank      = random.choice(BANKS),
                sender_device      = random.choice(self.devices),
                sender_lat         = slat,
                sender_lon         = slon,
                receiver_lat       = rlat,
                receiver_lon       = rlon,
                session_duration_sec = random.uniform(1.0, 2.5),  # very fast (bot)
                is_fraud           = True,
                ring_id            = self.ring_id,
            ))
        return sorted(txs, key=lambda x: x.timestamp)


# ── Dataset generator (offline CSV) ─────────────────────────────────────────

def generate_dataset(n_tx: int = 500_000, output_path: str = "data/transactions.csv") -> str:
    import pandas as pd
    from tqdm import tqdm

    pool   = AccountPool()
    all_tx = []
    t      = time.time() - 7 * 86400  # start 7 days ago

    rings_scheduled = []
    # Distribute fraud rings across the entire 7-day window so train/val/test all contain fraud
    n_rings = max(15, n_tx // 2500)
    for idx in range(n_rings):
        ring     = FraudRingGenerator()
        # Spread bursts evenly across day 0.5 to day 6.9
        burst_t  = t + ((idx + 0.5) / n_rings) * (6.5 * 86400) + random.uniform(0, 0.3 * 86400)
        warmup_t = max(t, burst_t - random.uniform(3600, 12 * 3600))
        rings_scheduled.append((ring, warmup_t, burst_t))
        warmup_txs  = ring.generate_warmup_txs(warmup_t)
        cashout_txs = ring.generate_cashout_txs(burst_t)
        all_tx.extend(warmup_txs + cashout_txs)

    # Fill up with normal transactions
    n_normal = n_tx - len(all_tx)
    print(f"Generating {n_normal} normal + {len(all_tx)} fraud transactions...")
    for _ in tqdm(range(n_normal)):
        all_tx.append(make_normal_tx(pool, t + random.uniform(0, 7 * 86400)))

    all_tx.sort(key=lambda x: x.timestamp)
    df = pd.DataFrame([tx.to_dict() for tx in all_tx])
    df.to_csv(output_path, index=False)
    n_fraud = df["is_fraud"].sum()
    print(f"Dataset saved: {len(df)} transactions ({n_fraud} fraud, {n_fraud/len(df)*100:.2f}%)")
    return output_path


# ── Live stream generator ─────────────────────────────────────────────────────

def transaction_stream(tps: int = 1000) -> Generator[Transaction, None, None]:
    """
    Infinite generator of transactions at the given TPS rate.
    Randomly injects fraud rings.
    """
    pool        = AccountPool()
    sleep_time  = 1.0 / tps
    t           = time.time()
    pending_txs = []  # pre-generated ring transactions waiting to be emitted

    while True:
        t += sleep_time

        # Inject a pre-staged fraud ring into the pending queue?
        if random.random() < FRAUD_RING_PROB / tps:
            ring        = FraudRingGenerator()
            warmup_txs  = ring.generate_warmup_txs(t - random.uniform(3600, 86400))
            cashout_txs = ring.generate_cashout_txs(t + random.uniform(60, 300))
            pending_txs.extend(warmup_txs + cashout_txs)
            pending_txs.sort(key=lambda x: x.timestamp)

        # Emit any pending ring transactions whose time has come
        while pending_txs and pending_txs[0].timestamp <= t:
            yield pending_txs.pop(0)

        # Always emit a normal transaction
        yield make_normal_tx(pool, t)
        time.sleep(sleep_time)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",   choices=["stream", "dataset"], default="dataset")
    parser.add_argument("--tps",    type=int, default=1000)
    parser.add_argument("--n_tx",   type=int, default=200_000)
    parser.add_argument("--output", default="data/transactions.csv")
    args = parser.parse_args()

    if args.mode == "dataset":
        generate_dataset(args.n_tx, args.output)
    else:
        print(f"Streaming at {args.tps} TPS. Press Ctrl+C to stop.")
        for tx in transaction_stream(args.tps):
            print(tx.to_json())

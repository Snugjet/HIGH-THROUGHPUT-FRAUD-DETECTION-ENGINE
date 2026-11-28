"""
engine/model/dataset.py
────────────────────────
PyTorch Dataset for TGN training on the synthetic UPI transaction dataset.

Handles:
  - Loading CSV from simulator.py
  - Account ID encoding (string → integer index)
  - Feature normalization
  - Temporal ordering (critical for TGN correctness)
  - Train/val/test split (by time, NOT random — avoids data leakage)
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass
from typing import Tuple, Optional
from loguru import logger


# ── Feature dimensions (must match tgn.py) ───────────────────────────────────
NODE_FEAT_DIM = 9    # per-node features (velocity, age, etc.)
EDGE_FEAT_DIM = 5    # per-edge features (amount, dlat, dlon, session, cross_bank)
NUM_NEIGHBORS = 10   # temporal neighbors to sample per node


@dataclass
class TGNBatch:
    src_ids:        torch.Tensor    # (B,) int64
    dst_ids:        torch.Tensor    # (B,) int64
    timestamps:     torch.Tensor    # (B,) float32
    edge_features:  torch.Tensor    # (B, EDGE_FEAT_DIM) float32
    src_features:   torch.Tensor    # (B, NODE_FEAT_DIM) float32
    dst_features:   torch.Tensor    # (B, NODE_FEAT_DIM) float32
    labels:         torch.Tensor    # (B,) float32  (0.0 or 1.0)
    # Neighborhood (sampled k most recent neighbors for each src)
    neighbor_ids:   torch.Tensor    # (B, k) int64
    neighbor_feats: torch.Tensor    # (B, k, NODE_FEAT_DIM)
    neighbor_efeat: torch.Tensor    # (B, k, EDGE_FEAT_DIM)
    neighbor_times: torch.Tensor    # (B, k) float32


class AccountEncoder:
    """Maps string account IDs to compact integer indices."""

    def __init__(self):
        self._map: dict[str, int] = {}
        self._next = 0

    def encode(self, account_id: str) -> int:
        if account_id not in self._map:
            self._map[account_id] = self._next
            self._next += 1
        return self._map[account_id]

    def encode_batch(self, ids: list[str]) -> list[int]:
        return [self.encode(a) for a in ids]

    @property
    def num_accounts(self) -> int:
        return self._next

    def save(self, path: str):
        import json
        with open(path, "w") as f:
            json.dump({"map": self._map, "next": self._next}, f)

    def load(self, path: str):
        import json
        with open(path) as f:
            d = json.load(f)
        self._map  = d["map"]
        self._next = d["next"]


class UPITransactionDataset(Dataset):
    """
    Temporal transaction dataset for TGN training.

    Key design decisions:
      - Data is kept in TIME ORDER (never shuffled globally)
      - Mini-batches are contiguous time windows
      - Neighborhood sampling uses only past interactions (no future leakage)
    """

    def __init__(
        self,
        csv_path:   str,
        encoder:    Optional[AccountEncoder] = None,
        scaler:     Optional[StandardScaler] = None,
        split:      str  = "train",    # "train", "val", "test"
        val_frac:   float = 0.15,
        test_frac:  float = 0.10,
        num_neighbors: int = NUM_NEIGHBORS,
        max_rows:   int   = None,
    ):
        self.num_neighbors = num_neighbors
        self.encoder = encoder or AccountEncoder()

        logger.info(f"Loading dataset from {csv_path} (split={split})...")
        df = pd.read_csv(csv_path)
        if max_rows:
            df = df.head(max_rows)

        df = df.sort_values("timestamp").reset_index(drop=True)

        # --- Split by time (not random!) ---
        n       = len(df)
        n_test  = int(n * test_frac)
        n_val   = int(n * val_frac)
        n_train = n - n_val - n_test

        if split == "train":
            df = df.iloc[:n_train]
        elif split == "val":
            df = df.iloc[n_train:n_train + n_val]
        else:
            df = df.iloc[n_train + n_val:]

        logger.info(f"  Split '{split}': {len(df):,} transactions "
                    f"({df['is_fraud'].sum()} fraud, "
                    f"{df['is_fraud'].mean()*100:.2f}%)")

        # --- Encode account IDs ---
        df["src_idx"] = df["sender_id"].apply(self.encoder.encode)
        df["dst_idx"] = df["receiver_id"].apply(self.encoder.encode)

        # --- Normalize timestamps to [0, T] ---
        t0 = df["timestamp"].min()
        df["timestamp_norm"] = (df["timestamp"] - t0).astype(np.float32)

        # --- Edge features ---
        df["dlat"] = (df["receiver_lat"] - df["sender_lat"]).fillna(0).astype(np.float32)
        df["dlon"] = (df["receiver_lon"] - df["sender_lon"]).fillna(0).astype(np.float32)
        df["cross_bank"] = (df["sender_bank"] != df["receiver_bank"]).astype(np.float32)
        df["session_norm"] = df["session_duration_sec"].fillna(30).clip(0, 300).astype(np.float32)

        # Normalize amount (log scale) for edges
        df["edge_amount_log"] = np.log1p(df["amount"]).astype(np.float32)

        # --- Node features (computed incrementally, stored per row) ---
        df = self._compute_node_features(df)

        # --- Normalize node features ---
        node_feat_cols = [
            "account_age_hrs", "total_sent_log", "total_recv_log",
            "tx_count_norm", "velocity_5m", "velocity_1h",
            "n_devices", "suspicion", "amount_log",
        ]
        if scaler is None:
            self.scaler = StandardScaler()
            df[node_feat_cols] = self.scaler.fit_transform(
                df[node_feat_cols].fillna(0)
            ).astype(np.float32)
        else:
            self.scaler = scaler
            df[node_feat_cols] = self.scaler.transform(
                df[node_feat_cols].fillna(0)
            ).astype(np.float32)

        # Store as tensors
        self.src_ids    = torch.tensor(df["src_idx"].values,         dtype=torch.long)
        self.dst_ids    = torch.tensor(df["dst_idx"].values,         dtype=torch.long)
        self.timestamps = torch.tensor(df["timestamp_norm"].values,  dtype=torch.float32)
        self.labels     = torch.tensor(df["is_fraud"].values,        dtype=torch.float32)

        self.edge_feats = torch.tensor(
            df[["edge_amount_log", "dlat", "dlon", "session_norm", "cross_bank"]].values,
            dtype=torch.float32
        )
        self.node_feats_src = torch.tensor(df[node_feat_cols].values, dtype=torch.float32)
        # For dst, use same row features (approximation; full impl would track dst state)
        self.node_feats_dst = self.node_feats_src.clone()

        # --- Build neighbor lookup (for temporal sampling) ---
        logger.info("  Building neighbor lookup table...")
        self._neighbor_lookup = self._build_neighbor_lookup(df)
        logger.info(f"  Dataset ready: {len(self)} samples")

    def _compute_node_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute per-row node features using a running state dict.
        This simulates the IncrementalGraph feature extraction during training.
        """
        from collections import defaultdict, deque

        state = defaultdict(lambda: {
            "first_seen": None, "last_seen": None,
            "total_sent": 0.0, "total_recv": 0.0,
            "tx_count": 0, "recent_5m": deque(), "recent_1h": deque(),
            "devices": set(), "suspicion": 0.0,
        })

        rows = []
        for _, row in df.iterrows():
            src = row["sender_id"]
            t   = row["timestamp"]
            amt = row["amount"]

            s = state[src]
            if s["first_seen"] is None:
                s["first_seen"] = t
            s["last_seen"]  = t
            s["total_sent"] += amt
            s["tx_count"]   += 1
            s["recent_5m"].append(t)
            s["recent_1h"].append(t)
            s["devices"].add(row.get("sender_device", "?"))

            # Prune old timestamps
            cutoff_5m = t - 300
            cutoff_1h = t - 3600
            while s["recent_5m"] and s["recent_5m"][0] < cutoff_5m:
                s["recent_5m"].popleft()
            while s["recent_1h"] and s["recent_1h"][0] < cutoff_1h:
                s["recent_1h"].popleft()

            age_hrs = (t - s["first_seen"]) / 3600
            v5m     = len(s["recent_5m"])
            v1h     = len(s["recent_1h"])
            n_dev   = len(s["devices"])

            # Simple suspicion
            suspicion = 0.0
            if v5m > 20:   suspicion += 0.4
            elif v5m > 10: suspicion += 0.2
            if n_dev > 5:  suspicion += 0.3
            if age_hrs < 48: suspicion += 0.2
            suspicion = min(1.0, suspicion)
            s["suspicion"] = suspicion

            rows.append({
                "account_age_hrs":  age_hrs,
                "total_sent_log":   np.log1p(s["total_sent"]),
                "total_recv_log":   np.log1p(s["total_recv"]),
                "tx_count_norm":    min(s["tx_count"] / 100, 1.0),
                "velocity_5m":      v5m,
                "velocity_1h":      v1h,
                "n_devices":        n_dev,
                "suspicion":        suspicion,
                "amount_log":       np.log1p(amt),
            })

            # Update receiver too
            state[row["receiver_id"]]["total_recv"] += amt

        feat_df = pd.DataFrame(rows, index=df.index)
        return pd.concat([df, feat_df], axis=1)

    def _build_neighbor_lookup(self, df: pd.DataFrame) -> dict:
        """
        For each transaction, store the k most recent past transactions
        involving the src account (as neighbor indices).
        """
        from collections import defaultdict
        account_to_txs = defaultdict(list)
        lookup = {}

        for i, row in df.iterrows():
            src = row["sender_id"]
            # Neighbors = past transactions of this account
            past = account_to_txs[src][-self.num_neighbors:]
            lookup[i] = list(past)
            account_to_txs[src].append(i)

        return lookup

    def _get_neighbors(self, idx: int) -> Tuple[list, list, list, list]:
        """Return (neighbor_node_ids, neighbor_feats, neighbor_efeats, neighbor_times)."""
        neighbor_indices = self._neighbor_lookup.get(idx, [])
        k = self.num_neighbors

        if not neighbor_indices:
            return (
                [0] * k,
                [[0.0] * NODE_FEAT_DIM] * k,
                [[0.0] * EDGE_FEAT_DIM] * k,
                [0.0] * k,
            )

        # Pad / truncate to k
        while len(neighbor_indices) < k:
            neighbor_indices = [neighbor_indices[0]] + neighbor_indices

        neighbor_indices = neighbor_indices[-k:]
        ids   = [self.src_ids[i].item() for i in neighbor_indices]
        feats = [self.node_feats_src[i].tolist() for i in neighbor_indices]
        efeat = [self.edge_feats[i].tolist() for i in neighbor_indices]
        times = [self.timestamps[i].item() for i in neighbor_indices]

        return ids, feats, efeat, times

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> TGNBatch:
        n_ids, n_feats, n_efeat, n_times = self._get_neighbors(idx)
        return TGNBatch(
            src_ids        = self.src_ids[idx],
            dst_ids        = self.dst_ids[idx],
            timestamps     = self.timestamps[idx],
            edge_features  = self.edge_feats[idx],
            src_features   = self.node_feats_src[idx],
            dst_features   = self.node_feats_dst[idx],
            labels         = self.labels[idx],
            neighbor_ids   = torch.tensor(n_ids,   dtype=torch.long),
            neighbor_feats = torch.tensor(n_feats, dtype=torch.float32),
            neighbor_efeat = torch.tensor(n_efeat, dtype=torch.float32),
            neighbor_times = torch.tensor(n_times, dtype=torch.float32),
        )


def collate_fn(batch: list[TGNBatch]) -> TGNBatch:
    """Stack a list of TGNBatch samples into one batched TGNBatch."""
    return TGNBatch(
        src_ids        = torch.stack([b.src_ids        for b in batch]),
        dst_ids        = torch.stack([b.dst_ids        for b in batch]),
        timestamps     = torch.stack([b.timestamps     for b in batch]),
        edge_features  = torch.stack([b.edge_features  for b in batch]),
        src_features   = torch.stack([b.src_features   for b in batch]),
        dst_features   = torch.stack([b.dst_features   for b in batch]),
        labels         = torch.stack([b.labels         for b in batch]),
        neighbor_ids   = torch.stack([b.neighbor_ids   for b in batch]),
        neighbor_feats = torch.stack([b.neighbor_feats for b in batch]),
        neighbor_efeat = torch.stack([b.neighbor_efeat for b in batch]),
        neighbor_times = torch.stack([b.neighbor_times for b in batch]),
    )


def make_dataloaders(
    csv_path:   str,
    batch_size: int = 256,
    max_rows:   int = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, AccountEncoder]:
    encoder = AccountEncoder()

    train_ds = UPITransactionDataset(csv_path, encoder=encoder, split="train", max_rows=max_rows)
    val_ds   = UPITransactionDataset(csv_path, encoder=encoder, scaler=train_ds.scaler, split="val", max_rows=max_rows)
    test_ds  = UPITransactionDataset(csv_path, encoder=encoder, scaler=train_ds.scaler, split="test", max_rows=max_rows)

    workers = 0 if os.name == "nt" else 4
    eval_workers = 0 if os.name == "nt" else 2
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, num_workers=workers, pin_memory=(os.name != "nt"))
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, num_workers=eval_workers)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, num_workers=eval_workers)

    return train_dl, val_dl, test_dl, encoder

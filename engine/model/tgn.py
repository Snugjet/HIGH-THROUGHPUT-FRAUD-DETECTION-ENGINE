"""
engine/model/tgn.py
────────────────────
Temporal Graph Network (TGN) for fraud detection.

Based on: "Temporal Graph Networks for Deep Learning on Dynamic Graphs"
          Rossi et al., 2020 — https://arxiv.org/abs/2006.10637

Architecture:
  - Per-node persistent memory (GRU-updated)
  - Time-aware message passing
  - Binary classification: fraud or not
  - Fully compatible with PyTorch Geometric
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
import math


# ── Time Encoding ────────────────────────────────────────────────────────────

class TimeEncoder(nn.Module):
    """
    Encodes a time delta into a fixed-size vector using learnable
    cosine basis functions (from TGN paper).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.w   = nn.Linear(1, dim)
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize with geometric frequency spacing
        with torch.no_grad():
            freq = torch.pow(10, torch.linspace(0, 9, self.dim))
            self.w.weight.data = freq.unsqueeze(1)
            self.w.bias.data.fill_(0)

    def forward(self, t: Tensor) -> Tensor:
        # t: (batch,) → (batch, dim)
        t = t.unsqueeze(-1).float()
        return torch.cos(self.w(t))


# ── Node Memory ──────────────────────────────────────────────────────────────

class NodeMemory(nn.Module):
    """
    Persistent per-node memory that tracks behavioral history.
    Updated after every transaction involving the node.
    """
    def __init__(self, num_nodes: int, memory_dim: int):
        super().__init__()
        self.num_nodes  = num_nodes
        self.memory_dim = memory_dim
        # Raw memory buffers (not parameters — they're state, not weights)
        self.register_buffer("memory",        torch.zeros(num_nodes, memory_dim))
        self.register_buffer("last_update_t", torch.zeros(num_nodes))

    def get(self, node_ids: Tensor) -> Tensor:
        return self.memory[node_ids]

    def update(self, node_ids: Tensor, new_memory: Tensor, t: Tensor):
        self.memory[node_ids]        = new_memory.detach().float()
        self.last_update_t[node_ids] = t.detach().float()

    def time_since_update(self, node_ids: Tensor, current_t: Tensor) -> Tensor:
        return current_t - self.last_update_t[node_ids]

    def reset(self):
        self.memory.zero_()
        self.last_update_t.zero_()


# ── Message Module ───────────────────────────────────────────────────────────

class MessageModule(nn.Module):
    """Computes messages from (src_memory, dst_memory, edge_features, time_delta)."""
    def __init__(self, memory_dim: int, edge_dim: int, time_dim: int, out_dim: int):
        super().__init__()
        in_dim = memory_dim + memory_dim + edge_dim + time_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.ReLU(),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, src_mem: Tensor, dst_mem: Tensor,
                edge_feat: Tensor, time_enc: Tensor) -> Tensor:
        x = torch.cat([src_mem, dst_mem, edge_feat, time_enc], dim=-1)
        return self.mlp(x)


# ── Memory Updater ───────────────────────────────────────────────────────────

class MemoryUpdater(nn.Module):
    """GRU-based memory update: m_new = GRU(m_old, message)."""
    def __init__(self, memory_dim: int, message_dim: int):
        super().__init__()
        self.gru = nn.GRUCell(message_dim, memory_dim)

    def forward(self, memory: Tensor, message: Tensor) -> Tensor:
        return self.gru(message, memory)


# ── Graph Attention Convolution ──────────────────────────────────────────────

class TemporalAttentionConv(nn.Module):
    """
    Attention-weighted neighborhood aggregation that uses
    time-encoded edge weights — recent neighbors get more attention.
    """
    def __init__(self, node_dim: int, edge_dim: int, time_dim: int,
                 out_dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0

        self.q_proj  = nn.Linear(node_dim, out_dim)
        self.k_proj  = nn.Linear(node_dim + edge_dim + time_dim, out_dim)
        self.v_proj  = nn.Linear(node_dim + edge_dim + time_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.scale   = math.sqrt(self.head_dim)

    def forward(self, src_feat: Tensor, neighbor_feats: Tensor,
                edge_feats: Tensor, time_encs: Tensor) -> Tensor:
        """
        src_feat:        (batch, node_dim)
        neighbor_feats:  (batch, k, node_dim)
        edge_feats:      (batch, k, edge_dim)
        time_encs:       (batch, k, time_dim)
        """
        B, k, _ = neighbor_feats.shape

        # Concatenate neighbor context
        kv_input = torch.cat([neighbor_feats, edge_feats, time_encs], dim=-1)

        q = self.q_proj(src_feat).unsqueeze(1)        # (B, 1, out)
        K = self.k_proj(kv_input)                     # (B, k, out)
        V = self.v_proj(kv_input)                     # (B, k, out)

        # Reshape for multi-head attention
        q = q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, k, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, k, self.n_heads, self.head_dim).transpose(1, 2)

        attn = (q @ K.transpose(-2, -1)) / self.scale  # (B, H, 1, k)
        attn = F.softmax(attn, dim=-1)
        out  = (attn @ V).squeeze(2)                   # (B, H, head_dim)
        out  = out.reshape(B, -1)                       # (B, out)

        return self.out_proj(out)


# ── Full TGN Model ───────────────────────────────────────────────────────────

class FraudTGN(nn.Module):
    """
    Temporal Graph Network for UPI Fraud Detection.

    Input:  a batch of transactions (src, dst, amounts, timestamps, edge features)
    Output: fraud probability per transaction (0.0 → 1.0)
    """

    def __init__(
        self,
        num_nodes:   int   = 2_000_000,
        node_feat_dim: int = 9,     # Features from IncrementalGraph._node_features()
        edge_feat_dim: int = 5,     # amount, Δlat, Δlon, session_duration, is_cross_bank
        memory_dim:  int   = 128,
        time_dim:    int   = 64,
        gnn_dim:     int   = 128,
        n_heads:     int   = 4,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.memory_dim = memory_dim

        # ── Memory system ──────────────────────────────────────────────────
        self.memory        = NodeMemory(num_nodes, memory_dim)
        self.time_encoder  = TimeEncoder(time_dim)

        # ── Message computation ────────────────────────────────────────────
        self.message_module = MessageModule(
            memory_dim, edge_feat_dim, time_dim, out_dim=memory_dim
        )
        self.memory_updater = MemoryUpdater(memory_dim, memory_dim)

        # ── Node feature projection ────────────────────────────────────────
        self.node_proj = nn.Linear(node_feat_dim + memory_dim, gnn_dim)

        # ── Temporal attention convolution ─────────────────────────────────
        self.conv = TemporalAttentionConv(
            node_dim=gnn_dim, edge_dim=edge_feat_dim,
            time_dim=time_dim, out_dim=gnn_dim, n_heads=n_heads
        )

        # ── Classifier ────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(gnn_dim * 2, gnn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gnn_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _edge_features(self, batch: dict) -> Tensor:
        """Encode edge features from raw transaction dict batch."""
        amt    = torch.tensor(batch["amount"],   dtype=torch.float32)
        dlat   = torch.tensor(batch["dlat"],     dtype=torch.float32)
        dlon   = torch.tensor(batch["dlon"],     dtype=torch.float32)
        sess   = torch.tensor(batch["session"],  dtype=torch.float32)
        cross  = torch.tensor(batch["cross_bank"], dtype=torch.float32)
        return torch.stack([amt, dlat, dlon, sess, cross], dim=-1)

    def forward(
        self,
        src_ids:      Tensor,          # (B,) source account indices
        dst_ids:      Tensor,          # (B,) destination account indices
        timestamps:   Tensor,          # (B,) unix timestamps
        src_features: Tensor,          # (B, node_feat_dim)
        dst_features: Tensor,          # (B, node_feat_dim)
        edge_features: Tensor,         # (B, edge_feat_dim)
        neighbor_ids:  Tensor,         # (B, k) neighbor node indices
        neighbor_feats: Tensor,        # (B, k, node_feat_dim)
        neighbor_edge_feats: Tensor,   # (B, k, edge_feat_dim)
        neighbor_timestamps: Tensor,   # (B, k)
    ) -> Tensor:                       # returns (B,) fraud probabilities

        B = src_ids.shape[0]

        # ── 1. Retrieve current memory ─────────────────────────────────────
        src_mem = self.memory.get(src_ids)       # (B, memory_dim)
        dst_mem = self.memory.get(dst_ids)       # (B, memory_dim)

        # ── 2. Time encoding ───────────────────────────────────────────────
        src_last_t  = self.memory.last_update_t[src_ids]
        time_delta  = timestamps - src_last_t    # how long since last activity
        time_enc    = self.time_encoder(time_delta)   # (B, time_dim)

        # Neighbor time encodings
        t_expanded = timestamps.unsqueeze(1).expand(-1, neighbor_timestamps.shape[1])
        neigh_dt   = t_expanded - neighbor_timestamps  # (B, k)
        neigh_time_enc = self.time_encoder(neigh_dt.reshape(-1)).reshape(B, -1, self.time_encoder.dim)

        # ── 3. Compute message ─────────────────────────────────────────────
        message = self.message_module(src_mem, dst_mem, edge_features, time_enc)

        # ── 4. Update memory ───────────────────────────────────────────────
        new_src_mem = self.memory_updater(src_mem, message)
        new_dst_mem = self.memory_updater(dst_mem, message)
        self.memory.update(src_ids, new_src_mem, timestamps)
        self.memory.update(dst_ids, new_dst_mem, timestamps)

        # ── 5. Node embedding: memory + raw features ───────────────────────
        src_embed = self.node_proj(torch.cat([src_features, new_src_mem], dim=-1))
        neigh_mem  = self.memory.get(neighbor_ids.reshape(-1)).reshape(B, -1, self.memory_dim)
        neigh_embed = self.node_proj(
            torch.cat([neighbor_feats, neigh_mem], dim=-1).reshape(-1, neighbor_feats.shape[-1] + self.memory_dim)
        ).reshape(B, -1, src_embed.shape[-1])

        # ── 6. Temporal attention over neighbors ───────────────────────────
        agg = self.conv(src_embed, neigh_embed, neighbor_edge_feats, neigh_time_enc)

        # ── 7. Classify ────────────────────────────────────────────────────
        pair = torch.cat([src_embed + agg, dst_mem[:, :agg.shape[-1]] if dst_mem.shape[-1] >= agg.shape[-1] else F.pad(dst_mem, (0, agg.shape[-1] - dst_mem.shape[-1]))], dim=-1)
        logits = self.classifier(pair)
        return torch.sigmoid(logits.squeeze(-1))

    def reset_memory(self):
        self.memory.reset()

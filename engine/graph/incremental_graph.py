"""
engine/graph/incremental_graph.py
───────────────────────────────────
CPU-side incremental transaction graph.

Key design:
  - Sliding-window graph: edges older than WINDOW_MINUTES auto-expire
  - Incremental updates: only add/update edges; never rebuild the full graph
  - Per-transaction cost: O(k²) where k = avg degree (~10-30)
  - Supports sub-graph extraction for GNN / Fraud DNA analysis
"""

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
import networkx as nx
import numpy as np

WINDOW_MINUTES   = 30      # Keep edges from the last 30 minutes
MAX_NODES        = 2_000_000
VELOCITY_WINDOW  = 300     # 5-minute velocity window (seconds)


@dataclass
class EdgeData:
    amount:        float
    timestamp:     float
    sender_bank:   str
    receiver_bank: str
    sender_device: str
    sender_lat:    float
    sender_lon:    float
    is_fraud:      bool = False
    ring_id:       Optional[str] = None


@dataclass
class NodeState:
    """Per-account running statistics updated incrementally."""
    account_id:       str
    first_seen:       float = 0.0
    last_seen:        float = 0.0
    total_sent:       float = 0.0
    total_received:   float = 0.0
    tx_count:         int   = 0
    # Rolling velocity: timestamps of recent sends
    recent_sends:     deque = field(default_factory=lambda: deque(maxlen=200))
    prev_velocity_5m: int   = 0
    # Device set
    devices:          set   = field(default_factory=set)
    # Recent temporal neighbor interactions: (dst_id, amount, timestamp, dlat, dlon, session, cross_bank)
    recent_neighbors: deque = field(default_factory=lambda: deque(maxlen=10))
    # Suspicious score (rule-based pre-filter)
    suspicion:        float = 0.0


class IncrementalGraph:
    """
    CPU-based incremental transaction graph with a sliding time window.
    Thread-safe for single-threaded async consumption.
    """

    def __init__(self, window_minutes: int = WINDOW_MINUTES):
        self.window_sec  = window_minutes * 60
        self.G           = nx.DiGraph()
        self._nodes: dict[str, NodeState] = {}
        # Device fingerprint -> set of account IDs seen using it (catches bot farms)
        self._device_accounts: dict[str, set[str]] = defaultdict(set)
        # Edge expiry queue: (expire_time, src, dst)
        self._expiry_q: deque = deque()
        self._edge_counter: dict = defaultdict(int)

    # ── Node management ──────────────────────────────────────────────────────

    def _get_or_create_node(self, account_id: str, t: float) -> NodeState:
        if account_id not in self._nodes:
            self._nodes[account_id] = NodeState(account_id=account_id, first_seen=t)
            self.G.add_node(account_id)
        node = self._nodes[account_id]
        node.last_seen = t
        return node

    # ── Edge management ──────────────────────────────────────────────────────

    def add_transaction(self, tx: dict) -> dict:
        """
        Add a transaction to the graph. Returns updated node features
        for the sender (used by the GNN).
        """
        src = tx["sender_id"]
        dst = tx["receiver_id"]
        t   = float(tx["timestamp"])
        amt = float(tx["amount"])

        # Expire old edges first (keep window fresh)
        self._expire_old_edges(t)

        # Update node states
        src_node = self._get_or_create_node(src, t)
        dst_node = self._get_or_create_node(dst, t)

        src_node.total_sent      += amt
        src_node.tx_count        += 1
        src_node.recent_sends.append(t)
        dev = tx.get("sender_device", "unknown") or "unknown"
        src_node.devices.add(dev)
        if dev != "unknown":
            self._device_accounts[dev].add(src)

        dst_node.total_received  += amt

        dlat = float(tx.get("receiver_lat", 0)) - float(tx.get("sender_lat", 0))
        dlon = float(tx.get("receiver_lon", 0)) - float(tx.get("sender_lon", 0))
        sess = float(tx.get("session_duration_sec", 30.0))
        cross_bank = 1.0 if tx.get("sender_bank", "") != tx.get("receiver_bank", "") else 0.0

        # Add / update directed edge
        edge_data = EdgeData(
            amount        = amt,
            timestamp     = t,
            sender_bank   = tx.get("sender_bank", ""),
            receiver_bank = tx.get("receiver_bank", ""),
            sender_device = dev,
            sender_lat    = float(tx.get("sender_lat", 0)),
            sender_lon    = float(tx.get("sender_lon", 0)),
            is_fraud      = bool(tx.get("is_fraud", False)),
            ring_id       = tx.get("ring_id"),
        )

        # Use a unique edge key per (src, dst) pair so MultiDiGraph isn't needed
        # but we still track multiple transactions between same pair
        key = (src, dst)
        self._edge_counter[key] += 1
        self.G.add_edge(src, dst, **{
            "amount":    amt,
            "timestamp": t,
            "device":    edge_data.sender_device,
        })

        # Schedule expiry
        expire_at = t + self.window_sec
        self._expiry_q.append((expire_at, src, dst))

        # Rule-based suspicion update (Basic Goal: rapid velocity changes & suspicious pairings)
        src_node.suspicion = self._compute_suspicion(src_node, dst_node, tx, t)

        feats = self._node_features(src_node, dst_node, tx, t)
        # Cache temporal neighbor after extracting features for this tx
        src_node.recent_neighbors.append((dst, amt, t, dlat, dlon, sess, cross_bank))
        return feats

    def _expire_old_edges(self, current_time: float):
        """Remove edges older than the sliding window."""
        cutoff = current_time - self.window_sec
        while self._expiry_q and self._expiry_q[0][0] <= current_time:
            expire_at, src, dst = self._expiry_q.popleft()
            if expire_at <= current_time:
                # Only remove if the edge still exists (might have been refreshed)
                if self.G.has_edge(src, dst):
                    edge_t = self.G[src][dst].get("timestamp", 0)
                    if edge_t < cutoff:
                        self.G.remove_edge(src, dst)

    # ── Feature extraction ───────────────────────────────────────────────────

    def _compute_suspicion(
        self,
        node: NodeState,
        dst_node: NodeState,
        tx: dict,
        t: float,
    ) -> float:
        """
        Fast rule-based suspicion score (0-1).
        Satisfies Basic Goal: flags rapid velocity changes and suspicious pairings.
        """
        score = 0.0

        # 1. Rapid velocity & velocity acceleration (Δvelocity)
        cutoff = t - VELOCITY_WINDOW
        recent = sum(1 for ts in node.recent_sends if ts >= cutoff)
        delta_v = recent - node.prev_velocity_5m
        node.prev_velocity_5m = recent

        if recent > 20 or delta_v >= 8:
            score += 0.40
        elif recent > 10 or delta_v >= 4:
            score += 0.25
        elif recent >= 4:
            score += 0.10

        # 2. Suspicious account pairing: shared device across multiple accounts (bot farm)
        dev = tx.get("sender_device", "unknown") or "unknown"
        shared_accts = len(self._device_accounts.get(dev, ()))
        if shared_accts >= 5:
            score += 0.45
        elif shared_accts >= 2:
            score += 0.35

        # Multiple devices on a single account
        if len(node.devices) > 5:
            score += 0.25

        # 3. Bot-like session duration (< 5 seconds)
        sess = float(tx.get("session_duration_sec", 30.0))
        if sess < 5.0:
            score += 0.20

        # 4. Geographic co-location of distinct sender & receiver (fraud factory)
        slat, slon = float(tx.get("sender_lat", 0.0)), float(tx.get("sender_lon", 0.0))
        rlat, rlon = float(tx.get("receiver_lat", 0.0)), float(tx.get("receiver_lon", 0.0))
        if (slat != 0.0 or slon != 0.0) and ((slat - rlat) ** 2 + (slon - rlon) ** 2) < 0.0001:
            score += 0.15

        # 5. Cash-out hub fan-in (many senders funneling to same receiver)
        if dst_node.account_id in self.G and self.G.in_degree(dst_node.account_id) >= 3:
            score += 0.25

        # 6. Synthetic / fresh account (< 48 hours)
        age_hrs = max(0.0, (t - node.first_seen) / 3600)
        if age_hrs < 48:
            score += 0.15
        elif age_hrs < 168:
            score += 0.05

        # 7. Rapid pass-through ratio
        if node.total_received > 0 and (node.total_sent / node.total_received) > 5:
            score += 0.10

        return min(1.0, score)

    def _node_features(self, node: NodeState, dst_node: NodeState, tx: dict, t: float) -> dict:
        """Extract feature vector for a node at time t."""
        cutoff = t - VELOCITY_WINDOW
        velocity_5m = sum(1 for ts in node.recent_sends if ts >= cutoff)
        velocity_1h = sum(1 for ts in node.recent_sends if ts >= t - 3600)
        amt = float(tx.get("amount", 0.0))

        return {
            "account_id":       node.account_id,
            "account_age_hrs":  max(0.0, (t - node.first_seen) / 3600),
            "total_sent":       node.total_sent,
            "total_received":   node.total_received,
            "tx_count":         node.tx_count,
            "velocity_5m":      velocity_5m,
            "velocity_1h":      velocity_1h,
            "n_devices":        len(node.devices),
            "suspicion":        node.suspicion,
            "amount":           amt,
            "dst_total_recv":   dst_node.total_received,
            "dst_in_degree":    self.G.in_degree(dst_node.account_id) if dst_node.account_id in self.G else 0,
            "shared_device_accts": len(self._device_accounts.get(tx.get("sender_device", ""), ())),
        }

    # ── Subgraph extraction ──────────────────────────────────────────────────

    def get_ego_subgraph(self, node_id: str, hops: int = 2) -> nx.DiGraph:
        """
        Return the k-hop ego subgraph around a node.
        This is what gets fed into the GNN / Fraud DNA extractor.
        """
        if node_id not in self.G:
            return nx.DiGraph()
        nodes = nx.ego_graph(self.G, node_id, radius=hops,
                             undirected=True).nodes()
        return self.G.subgraph(nodes).copy()

    def get_suspicious_subgraphs(self, threshold: float = 0.4) -> list[nx.DiGraph]:
        """
        Find connected components that contain at least one suspicious node.
        These are candidates for Fraud DNA extraction.
        """
        suspicious_nodes = {
            nid for nid, state in self._nodes.items()
            if state.suspicion >= threshold
        }
        if not suspicious_nodes:
            return []

        # Find connected components containing suspicious nodes
        undirected = self.G.to_undirected()
        components = []
        visited = set()
        for node in suspicious_nodes:
            if node in visited or node not in undirected:
                continue
            component = nx.node_connected_component(undirected, node)
            if component not in visited:
                components.append(self.G.subgraph(component).copy())
                visited.update(component)

        return components

    # ── Stats ────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "n_nodes": self.G.number_of_nodes(),
            "n_edges": self.G.number_of_edges(),
            "n_tracked_accounts": len(self._nodes),
        }

"""
engine/fraud_dna/extractor.py
──────────────────────────────
Extract a 128-dimensional Fraud DNA vector from a suspicious subgraph.

The DNA encodes:
  - Topology features  (32 dims): ring structure, centrality, motifs
  - Temporal features  (32 dims): timing patterns, burst characteristics
  - Financial features (32 dims): amount distributions, cash-out ratios
  - Identity features  (32 dims): account age, device sharing, geolocation
"""

import numpy as np
import networkx as nx
from dataclasses import dataclass
from typing import Optional


DNA_DIM       = 128
TOPO_DIM      = 32
TEMPORAL_DIM  = 32
FINANCIAL_DIM = 32
IDENTITY_DIM  = 32


@dataclass
class FraudDNA:
    vector:     np.ndarray          # (128,) normalized float32
    ring_id:    Optional[str]       # detected ring identifier
    n_nodes:    int
    n_edges:    int
    metadata:   dict                # human-readable breakdown


def _safe_stat(values: list, func) -> float:
    """Call func on values, return 0.0 if list is empty or errors."""
    try:
        if not values:
            return 0.0
        return float(func(values))
    except Exception:
        return 0.0


def extract_topology_features(G: nx.DiGraph) -> np.ndarray:
    """32-dimensional topology fingerprint."""
    if G.number_of_nodes() == 0:
        return np.zeros(TOPO_DIM)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    U       = G.to_undirected()

    # --- Degree statistics ---
    in_degrees  = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]
    all_degrees = [d for _, d in U.degree()]

    feats = [
        n_nodes,
        n_edges,
        n_edges / max(n_nodes, 1),                             # density
        _safe_stat(all_degrees, np.mean),                      # avg degree
        _safe_stat(all_degrees, np.std),                       # degree std
        _safe_stat(all_degrees, max),                          # max degree (hubs)
        _safe_stat(in_degrees,  np.mean),                      # avg in-degree
        _safe_stat(out_degrees, np.mean),                      # avg out-degree
        # --- Clustering ---
        nx.average_clustering(U) if n_nodes > 2 else 0.0,
        # --- Centrality proxy (betweenness is expensive; use degree centrality) ---
        _safe_stat(list(nx.degree_centrality(U).values()), np.mean),
        _safe_stat(list(nx.degree_centrality(U).values()), max),
        # --- Path length ---
        nx.average_shortest_path_length(U) if nx.is_connected(U) and n_nodes > 1 else 0.0,
        # --- Connected components ---
        nx.number_connected_components(U),
        # --- Diameter (approximation for speed) ---
        nx.diameter(U) if nx.is_connected(U) and n_nodes > 1 else 0.0,
        # --- Triangle count (ring motif indicator) ---
        sum(nx.triangles(U).values()) / 3,
        # --- Star pattern: nodes with degree 1 (mules) ---
        sum(1 for _, d in U.degree() if d == 1) / max(n_nodes, 1),
        # --- Hub pattern: nodes with degree > avg + 2*std ---
        sum(1 for _, d in U.degree() if d > _safe_stat(all_degrees, np.mean) + 2 * _safe_stat(all_degrees, np.std)) / max(n_nodes, 1),
        # --- Reciprocal edges (bidirectional transfers — common in rings) ---
        sum(1 for u, v in G.edges() if G.has_edge(v, u)) / max(n_edges, 1),
        # --- Source nodes (no incoming edges = entry points) ---
        sum(1 for _, d in G.in_degree() if d == 0) / max(n_nodes, 1),
        # --- Sink nodes (no outgoing edges = cash-out points) ---
        sum(1 for _, d in G.out_degree() if d == 0) / max(n_nodes, 1),
    ]

    # Pad/trim to TOPO_DIM
    feats = feats[:TOPO_DIM]
    feats += [0.0] * (TOPO_DIM - len(feats))
    return np.array(feats, dtype=np.float32)


def extract_temporal_features(G: nx.DiGraph) -> np.ndarray:
    """32-dimensional timing fingerprint."""
    timestamps = [
        d.get("timestamp", 0)
        for _, _, d in G.edges(data=True)
        if "timestamp" in d
    ]

    if len(timestamps) < 2:
        return np.zeros(TEMPORAL_DIM)

    timestamps = sorted(timestamps)
    intervals  = np.diff(timestamps)
    t_range    = timestamps[-1] - timestamps[0]

    # Time-of-day (hour) distribution entropy
    hours = [(t % 86400) / 3600 for t in timestamps]
    hist, _ = np.histogram(hours, bins=24, range=(0, 24), density=True)
    hour_entropy = float(-np.sum(h * np.log(h + 1e-9) for h in hist))

    feats = [
        t_range,                                             # burst duration (seconds)
        _safe_stat(list(intervals), np.mean),                # avg inter-tx interval
        _safe_stat(list(intervals), np.std),                 # interval variance
        _safe_stat(list(intervals), min),                    # fastest consecutive txs
        _safe_stat(list(intervals), max),                    # slowest
        hour_entropy,                                        # time-of-day spread
        hours[0] if hours else 0,                            # first tx hour
        t_range / max(len(timestamps), 1),                   # avg time between txs
        # Burst detection: fraction of txs in fastest 10% of time range
        sum(1 for t in timestamps if t - timestamps[0] < t_range * 0.1) / len(timestamps),
        # Night activity (10PM - 4AM = suspicious for UPI fraud)
        sum(1 for h in hours if h >= 22 or h <= 4) / len(hours),
        # Coefficient of variation of intervals
        (_safe_stat(list(intervals), np.std) / max(_safe_stat(list(intervals), np.mean), 1e-9)),
        len(timestamps),                                     # total edge count
    ]

    feats = feats[:TEMPORAL_DIM]
    feats += [0.0] * (TEMPORAL_DIM - len(feats))
    return np.array(feats, dtype=np.float32)


def extract_financial_features(G: nx.DiGraph) -> np.ndarray:
    """32-dimensional financial fingerprint."""
    amounts = [
        d.get("amount", 0)
        for _, _, d in G.edges(data=True)
        if "amount" in d
    ]

    if not amounts:
        return np.zeros(FINANCIAL_DIM)

    amounts = np.array(amounts, dtype=np.float32)

    # Cash-out ratio: outflow of sink nodes vs. total inflow of source nodes
    sink_nodes    = [n for n, d in G.out_degree() if d == 0]
    source_nodes  = [n for n, d in G.in_degree()  if d == 0]
    total_inflow  = sum(d.get("amount", 0) for _, _, d in G.edges(data=True)
                        if _ in source_nodes)
    total_outflow = sum(d.get("amount", 0) for _, _, d in G.edges(data=True)
                        if _ in sink_nodes)
    cashout_ratio = total_outflow / max(total_inflow, 1e-9)

    # Round number pattern (₹500, ₹1000 exact = suspicious)
    round_ratio = sum(1 for a in amounts if a % 500 == 0) / len(amounts)

    feats = [
        float(np.mean(amounts)),
        float(np.std(amounts)),
        float(np.min(amounts)),
        float(np.max(amounts)),
        float(np.sum(amounts)),
        float(np.percentile(amounts, 25)),
        float(np.percentile(amounts, 75)),
        float(np.percentile(amounts, 90)),
        cashout_ratio,
        round_ratio,
        len(sink_nodes),                                     # number of cash-out accounts
        len(source_nodes),                                   # number of source accounts
        total_outflow,
        total_inflow,
        float(np.sum(amounts) / max(G.number_of_nodes(), 1)),  # avg per node
        # Skewness of amounts
        float((np.mean(amounts) - np.median(amounts)) / max(np.std(amounts), 1e-9)),
    ]

    feats = feats[:FINANCIAL_DIM]
    feats += [0.0] * (FINANCIAL_DIM - len(feats))
    return np.array(feats, dtype=np.float32)


def extract_identity_features(G: nx.DiGraph, node_states: dict = None) -> np.ndarray:
    """32-dimensional identity/behavioral fingerprint."""
    if node_states is None:
        return np.zeros(IDENTITY_DIM)

    nodes_in_graph = list(G.nodes())
    states = [node_states.get(n) for n in nodes_in_graph if node_states.get(n)]

    if not states:
        return np.zeros(IDENTITY_DIM)

    account_ages    = [s.last_seen - s.first_seen for s in states]
    device_counts   = [len(s.devices) for s in states]
    tx_counts       = [s.tx_count for s in states]
    suspicion_scores = [s.suspicion for s in states]

    # Device sharing: count accounts sharing at least one device fingerprint
    all_devices = {}
    for s in states:
        for d in s.devices:
            all_devices.setdefault(d, 0)
            all_devices[d] += 1
    shared_device_ratio = sum(1 for c in all_devices.values() if c > 1) / max(len(all_devices), 1)
    max_device_sharing  = max(all_devices.values()) if all_devices else 0

    feats = [
        _safe_stat(account_ages, np.mean) / 86400,           # avg account age (days)
        _safe_stat(account_ages, min)     / 86400,           # youngest account (days)
        _safe_stat(account_ages, np.std)  / 86400,           # age variance
        sum(1 for a in account_ages if a < 86400 * 7) / max(len(account_ages), 1),  # fraction < 1 week old
        _safe_stat(device_counts, np.mean),                  # avg devices per account
        shared_device_ratio,                                 # fraction of shared devices
        max_device_sharing / max(len(states), 1),            # max sharing ratio
        _safe_stat(tx_counts, np.mean),                      # avg tx count
        _safe_stat(tx_counts, np.std),                       # tx count variance
        _safe_stat(suspicion_scores, np.mean),               # avg suspicion
        _safe_stat(suspicion_scores, max),                   # max suspicion in ring
        sum(1 for s in suspicion_scores if s > 0.5) / max(len(suspicion_scores), 1),
    ]

    feats = feats[:IDENTITY_DIM]
    feats += [0.0] * (IDENTITY_DIM - len(feats))
    return np.array(feats, dtype=np.float32)


def extract_fraud_dna(
    subgraph:    nx.DiGraph,
    node_states: dict = None,
    ring_id:     str  = None,
) -> FraudDNA:
    """
    Extract a full 128-dimensional Fraud DNA from a suspicious subgraph.

    Args:
        subgraph:    The suspicious nx.DiGraph
        node_states: Dict[account_id -> NodeState] from IncrementalGraph
        ring_id:     Optional identifier for this ring

    Returns:
        FraudDNA with normalized vector ready for FAISS insertion/search
    """
    topo     = extract_topology_features(subgraph)
    temporal = extract_temporal_features(subgraph)
    financial = extract_financial_features(subgraph)
    identity  = extract_identity_features(subgraph, node_states)

    raw = np.concatenate([topo, temporal, financial, identity]).astype(np.float32)
    assert raw.shape == (DNA_DIM,), f"Expected {DNA_DIM}, got {raw.shape}"

    # Log-compress unbounded scales (rupee totals, durations) so topology/timing/identity stay balanced
    compressed = np.sign(raw) * np.log1p(np.abs(raw))

    # L2 normalize (required for cosine similarity via inner product in FAISS)
    norm = np.linalg.norm(compressed)
    if norm > 1e-9:
        normalized = (compressed / norm).astype(np.float32)
    else:
        normalized = compressed.astype(np.float32)

    return FraudDNA(
        vector   = normalized,
        ring_id  = ring_id,
        n_nodes  = subgraph.number_of_nodes(),
        n_edges  = subgraph.number_of_edges(),
        metadata = {
            "topology":  topo.tolist(),
            "temporal":  temporal.tolist(),
            "financial": financial.tolist(),
            "identity":  identity.tolist(),
        }
    )

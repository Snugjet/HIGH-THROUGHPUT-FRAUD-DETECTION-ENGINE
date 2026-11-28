"""
engine/causal/ring_analysis.py
───────────────────────────────
Causal graph intervention analysis.

For a detected fraud ring, computes the "causal impact" of each node:
  - Remove the node → measure how much the ring's functionality drops
  - High causal impact = ringleader / critical hub
  - Low causal impact = replaceable mule

Output: ranked list of nodes with causal impact scores + intervention recommendations.
"""

import networkx as nx
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class NodeRole:
    account_id:     str
    causal_impact:  float          # 0.0 → 1.0 (1.0 = removing this node kills the ring)
    role:           str            # "RINGLEADER", "RELAY", "MULE", "CASH_OUT"
    in_degree:      int
    out_degree:     int
    betweenness:    float
    recommendation: str


@dataclass
class CausalAnalysis:
    ring_id:        Optional[str]
    n_nodes:        int
    n_edges:        int
    node_roles:     list[NodeRole]
    ringleaders:    list[str]      # account IDs to freeze
    min_intervention: int          # how many nodes to freeze to neutralize ring
    disruption_at_min: float       # % disruption with min intervention
    total_volume:   float
    projected_loss: float


def _ring_functionality(G: nx.DiGraph, nodes: set) -> float:
    """
    Measure a ring's ability to move money from sources to cash-out points.
    Returns 0.0 (fully disrupted) to 1.0 (fully functional).
    """
    if len(nodes) < 2:
        return 0.0

    subG    = G.subgraph(nodes)
    sources = {n for n in nodes if subG.in_degree(n)  == 0}
    sinks   = {n for n in nodes if subG.out_degree(n) == 0}

    if not sources or not sinks:
        # If no clear source/sink, use connectivity as proxy
        return 1.0 if nx.is_weakly_connected(subG) else 0.5

    reachable = 0
    total     = len(sources) * len(sinks)
    for s in sources:
        reachable += len(nx.descendants(subG, s) & sinks)

    return reachable / max(total, 1)


def analyze_ring(
    subgraph:   nx.DiGraph,
    ring_id:    str = None,
    node_states: dict = None,
) -> CausalAnalysis:
    """
    Run causal intervention analysis on a detected fraud ring.
    Bounded to <=40 nodes and single-BFS reachability so hot-path latency stays <3ms.
    """
    if subgraph.number_of_nodes() == 0:
        return CausalAnalysis(
            ring_id=ring_id, n_nodes=0, n_edges=0,
            node_roles=[], ringleaders=[], min_intervention=0,
            disruption_at_min=0.0, total_volume=0.0, projected_loss=0.0
        )

    # Bound subgraph to top 40 highest-degree nodes to guarantee O(1) latency at scale
    if subgraph.number_of_nodes() > 40:
        top_nodes = [
            n for n, _ in sorted(subgraph.degree(), key=lambda x: x[1], reverse=True)[:40]
        ]
        subgraph = subgraph.subgraph(top_nodes)

    nodes       = set(subgraph.nodes())
    baseline    = _ring_functionality(subgraph, nodes)
    n_nodes     = subgraph.number_of_nodes()

    # --- Sampled betweenness centrality (fast even on dense subgraphs) ---
    try:
        betweenness = nx.betweenness_centrality(
            subgraph, k=min(10, n_nodes), normalized=True
        )
    except Exception:
        betweenness = {n: 0.0 for n in nodes}

    # --- Causal impact on top candidate hubs/sinks (<=15 nodes for <2ms latency) ---
    candidates = [
        n for n, _ in sorted(subgraph.degree(), key=lambda x: x[1], reverse=True)[:15]
    ]
    causal_impacts = {n: 0.0 for n in nodes}
    for node in candidates:
        remaining = nodes - {node}
        disrupted = _ring_functionality(subgraph, remaining)
        impact    = (baseline - disrupted) / max(baseline, 1e-9)
        causal_impacts[node] = max(0.0, impact)

    # --- Classify node roles ---
    node_roles = []
    for node in nodes:
        in_d  = subgraph.in_degree(node)
        out_d = subgraph.out_degree(node)
        impact = causal_impacts[node]
        bw     = betweenness.get(node, 0.0)

        if out_d == 0:
            role = "CASH_OUT"
        elif in_d == 0:
            role = "SOURCE"
        elif impact >= 0.6 or bw >= 0.3:
            role = "RINGLEADER"
        elif impact >= 0.2:
            role = "RELAY"
        else:
            role = "MULE"

        if role in ("RINGLEADER", "CASH_OUT"):
            recommendation = "FREEZE IMMEDIATELY"
        elif role == "RELAY":
            recommendation = "FLAG FOR REVIEW"
        else:
            recommendation = "MONITOR"

        node_roles.append(NodeRole(
            account_id    = node,
            causal_impact = round(impact, 4),
            role          = role,
            in_degree     = in_d,
            out_degree    = out_d,
            betweenness   = round(bw, 4),
            recommendation = recommendation,
        ))

    # Sort by causal impact descending
    node_roles.sort(key=lambda x: x.causal_impact, reverse=True)

    # --- Find minimum intervention set ---
    # Greedy: add nodes by causal impact until disruption >= 95%
    ringleaders = []
    cumulative_disrupted = 0.0
    remaining = nodes.copy()

    for nr in node_roles:
        if cumulative_disrupted >= 0.95:
            break
        ringleaders.append(nr.account_id)
        remaining.discard(nr.account_id)
        cumulative_disrupted = 1.0 - _ring_functionality(subgraph, remaining) / max(baseline, 1e-9)

    disruption_at_min = min(1.0, cumulative_disrupted)

    # --- Financial summary ---
    amounts = [d.get("amount", 0) for _, _, d in subgraph.edges(data=True)]
    total_volume   = sum(amounts)
    projected_loss = total_volume  # if ring completes, all is lost

    return CausalAnalysis(
        ring_id           = ring_id,
        n_nodes           = n_nodes,
        n_edges           = subgraph.number_of_edges(),
        node_roles        = node_roles,
        ringleaders       = ringleaders,
        min_intervention  = len(ringleaders),
        disruption_at_min = round(disruption_at_min, 4),
        total_volume      = round(total_volume, 2),
        projected_loss    = round(projected_loss, 2),
    )


def format_analysis(analysis: CausalAnalysis) -> str:
    """Human-readable summary for the LLM explainer."""
    top5 = analysis.node_roles[:5]
    lines = [
        f"Ring ID: {analysis.ring_id or 'Unknown'}",
        f"Scale: {analysis.n_nodes} accounts, {analysis.n_edges} transactions",
        f"Total volume at risk: ₹{analysis.total_volume:,.2f}",
        f"",
        f"Top {len(top5)} nodes by causal impact:",
    ]
    for nr in top5:
        lines.append(
            f"  {nr.account_id}  [{nr.role}]  "
            f"Impact={nr.causal_impact:.0%}  → {nr.recommendation}"
        )

    lines += [
        f"",
        f"Minimum intervention: freeze {analysis.min_intervention} account(s) → "
        f"{analysis.disruption_at_min:.0%} ring disruption",
        f"Accounts to freeze: {', '.join(analysis.ringleaders[:5])}",
    ]
    return "\n".join(lines)

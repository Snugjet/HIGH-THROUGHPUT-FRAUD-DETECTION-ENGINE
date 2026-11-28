"""
scripts/test_pipeline.py
─────────────────────────
End-to-end pipeline smoke test.
Verifies all components without needing Kafka, GPU, or Ollama.

Runs in ~10 seconds on any machine.

Usage:
    python scripts/test_pipeline.py
    python scripts/test_pipeline.py --verbose
"""

import sys
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time
import uuid
import random
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table   import Table
from rich.panel   import Panel

console = Console()
PASS = "[bold green]✓ PASS[/]"
FAIL = "[bold red]✗ FAIL[/]"
SKIP = "[dim]⊘ SKIP[/]"


def test(name: str, fn, verbose=False):
    try:
        t0  = time.perf_counter()
        out = fn()
        ms  = (time.perf_counter() - t0) * 1000
        console.print(f"  {PASS}  {name}  [dim]({ms:.1f} ms)[/]")
        if verbose and out:
            console.print(f"       [dim]{out}[/]")
        return True, ms
    except Exception as e:
        console.print(f"  {FAIL}  {name}  [red]{e}[/]")
        return False, 0


def make_tx(is_fraud=False, ring_id=None):
    """Generate a fake transaction dict."""
    return {
        "tx_id":         str(uuid.uuid4()),
        "sender_id":     f"ACC_{random.randint(0,999):04d}",
        "receiver_id":   f"ACC_{random.randint(1000,1999):04d}",
        "amount":        round(random.uniform(100, 20000), 2),
        "timestamp":     time.time() + random.uniform(-300, 0),
        "sender_bank":   "SBI",
        "receiver_bank": "HDFC",
        "sender_device": f"DEV_{random.randint(0,50):04d}" if not is_fraud else "DEV_SHARED",
        "sender_lat":    19.076 + random.gauss(0, 0.01),
        "sender_lon":    72.877 + random.gauss(0, 0.01),
        "receiver_lat":  28.613 + random.gauss(0, 0.01),
        "receiver_lon":  77.209 + random.gauss(0, 0.01),
        "session_duration_sec": random.uniform(2, 60) if not is_fraud else random.uniform(1, 3),
        "is_fraud":      is_fraud,
        "ring_id":       ring_id,
    }


def run_all(verbose=False):
    console.print(Panel(
        "[bold blue]SW-05 End-to-End Pipeline Smoke Test[/]\n"
        "Testing all components without Kafka/GPU/Ollama",
        border_style="blue"
    ))

    results = {}

    # ── 1. Data Simulator ────────────────────────────────────────────────────
    console.print("\n[cyan]1. Data Simulator[/]")

    ok, ms = test("Import simulator", lambda: __import__("data.simulator"), verbose)
    results["simulator_import"] = ok

    if ok:
        from data.simulator import FraudRingGenerator, make_normal_tx, AccountPool
        pool = AccountPool()

        ok, ms = test("Normal transaction", lambda: make_normal_tx(pool, time.time()), verbose)
        results["normal_tx"] = ok

        ok, ms = test("Fraud ring (20 accts)", lambda: (
            ring := FraudRingGenerator(ring_size=20),
            warmup  := ring.generate_warmup_txs(time.time() - 3600),
            cashout := ring.generate_cashout_txs(time.time()),
            f"warmup={len(warmup)}, cashout={len(cashout)}"
        )[-1], verbose)
        results["fraud_ring"] = ok

    # ── 2. Incremental Graph ─────────────────────────────────────────────────
    console.print("\n[cyan]2. Incremental Graph (CPU)[/]")

    from engine.graph.incremental_graph import IncrementalGraph
    graph = IncrementalGraph(window_minutes=30)

    ok, ms = test("Add 1000 transactions", lambda: [
        graph.add_transaction(make_tx()) for _ in range(1000)
    ], verbose)
    results["graph_insert"] = ok

    ok, ms = test("Graph stats", lambda: str(graph.stats()), verbose)
    results["graph_stats"] = ok

    ok, ms = test("Ego subgraph (2-hop)", lambda: (
        sg := graph.get_ego_subgraph(list(graph._nodes.keys())[0], hops=2),
        f"nodes={sg.number_of_nodes()}"
    )[-1], verbose)
    results["ego_subgraph"] = ok

    # ── 3. Fraud DNA ─────────────────────────────────────────────────────────
    console.print("\n[cyan]3. Fraud DNA Extractor + FAISS Matcher[/]")

    from engine.fraud_dna.extractor import extract_fraud_dna
    from engine.fraud_dna.matcher   import FraudDNAMatcher

    # Build a suspicious subgraph
    ring_graph = IncrementalGraph()
    ring_id    = "TEST-RING-001"
    ring_txs   = FraudRingGenerator(ring_size=15).generate_cashout_txs(time.time())
    for tx in ring_txs:
        ring_graph.add_transaction(tx.to_dict())
    sg = ring_graph.get_suspicious_subgraphs(threshold=0.0)
    sg = sg[0] if sg else ring_graph.G

    ok, ms = test("Extract Fraud DNA", lambda: (
        dna := extract_fraud_dna(sg, ring_graph._nodes, ring_id),
        f"vector shape={dna.vector.shape}, norm={dna.vector @ dna.vector:.4f}"
    )[-1], verbose)
    results["dna_extract"] = ok

    matcher = FraudDNAMatcher()
    if matcher._n_added == 0:
        matcher.add_seed_families()

    ok, ms = test("FAISS search (top-5 families)", lambda: (
        dna    := extract_fraud_dna(sg, ring_graph._nodes, ring_id),
        matches := matcher.search(dna.vector, k=5),
        f"best={matches[0].family_name} ({matches[0].confidence_pct}%)" if matches else "no matches"
    )[-1], verbose)
    results["faiss_search"] = ok

    ok, ms = test("Add new family to index", lambda: (
        import_numpy := __import__("numpy"),
        vec := import_numpy.random.randn(128).astype("float32"),
        fid := matcher.add_family(vec / import_numpy.linalg.norm(vec), {"name": "Test-Family"}),
        f"family_id={fid}"
    )[-1], verbose)
    results["faiss_add"] = ok

    # ── 4. Causal Analysis ───────────────────────────────────────────────────
    console.print("\n[cyan]4. Causal Ring Analysis[/]")

    from engine.causal.ring_analysis import analyze_ring, format_analysis

    ok, ms = test("Analyze ring (causal impact)", lambda: (
        ca := analyze_ring(sg, ring_id, ring_graph._nodes),
        f"nodes={ca.n_nodes}, ringleaders={ca.ringleaders[:2]}, disruption={ca.disruption_at_min:.0%}"
    )[-1], verbose)
    results["causal_analysis"] = ok

    # ── 5. Full Backend Engine ───────────────────────────────────────────────
    console.print("\n[cyan]5. FraudEngine Backend (CPU mode)[/]")

    from engine.backend import FraudEngine
    engine = FraudEngine(force_cpu=True, enable_llm=False)

    ok, ms = test("Engine init (CPU mode)", lambda: f"mode={engine.mode}", verbose)
    results["engine_init"] = ok

    # Score 100 normal transactions
    lat_buf = []
    def score_100():
        for _ in range(100):
            t0  = time.perf_counter()
            d   = engine.score_transaction(make_tx())
            lat_buf.append((time.perf_counter() - t0) * 1000)
        import numpy as np
        return f"p50={np.percentile(lat_buf,50):.2f}ms p99={np.percentile(lat_buf,99):.2f}ms"

    ok, ms = test("Score 100 normal txs", score_100, verbose)
    results["score_normal"] = ok

    # Score a fraud ring
    fraud_ring = FraudRingGenerator(ring_size=12)
    fraud_txs  = fraud_ring.generate_cashout_txs(time.time())

    decisions = []
    def score_ring():
        for tx in fraud_txs:
            d = engine.score_transaction(tx.to_dict())
            decisions.append(d)
        blocked = sum(1 for d in decisions if d.action == "BLOCK")
        return f"blocked={blocked}/{len(fraud_txs)}"

    ok, ms = test("Score fraud ring (12 accts)", score_ring, verbose)
    results["score_fraud"] = ok

    # ── 6. RL Threshold Agent ────────────────────────────────────────────────
    console.print("\n[cyan]6. RL Threshold Agent[/]")

    from engine.rl.threshold_agent import ThresholdAgent
    agent = ThresholdAgent()   # will use rule-based fallback if no model

    ok, ms = test("Rule-based threshold (normal)", lambda: (
        t := agent.get_threshold({"tx_volume_5min": 500, "active_ring_count": 0}),
        f"threshold={t:.3f}"
    )[-1], verbose)
    results["rl_normal"] = ok

    ok, ms = test("Rule-based threshold (high risk 3AM)", lambda: (
        t := agent._rule_based_threshold({"tx_volume_5min": 50, "active_ring_count": 3}),
        f"threshold={t:.3f}"
    )[-1], verbose)
    results["rl_highrisk"] = ok

    # ── 7. Throughput benchmark ──────────────────────────────────────────────
    console.print("\n[cyan]7. Throughput Benchmark[/]")

    bench_engine = FraudEngine(force_cpu=True, enable_llm=False)
    N = 2000
    times = []

    def benchmark():
        for _ in range(N):
            t0 = time.perf_counter()
            bench_engine.score_transaction(make_tx())
            times.append((time.perf_counter() - t0) * 1000)
        import numpy as np
        tps = N / sum(times) * 1000
        return (
            f"N={N} | TPS={tps:.0f} | "
            f"p50={np.percentile(times,50):.2f}ms | "
            f"p95={np.percentile(times,95):.2f}ms | "
            f"p99={np.percentile(times,99):.2f}ms"
        )

    ok, ms = test(f"Score {N} transactions (CPU throughput)", benchmark, verbose)
    results["throughput"] = ok

    # ── Summary ──────────────────────────────────────────────────────────────
    console.print()
    n_pass = sum(1 for v in results.values() if v)
    n_fail = sum(1 for v in results.values() if not v)

    table = Table(title="Test Results", border_style="blue")
    table.add_column("Test", style="dim")
    table.add_column("Result", justify="center")

    for name, passed in results.items():
        table.add_row(name.replace("_"," ").title(), "[green]PASS[/]" if passed else "[red]FAIL[/]")

    console.print(table)
    console.print(Panel(
        f"[bold]{'✓' if n_fail==0 else '⚠'} {n_pass}/{n_pass+n_fail} tests passed[/]"
        + (f"\n[red]{n_fail} test(s) failed — check errors above[/]" if n_fail else
           "\n[green]All systems operational. Ready for demo.[/]"),
        border_style="green" if n_fail == 0 else "yellow"
    ))

    return n_fail == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    success = run_all(args.verbose)
    sys.exit(0 if success else 1)

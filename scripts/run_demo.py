"""
scripts/run_demo.py
────────────────────
One-command demo launcher.

What it does:
  1. Checks Docker + Kafka health
  2. Generates a small dataset if needed
  3. Starts the FastAPI server (background)
  4. Starts the Kafka producer (replaying the dataset)
  5. Opens the dashboard in the browser

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --tps 2000 --mode stream
"""

import subprocess
import sys
import time
import os
import argparse
import threading
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run(cmd: str, cwd: str = ROOT, **kwargs):
    return subprocess.run(cmd, shell=True, cwd=cwd, **kwargs)


def run_bg(cmd: str, cwd: str = ROOT) -> subprocess.Popen:
    return subprocess.Popen(cmd, shell=True, cwd=cwd)


def wait_for_port(port: int, timeout: int = 30) -> bool:
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.5)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tps",    type=int,   default=500)
    parser.add_argument("--mode",   choices=["replay", "stream"], default="replay")
    parser.add_argument("--no-kafka", action="store_true", help="Skip Kafka (REST-only mode)")
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║   SW-05 Fraud Detection Engine — Demo Launcher       ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # 1. Generate dataset if needed
    dataset = os.path.join(ROOT, "data", "transactions.csv")
    if not os.path.exists(dataset):
        print("▶ Generating synthetic dataset (200k transactions)...")
        run(f"{sys.executable} data/simulator.py --mode dataset --n_tx 200000 --output {dataset}")
        print("  ✓ Dataset ready\n")
    else:
        print(f"  ✓ Dataset exists: {dataset}\n")

    # 2. Start Kafka (Docker)
    if not args.no_kafka:
        print("▶ Starting Kafka...")
        result = run("docker compose up -d kafka", capture_output=True, text=True)
        if result.returncode != 0:
            print("  ⚠ Docker/Kafka not available. Running in REST-only mode.")
            print("    (Install Docker Desktop and run: docker compose up -d)\n")
        else:
            print("  ✓ Kafka started\n")

    # 3. Start FastAPI server
    print("▶ Starting FastAPI server on http://localhost:8000 ...")
    server_proc = run_bg(f"{sys.executable} -m uvicorn api.server:app --host 0.0.0.0 --port 8000")
    if not wait_for_port(8000, timeout=15):
        print("  ✗ Server failed to start. Check for errors.")
        sys.exit(1)
    print("  ✓ Server ready at http://localhost:8000\n")

    # 4. Start Kafka producer (if Kafka available)
    producer_proc = None
    if not args.no_kafka:
        print(f"▶ Starting transaction producer ({args.tps} TPS, {args.mode} mode)...")
        if args.mode == "replay":
            cmd = f"{sys.executable} streaming/producer.py --mode replay --file {dataset} --speed 20"
        else:
            cmd = f"{sys.executable} streaming/producer.py --mode stream --tps {args.tps}"
        producer_proc = run_bg(cmd)
        print("  ✓ Producer running\n")
    else:
        print("  ℹ Kafka skipped. Use POST /transaction to inject transactions.\n")

    # 5. Open dashboard
    dashboard_url = "http://localhost:8000/static/index.html"
    print(f"▶ Opening dashboard: {dashboard_url}")
    time.sleep(1)
    webbrowser.open(dashboard_url)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  Dashboard : http://localhost:8000/static/index.html")
    print("  API docs  : http://localhost:8000/docs")
    print("  Metrics   : http://localhost:8000/metrics")
    print("  Press Ctrl+C to stop all services.")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    try:
        server_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server_proc.terminate()
        if producer_proc:
            producer_proc.terminate()


if __name__ == "__main__":
    main()

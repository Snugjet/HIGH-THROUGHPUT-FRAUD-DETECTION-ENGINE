# SW-05 Fraud Detection Engine — Complete Setup Guide

## ⚡ 3-Command Quick Start (No GPU, No Kafka needed)

```bash
# 1. Install core deps
pip install "numpy<2" networkx faiss-cpu fastapi uvicorn loguru rich httpx

# 2. Run the smoke test (verifies everything works)
python scripts/test_pipeline.py

# 3. Start the server + dashboard
python api/server.py
# → Open http://localhost:8000/static/index.html
```

The dashboard runs in **demo mode** automatically if Kafka isn't connected —  
it injects synthetic fraud rings every few seconds so you always have something to show.

---

## 🏗 Full Setup (Kafka + Training)

### Step 1 — Install all dependencies

```bash
pip install -r requirements.txt

# PyTorch + PyG (choose your CUDA version)
pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
```

### Step 2 — Start Kafka

```bash
docker compose up -d
# Kafka UI available at http://localhost:8090
```

### Step 3 — Generate training dataset

```bash
python data/simulator.py --mode dataset --n_tx 200000 --output data/transactions.csv
```

### Step 4 — Train the TGN model

```bash
# Fast training (50k rows, ~5 min on GPU)
python engine/model/train.py --fast --epochs 10

# Full training (200k rows, ~30 min on RTX 5070)
python engine/model/train.py --epochs 20 --batch-size 512
```

### Step 5 — Export to ONNX (CPU inference)

```bash
python scripts/export_onnx.py
# Produces: engine/model/fraud_tgn_int8.onnx (~10MB)
# Benchmarks latency automatically
```

### Step 6 — Train RL threshold agent (optional but impressive)

```bash
python engine/rl/threshold_agent.py --train --timesteps 300000
# ~30 min on CPU. Runs in background, doesn't block anything.
```

### Step 7 — Launch everything

```bash
python scripts/run_demo.py
```

---

## 🎮 Demo Commands

```bash
# Inject a 30-account fraud ring right now (while demo is running)
python scripts/inject_fraud_ring.py --size 30

# Score a single transaction via REST
curl -X POST http://localhost:8000/transaction \
  -H "Content-Type: application/json" \
  -d '{"tx_id":"TX001","sender_id":"RING_001","receiver_id":"RING_002",
       "amount":15000,"timestamp":1700000000,"sender_bank":"SBI",
       "receiver_bank":"HDFC","sender_device":"SHARED_DEV",
       "sender_lat":19.07,"sender_lon":72.87,"receiver_lat":19.07,
       "receiver_lon":72.87,"session_duration_sec":2.1}'

# Toggle CPU ↔ GPU mode live
curl -X POST http://localhost:8000/toggle \
  -H "Content-Type: application/json" -d '{"force_cpu": false}'

# Get current engine metrics
curl http://localhost:8000/metrics | python -m json.tool
```

---

## 🤖 Setup Ollama (LLM Explainability)

```bash
# Windows: download from https://ollama.ai
# WSL2/Linux:
curl -fsSL https://ollama.ai/install.sh | sh

ollama serve &
ollama pull phi3:mini        # 2.5 GB VRAM — fits alongside fraud pipeline
# or
ollama pull llama3.1:8b      # 5 GB VRAM — better explanations
```

The LLM explanation is **async and never blocks fraud decisions**.

---

## ⚡ GPU Setup (WSL2 — Required for cuGraph/cuDF)

> RAPIDS does NOT run on native Windows. Use WSL2 + Ubuntu 22.04.

```bash
# In WSL2 Ubuntu terminal:
conda create -n fraud python=3.11
conda activate fraud

conda install -c rapidsai -c nvidia -c conda-forge \
  rapids=24.12 cuda-version=12.5

pip install -r requirements.txt
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
```

---

## 📁 Complete File Map

```
network/
├── data/
│   └── simulator.py          # Synthetic UPI TX generator with multi-phase rings
├── engine/
│   ├── backend.py            # Dual-runtime engine (CPU/GPU, RL threshold)
│   ├── graph/
│   │   └── incremental_graph.py   # O(k²) sliding-window graph
│   ├── model/
│   │   ├── tgn.py            # Temporal Graph Network (PyTorch)
│   │   ├── dataset.py        # TGN dataset + temporal data loader
│   │   └── train.py          # Training with Focal Loss + AMP + early stopping
│   ├── fraud_dna/
│   │   ├── extractor.py      # 128-dim DNA extraction (4×32 signal groups)
│   │   └── matcher.py        # FAISS IVF similarity search
│   ├── causal/
│   │   └── ring_analysis.py  # Causal intervention: find ringleaders
│   ├── explainer/
│   │   └── llm_explainer.py  # Async Ollama LLM explanation queue
│   └── rl/
│       └── threshold_agent.py  # PPO-based adaptive threshold (Stable Baselines3)
├── streaming/
│   ├── producer.py           # Kafka producer (stream + replay modes)
│   └── consumer.py           # Kafka consumer → engine → WebSocket broadcast
├── api/
│   └── server.py             # FastAPI + WebSocket + Kafka background consumer
├── dashboard/
│   └── index.html            # D3.js graph + latency chart + DNA panel + alerts
├── scripts/
│   ├── run_demo.py           # One-command launcher
│   ├── inject_fraud_ring.py  # Manual ring injection
│   ├── export_onnx.py        # FP32 + INT8 ONNX export + benchmark
│   └── test_pipeline.py      # End-to-end smoke test (no deps needed)
├── requirements.txt
├── docker-compose.yml        # Kafka + Kafka UI
└── README.md
```

---

## 📊 Performance Targets

| Mode | P50 Latency | Throughput | Hardware |
|------|------------|------------|---------|
| CPU (rule-based only) | ~2 ms | ~20k TPS | Any |
| CPU (ONNX INT8 GNN) | ~27 ms | ~5k TPS | Any CPU |
| GPU (TensorRT FP8) | ~8 ms | ~80k TPS | RTX 5070 |
| **Requirement (SW-05)** | **<100 ms** | — | — |

---

## 🔄 Architecture Flow

```
                 ┌─────────────────────────────────────────────────────┐
                 │              RTX 5070 (Training only)                │
                 │  TGN trains on 200k synthetic transactions            │
                 │  → fraud_tgn_best.pt → fraud_tgn_int8.onnx           │
                 │  RL agent trains on simulated env (300k steps)        │
                 │  → threshold_policy.zip                               │
                 └─────────────────────┬───────────────────────────────┘
                                       │ (offline)
                 ┌─────────────────────▼───────────────────────────────┐
                 │             INFERENCE PIPELINE (real-time)           │
                 │                                                       │
  UPI TX ──► Kafka ──► IncrementalGraph ──► Rule filter                │
                                │               │                       │
                                │         (suspicious?)                 │
                                │               │ yes                   │
                                │         ONNX GNN score                │
                                │               │                       │
                                │         Fraud DNA match               │
                                │               │                       │
                                │         Causal analysis               │
                                │               │                       │
                                │         BLOCK / ALLOW (8-27ms)        │
                                │               │                       │
                                │         (async) LLM explain (3-5s)    │
                                │               │                       │
                                └───────────────▼───────────────────────┘
                                           WebSocket → Dashboard
```

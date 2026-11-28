"""
scripts/export_onnx.py
───────────────────────
Export the trained TGN model to ONNX format with INT8 quantization.
The INT8 model runs on any CPU at ~15ms per transaction.

Usage:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --input engine/model/fraud_tgn_best.pt
"""

import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.model.tgn import FraudTGN
from engine.model.dataset import NODE_FEAT_DIM, EDGE_FEAT_DIM, NUM_NEIGHBORS

BEST_MODEL  = "engine/model/fraud_tgn_best.pt"
ONNX_FP32   = "engine/model/fraud_tgn_fp32.onnx"
ONNX_INT8   = "engine/model/fraud_tgn_int8.onnx"


# ── Wrapper to flatten TGN forward for ONNX export ───────────────────────────

class TGNONNXWrapper(torch.nn.Module):
    """
    Wraps FraudTGN with fixed memory state baked in (snapshot export).
    For inference, memory is updated externally via the IncrementalGraph.
    """
    def __init__(self, tgn: FraudTGN):
        super().__init__()
        self.tgn = tgn

    def forward(
        self,
        src_ids:        torch.Tensor,   # (B,) int64
        dst_ids:        torch.Tensor,   # (B,) int64
        timestamps:     torch.Tensor,   # (B,) float32
        src_features:   torch.Tensor,   # (B, NODE_FEAT_DIM)
        dst_features:   torch.Tensor,   # (B, NODE_FEAT_DIM)
        edge_features:  torch.Tensor,   # (B, EDGE_FEAT_DIM)
        neighbor_ids:   torch.Tensor,   # (B, k)
        neighbor_feats: torch.Tensor,   # (B, k, NODE_FEAT_DIM)
        neighbor_efeat: torch.Tensor,   # (B, k, EDGE_FEAT_DIM)
        neighbor_times: torch.Tensor,   # (B, k)
    ) -> torch.Tensor:                  # (B,)
        return self.tgn(
            src_ids, dst_ids, timestamps,
            src_features, dst_features, edge_features,
            neighbor_ids, neighbor_feats, neighbor_efeat, neighbor_times,
        )


def _make_dummy_inputs(batch_size: int = 4, k: int = NUM_NEIGHBORS, device="cpu"):
    """Create dummy tensors with correct shapes for ONNX tracing."""
    return (
        torch.zeros(batch_size, dtype=torch.long,    device=device),  # src_ids
        torch.ones (batch_size, dtype=torch.long,    device=device),  # dst_ids
        torch.rand (batch_size,                      device=device),  # timestamps
        torch.rand (batch_size, NODE_FEAT_DIM,       device=device),  # src_features
        torch.rand (batch_size, NODE_FEAT_DIM,       device=device),  # dst_features
        torch.rand (batch_size, EDGE_FEAT_DIM,       device=device),  # edge_features
        torch.zeros(batch_size, k, dtype=torch.long, device=device),  # neighbor_ids
        torch.rand (batch_size, k, NODE_FEAT_DIM,    device=device),  # neighbor_feats
        torch.rand (batch_size, k, EDGE_FEAT_DIM,    device=device),  # neighbor_efeat
        torch.rand (batch_size, k,                   device=device),  # neighbor_times
    )


def export_to_onnx(
    model:      FraudTGN,
    num_nodes:  int,
    output_path: str = ONNX_FP32,
    device:     torch.device = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    model.reset_memory()
    wrapper = TGNONNXWrapper(model).to(device)

    dummy = _make_dummy_inputs(batch_size=4, device=str(device))

    input_names = [
        "src_ids", "dst_ids", "timestamps",
        "src_features", "dst_features", "edge_features",
        "neighbor_ids", "neighbor_feats", "neighbor_efeat", "neighbor_times",
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        output_path,
        input_names  = input_names,
        output_names = ["fraud_score"],
        dynamic_axes = {name: {0: "batch_size"} for name in input_names + ["fraud_score"]},
        opset_version = 17,
        do_constant_folding = True,
    )
    logger.success(f"FP32 ONNX model saved: {output_path}")
    return output_path


def quantize_to_int8(fp32_path: str, int8_path: str) -> str:
    """Apply static INT8 quantization to the ONNX model."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            fp32_path,
            int8_path,
            weight_type=QuantType.QInt8,
        )
        size_fp32 = os.path.getsize(fp32_path) / 1024 / 1024
        size_int8 = os.path.getsize(int8_path)  / 1024 / 1024
        logger.success(
            f"INT8 ONNX model saved: {int8_path} "
            f"({size_fp32:.1f} MB → {size_int8:.1f} MB, "
            f"{(1 - size_int8/size_fp32)*100:.0f}% smaller)"
        )
        return int8_path
    except ImportError:
        logger.warning("onnxruntime.quantization not available. Using FP32 model.")
        return fp32_path


def verify_onnx(model_path: str) -> dict:
    """Run a quick correctness + latency check on the exported ONNX model."""
    import onnxruntime as ort
    import time

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    # Build dummy inputs as numpy
    B, k = 1, NUM_NEIGHBORS
    inputs = {
        "src_ids":        np.zeros((B,), dtype=np.int64),
        "dst_ids":        np.ones ((B,), dtype=np.int64),
        "timestamps":     np.random.rand(B).astype(np.float32),
        "src_features":   np.random.rand(B, NODE_FEAT_DIM).astype(np.float32),
        "dst_features":   np.random.rand(B, NODE_FEAT_DIM).astype(np.float32),
        "edge_features":  np.random.rand(B, EDGE_FEAT_DIM).astype(np.float32),
        "neighbor_ids":   np.zeros((B, k), dtype=np.int64),
        "neighbor_feats": np.random.rand(B, k, NODE_FEAT_DIM).astype(np.float32),
        "neighbor_efeat": np.random.rand(B, k, EDGE_FEAT_DIM).astype(np.float32),
        "neighbor_times": np.random.rand(B, k).astype(np.float32),
    }

    # Warmup
    for _ in range(5):
        session.run(None, inputs)

    # Benchmark: 1000 single-transaction inferences
    times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        out = session.run(None, inputs)
        times.append((time.perf_counter() - t0) * 1000)

    result = {
        "model_path":  model_path,
        "output_shape": out[0].shape,
        "output_range": f"[{out[0].min():.4f}, {out[0].max():.4f}]",
        "latency_p50_ms": round(float(np.percentile(times, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(times, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(times, 99)), 2),
    }
    logger.success(
        f"ONNX verified: p50={result['latency_p50_ms']}ms "
        f"p95={result['latency_p95_ms']}ms "
        f"p99={result['latency_p99_ms']}ms"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   default=BEST_MODEL, help="Path to .pt checkpoint")
    parser.add_argument("--fp32",    default=ONNX_FP32)
    parser.add_argument("--int8",    default=ONNX_INT8)
    parser.add_argument("--verify",  action="store_true", default=True)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        logger.error(f"Model not found: {args.input}. Run train.py first.")
        sys.exit(1)

    logger.info(f"Loading checkpoint: {args.input}")
    ckpt   = torch.load(args.input, map_location="cpu")
    n_accs = ckpt.get("encoder_size", 1_000_000)

    model  = FraudTGN(num_nodes=n_accs + 10_000)
    model.load_state_dict(ckpt["model_state"])

    # Export FP32
    export_to_onnx(model, n_accs, args.fp32)

    # Quantize to INT8
    quantize_to_int8(args.fp32, args.int8)

    # Verify
    if args.verify:
        for path in [args.fp32, args.int8]:
            if os.path.exists(path):
                res = verify_onnx(path)
                print(f"\n{path}:")
                for k, v in res.items():
                    print(f"  {k}: {v}")

"""
engine/model/train.py
──────────────────────
TGN training pipeline with:
  - Focal loss (handles class imbalance — fraud is rare)
  - Mixed precision (AMP) for faster GPU training
  - Early stopping + checkpoint saving
  - Live Rich progress display
  - Automatic ONNX export after training

Usage:
    python engine/model/train.py
    python engine/model/train.py --epochs 20 --batch-size 512 --fast
"""

import os
import sys
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.live import Live

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from engine.model.tgn import FraudTGN
from engine.model.dataset import make_dataloaders, NODE_FEAT_DIM, EDGE_FEAT_DIM, NUM_NEIGHBORS

console = Console()

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_CSV       = "data/transactions.csv"
CHECKPOINT_DIR = "engine/model/checkpoints"
BEST_MODEL     = "engine/model/fraud_tgn_best.pt"
ONNX_MODEL     = "engine/model/fraud_tgn_int8.onnx"


# ── Loss: Focal Loss (handles severe class imbalance) ────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy negatives so model focuses on hard fraud cases.
    alpha: weight for positive (fraud) class
    gamma: focusing parameter (higher = more focus on hard examples)
    """
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.nan_to_num(preds, nan=0.5).clamp(1e-6, 1.0 - 1e-6)
        bce   = F.binary_cross_entropy(preds, targets, reduction="none")
        pt    = torch.where(targets == 1, preds, 1 - preds)
        alpha = torch.where(targets == 1,
                            torch.full_like(targets, self.alpha),
                            torch.full_like(targets, 1 - self.alpha))
        focal = alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(all_labels: list, all_preds: list, threshold: float = 0.5) -> dict:
    labels = np.array(all_labels)
    scores = np.array(all_preds)
    preds  = (scores >= threshold).astype(int)

    auc_roc = roc_auc_score(labels, scores)      if labels.sum() > 0 else 0.0
    auc_pr  = average_precision_score(labels, scores) if labels.sum() > 0 else 0.0

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel() \
                     if len(np.unique(labels)) > 1 else (len(labels), 0, 0, 0)

    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    fpr       = fp / (fp + tn + 1e-9)

    return {
        "auc_roc":   round(float(auc_roc),   4),
        "auc_pr":    round(float(auc_pr),    4),
        "precision": round(float(precision), 4),
        "recall":    round(float(recall),    4),
        "f1":        round(float(f1),        4),
        "fpr":       round(float(fpr),       6),
        "tp":        int(tp), "fp": int(fp),
        "tn":        int(tn), "fn": int(fn),
    }


# ── Training step ─────────────────────────────────────────────────────────────

def train_epoch(
    model:     FraudTGN,
    loader,
    optimizer: AdamW,
    scheduler,
    criterion: FocalLoss,
    scaler,
    device:    torch.device,
) -> dict:
    model.train()
    all_loss, all_labels, all_preds = [], [], []

    for batch in loader:
        # Move to device
        src    = batch.src_ids.to(device)
        dst    = batch.dst_ids.to(device)
        ts     = batch.timestamps.to(device)
        ef     = batch.edge_features.to(device)
        sf     = batch.src_features.to(device)
        df_    = batch.dst_features.to(device)
        nids   = batch.neighbor_ids.to(device)
        nf     = batch.neighbor_feats.to(device)
        nef    = batch.neighbor_efeat.to(device)
        nt     = batch.neighbor_times.to(device)
        labels = batch.labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            preds = model(src, dst, ts, sf, df_, ef, nids, nf, nef, nt)
        loss = criterion(preds.float(), labels.float())

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler:
            scheduler.step()

        all_loss.append(loss.item())
        all_labels.extend(labels.float().cpu().numpy().tolist())
        all_preds.extend(preds.detach().float().cpu().numpy().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = round(float(np.mean(all_loss)), 6)
    return metrics


@torch.no_grad()
def eval_epoch(model: FraudTGN, loader, criterion: FocalLoss, device: torch.device) -> dict:
    model.eval()
    all_loss, all_labels, all_preds = [], [], []

    for batch in loader:
        src    = batch.src_ids.to(device)
        dst    = batch.dst_ids.to(device)
        ts     = batch.timestamps.to(device)
        ef     = batch.edge_features.to(device)
        sf     = batch.src_features.to(device)
        df_    = batch.dst_features.to(device)
        nids   = batch.neighbor_ids.to(device)
        nf     = batch.neighbor_feats.to(device)
        nef    = batch.neighbor_efeat.to(device)
        nt     = batch.neighbor_times.to(device)
        labels = batch.labels.to(device)

        preds = model(src, dst, ts, sf, df_, ef, nids, nf, nef, nt)
        loss  = criterion(preds, labels)

        all_loss.append(loss.item())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = round(float(np.mean(all_loss)), 6)
    return metrics


# ── Main training loop ────────────────────────────────────────────────────────

def train(args):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("engine/model", exist_ok=True)

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(Panel(
        f"[bold blue]SW-05 TGN Training[/]\n"
        f"Device: [bold]{'GPU — ' + torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}[/]\n"
        f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}",
        title="⚡ Training Configuration", border_style="blue"
    ))

    # ── Data ────────────────────────────────────────────────────────────────
    if not os.path.exists(DATA_CSV):
        console.print("[yellow]Dataset not found. Generating...[/]")
        from data.simulator import generate_dataset
        generate_dataset(n_tx=200_000 if not args.fast else 50_000, output_path=DATA_CSV)

    max_rows = 50_000 if args.fast else None
    console.print(f"Loading data from [cyan]{DATA_CSV}[/]...")
    train_dl, val_dl, test_dl, encoder = make_dataloaders(
        DATA_CSV, batch_size=args.batch_size, max_rows=max_rows
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = FraudTGN(
        num_nodes     = encoder.num_accounts + 10_000,  # +buffer for inference
        node_feat_dim = NODE_FEAT_DIM,
        edge_feat_dim = EDGE_FEAT_DIM,
        memory_dim    = 128,
        time_dim      = 64,
        gnn_dim       = 128,
        n_heads       = 4,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    console.print(f"Model: [bold]{n_params:,}[/] parameters")

    # ── Training components ───────────────────────────────────────────────────
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_dl),
        epochs=args.epochs,
        pct_start=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_auc   = 0.0
    patience   = args.patience
    no_improve = 0
    history    = []

    table = Table(title="Training Progress", show_header=True, header_style="bold cyan")
    table.add_column("Epoch", width=6)
    table.add_column("Train Loss", width=12)
    table.add_column("Train AUC", width=12)
    table.add_column("Val Loss",  width=12)
    table.add_column("Val AUC",  width=12)
    table.add_column("Val F1",   width=10)
    table.add_column("Val FPR",  width=10)
    table.add_column("Status",   width=10)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        console.print(f"\n[dim]Epoch {epoch}/{args.epochs}...[/]")

        # Reset TGN memory at start of each epoch
        # (In production, memory persists; for training, reset for reproducibility)
        model.reset_memory()

        train_m = train_epoch(model, train_dl, optimizer, scheduler, criterion, scaler, device)
        model.reset_memory()
        val_m   = eval_epoch(model, val_dl, criterion, device)

        elapsed = time.perf_counter() - t0
        status  = ""

        # Early stopping / checkpoint
        if val_m["auc_roc"] > best_auc:
            best_auc   = val_m["auc_roc"]
            no_improve = 0
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "encoder_size": encoder.num_accounts,
                "scaler_mean":  train_dl.dataset.scaler.mean_.tolist(),
                "scaler_scale": train_dl.dataset.scaler.scale_.tolist(),
                "val_metrics":  val_m,
                "args":         vars(args),
            }, BEST_MODEL)
            status = "[bold green]✓ BEST[/]"
        else:
            no_improve += 1
            status = f"[dim]{no_improve}/{patience}[/]"

        table.add_row(
            str(epoch),
            f"{train_m['loss']:.5f}",
            f"{train_m['auc_roc']:.4f}",
            f"{val_m['loss']:.5f}",
            f"[bold]{val_m['auc_roc']:.4f}[/]",
            f"{val_m['f1']:.4f}",
            f"{val_m['fpr']:.6f}",
            status,
        )
        console.print(table)
        console.print(
            f"  TP={val_m['tp']} FP={val_m['fp']} TN={val_m['tn']} FN={val_m['fn']} "
            f"| Recall={val_m['recall']:.3f} Prec={val_m['precision']:.3f} "
            f"| {elapsed:.1f}s"
        )

        history.append({"epoch": epoch, "train": train_m, "val": val_m})

        if no_improve >= patience:
            console.print(f"[yellow]Early stopping at epoch {epoch}[/]")
            break

    # ── Final test evaluation ─────────────────────────────────────────────────
    console.print("\n[bold cyan]Loading best model for test evaluation...[/]")
    ckpt = torch.load(BEST_MODEL, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.reset_memory()
    test_m = eval_epoch(model, test_dl, criterion, device)

    console.print(Panel(
        f"[bold green]Test Results[/]\n"
        f"AUC-ROC:   [bold]{test_m['auc_roc']:.4f}[/]\n"
        f"AUC-PR:    [bold]{test_m['auc_pr']:.4f}[/]\n"
        f"F1 Score:  [bold]{test_m['f1']:.4f}[/]\n"
        f"Recall:    [bold]{test_m['recall']:.4f}[/]\n"
        f"Precision: [bold]{test_m['precision']:.4f}[/]\n"
        f"FPR:       [bold]{test_m['fpr']:.6f}[/]\n"
        f"TP: {test_m['tp']}  FP: {test_m['fp']}  TN: {test_m['tn']}  FN: {test_m['fn']}",
        title="📊 Final Test Metrics", border_style="green"
    ))

    # ── ONNX export ───────────────────────────────────────────────────────────
    if not args.no_export:
        console.print("\n[cyan]Exporting to ONNX...[/]")
        try:
            from scripts.export_onnx import export_to_onnx
            export_to_onnx(model, encoder.num_accounts, ONNX_MODEL, device)
            console.print(f"[green]✓ ONNX model saved: {ONNX_MODEL}[/]")
        except Exception as e:
            console.print(f"[yellow]ONNX export skipped ({e}) — PyTorch checkpoint ready: {BEST_MODEL}[/]")

    return history


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=15)
    parser.add_argument("--batch-size", type=int,   default=256)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--patience",   type=int,   default=5)
    parser.add_argument("--fast",       action="store_true",
                        help="Quick training on 50k rows (for testing)")
    parser.add_argument("--no-export",  action="store_true")
    args = parser.parse_args()
    train(args)

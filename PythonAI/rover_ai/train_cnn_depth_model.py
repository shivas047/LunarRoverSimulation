"""
rover_ai/train_cnn_depth_model.py
=================================
CPU-friendly supervised training pipeline for `LunarDepthUNet` on the real
LuSNAR Moon_1 dataset (image0/color + image0/depth).

Key Design Guarantees:
  - Does NOT remove, overwrite, or modify `lusnar_calibrated_ridge_v1`
    (`models/lusnar_monocular_depth_v1.npz`).
  - Strict chronological train / validation / test split with 20-frame (~2.2 s)
    temporal guard gaps; hyperparameters and early stopping use ONLY validation.
  - Masked loss strictly excludes invalid/sky/65504 pixels (zero contribution).
  - Combines Masked Smooth L1 (metric MAE/RMSE) + Masked Log-L1 (AbsRel/delta)
    + Masked Log-Depth Gradient loss (sharp rock edges & terrain ridges).
  - AdamW optimizer, ReduceLROnPlateau LR scheduler, gradient clipping,
    mini-batch training, early stopping, checkpointing, and JSONL + PNG logging.

Usage:
    C:\\LunarData\\.venv\\Scripts\\python.exe C:\\LunarData\\rover_ai\\train_cnn_depth_model.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.cnn_depth_model import (
    CNN_BACKEND_NAME,
    DEFAULT_CNN_CHECKPOINT,
    LunarDepthUNet,
    count_parameters,
)
from rover_ai.features import DEFAULT_PROC_H, DEFAULT_PROC_W, MAX_DEPTH_M, MIN_DEPTH_M
from rover_ai.lusnar_depth_dataset import LuSNARDepthDataset, build_chronological_split

MODELS_DIR = lf.PROJECT_DIR / "models"
LOGS_DIR = lf.PROJECT_DIR / "logs"
RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"


def masked_depth_loss(
    pred_m: torch.Tensor,
    target_m: torch.Tensor,
    valid: torch.Tensor,
    rock: torch.Tensor | None = None,
    log_weight: float = 2.0,
    grad_weight: float = 0.5,
    rock_boost: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute strictly masked supervised depth regression loss.

    Invalid, sky, and 65504-sentinel pixels have valid == False and contribute
    exact zero to both forward loss and backward gradients.
    """
    mask = valid.to(dtype=pred_m.dtype)
    # Clamp target safely on valid pixels (masked out elsewhere)
    safe_target = torch.where(valid, target_m.clamp(min=MIN_DEPTH_M, max=MAX_DEPTH_M), pred_m.detach())

    if rock is not None and rock_boost > 1.0:
        px_w = mask * torch.where(rock, torch.full_like(mask, rock_boost), torch.ones_like(mask))
    else:
        px_w = mask
    denom = px_w.sum().clamp(min=1.0)

    # 1. Masked Smooth L1 loss in metres (optimizes MAE & RMSE smoothly)
    sl1_map = F.smooth_l1_loss(pred_m, safe_target, beta=0.5, reduction="none")
    loss_sl1 = (sl1_map * px_w).sum() / denom

    # 2. Masked L1 loss in log-depth space (optimizes AbsRel & delta < 1.25 uniformly across 1..60 m)
    log_pred = torch.log(pred_m.clamp(min=1e-3))
    log_tgt = torch.log(safe_target.clamp(min=1e-3))
    loss_log = (torch.abs(log_pred - log_tgt) * px_w).sum() / denom

    # 3. Masked spatial gradient loss in log-depth space (preserves crisp rock silhouettes & edges)
    dx_valid = valid[:, :, :, 1:] & valid[:, :, :, :-1]
    dy_valid = valid[:, :, 1:, :] & valid[:, :, :-1, :]
    dx_diff = torch.abs((log_pred[:, :, :, 1:] - log_pred[:, :, :, :-1]) - (log_tgt[:, :, :, 1:] - log_tgt[:, :, :, :-1]))
    dy_diff = torch.abs((log_pred[:, :, 1:, :] - log_pred[:, :, :-1, :]) - (log_tgt[:, :, 1:, :] - log_tgt[:, :, :-1, :]))
    loss_gx = (dx_diff * dx_valid.to(pred_m.dtype)).sum() / dx_valid.sum().clamp(min=1.0)
    loss_gy = (dy_diff * dy_valid.to(pred_m.dtype)).sum() / dy_valid.sum().clamp(min=1.0)
    loss_grad = loss_gx + loss_gy

    total = loss_sl1 + log_weight * loss_log + grad_weight * loss_grad
    parts = {
        "total": float(total.item()),
        "smooth_l1": float(loss_sl1.item()),
        "log_l1": float(loss_log.item()),
        "grad": float(loss_grad.item()),
    }
    return total, parts


@torch.inference_mode()
def evaluate_loader(model: LunarDepthUNet, loader: DataLoader) -> dict[str, float]:
    """Evaluate model on a validation/test DataLoader using strictly masked metric formulas."""
    model.eval()
    loss_sum = 0.0
    n_batches = 0

    abs_err_sum = 0.0
    sq_err_sum = 0.0
    rel_err_sum = 0.0
    d1_hits = 0
    d2_hits = 0
    px_total = 0

    for batch in loader:
        rgb = batch["rgb"]
        depth = batch["depth"]
        valid = batch["valid"]
        rock = batch["rock"]

        pred = model(rgb)
        loss, _ = masked_depth_loss(pred, depth, valid, rock=rock)
        loss_sum += float(loss.item())
        n_batches += 1

        p_v = pred[valid]
        g_v = depth[valid]
        if p_v.numel() == 0:
            continue
        diff = torch.abs(p_v - g_v)
        abs_err_sum += float(diff.sum().item())
        sq_err_sum += float(((p_v - g_v) ** 2).sum().item())
        rel_err_sum += float((diff / g_v.clamp(min=1e-3)).sum().item())
        ratio = torch.maximum(p_v / g_v.clamp(min=1e-3), g_v / p_v.clamp(min=1e-3))
        d1_hits += int((ratio < 1.25).sum().item())
        d2_hits += int((ratio < 1.25 ** 2).sum().item())
        px_total += int(p_v.numel())

    px_total = max(px_total, 1)
    return {
        "loss": round(loss_sum / max(n_batches, 1), 5),
        "mae_m": round(abs_err_sum / px_total, 4),
        "rmse_m": round(float(np.sqrt(sq_err_sum / px_total)), 4),
        "abs_rel": round(rel_err_sum / px_total, 4),
        "delta_1_25_pct": round(100.0 * d1_hits / px_total, 2),
        "delta_1_25_sq_pct": round(100.0 * d2_hits / px_total, 2),
        "valid_pixels": px_total,
    }


def save_training_curve_plot(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_mae = [h["val_mae_m"] for h in history]
    va_d1 = [h["val_delta_1_25_pct"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=130)
    axes[0].plot(epochs, tr_loss, label="Train Loss", color="#2563eb", lw=2)
    axes[0].plot(epochs, va_loss, label="Val Loss", color="#ea580c", lw=2)
    axes[0].set_title("Masked Depth Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, va_mae, label="Val MAE (m)", color="#059669", lw=2)
    axes[1].axhline(1.945, ls="--", color="#6b7280", label="Historical Ridge MAE (~1.95 m)")
    axes[1].set_title("Validation Metric MAE (m)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (m)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, va_d1, label="Val d < 1.25 (%)", color="#7c3aed", lw=2)
    axes[2].axhline(86.99, ls="--", color="#6b7280", label="Historical Ridge d<1.25 (87.0%)")
    axes[2].set_title("Validation Accuracy (d < 1.25)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Percent (%)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def train_cnn(
    epochs: int = 45,
    batch_size: int = 16,
    base_channels: int = 16,
    img_size: int = DEFAULT_PROC_W,
    lr: float = 2.5e-3,
    weight_decay: float = 1.5e-4,
    patience: int = 10,
    train_stride: int = 2,
    val_stride: int = 2,
    test_stride: int = 2,
    num_threads: int = 6,
    seed: int = 42,
    checkpoint_path: Path = DEFAULT_CNN_CHECKPOINT,
) -> dict:
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if num_threads > 0:
        torch.set_num_threads(min(num_threads, os.cpu_count() or 4))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    split = build_chronological_split(
        dataset_dir=lf.DATASET_DIR,
        train_stride=train_stride,
        val_stride=val_stride,
        test_stride=test_stride,
    )
    print(
        f"Chronological LuSNAR Split (total={split.total_matched}, guard_gap={split.guard_gap_frames}):\n"
        f"  Train: {len(split.train_stems)} frames (idx {split.train_index_range})\n"
        f"  Val  : {len(split.val_stems)} frames (idx {split.val_index_range})\n"
        f"  Test : {len(split.test_stems)} frames (idx {split.test_index_range}) [HELD OUT - NOT USED IN TRAINING]"
    )

    t_load = time.perf_counter()
    cache_dir = lf.PROJECT_DIR / "Processing" / "cache"
    train_ds = LuSNARDepthDataset(
        split.train_stems,
        width=img_size,
        height=img_size,
        augment=True,
        seed=seed,
        cache_path=cache_dir / f"lusnar_train_{img_size}_s{train_stride}.npz",
    )
    val_ds = LuSNARDepthDataset(
        split.val_stems,
        width=img_size,
        height=img_size,
        rgb_mean=train_ds.rgb_mean,
        rgb_std=train_ds.rgb_std,
        augment=False,
        seed=seed + 1,
        cache_path=cache_dir / f"lusnar_val_{img_size}_s{val_stride}.npz",
    )
    print(
        f"Loaded & cached train/val tensors in {time.perf_counter() - t_load:.2f}s | "
        f"RGB mean={[round(v, 4) for v in train_ds.rgb_mean]}, std={[round(v, 4) for v in train_ds.rgb_std]}"
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    model = LunarDepthUNet(
        base_channels=base_channels,
        min_depth_m=MIN_DEPTH_M,
        max_depth_m=MAX_DEPTH_M,
        dropout=0.06,
        use_coord_conv=True,
    )
    p_info = count_parameters(model)
    print(
        f"Initialized {CNN_BACKEND_NAME} (LunarDepthUNet, width={base_channels}, res={img_size}x{img_size}, "
        f"params={p_info['total']:,}, threads={torch.get_num_threads()})"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )

    log_jsonl = LOGS_DIR / "cnn_depth_training_log.jsonl"
    if log_jsonl.exists():
        log_jsonl.unlink()

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: dict = {}
    epochs_without_improve = 0

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_sl1_sum = 0.0
        tr_log_sum = 0.0
        tr_grad_sum = 0.0
        n_steps = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch["rgb"])
            loss, parts = masked_depth_loss(
                pred, batch["depth"], batch["valid"], rock=batch["rock"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss_sum += parts["total"]
            tr_sl1_sum += parts["smooth_l1"]
            tr_log_sum += parts["log_l1"]
            tr_grad_sum += parts["grad"]
            n_steps += 1

        val_m = evaluate_loader(model, val_loader)
        scheduler.step(val_m["loss"])
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.perf_counter() - t_ep

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "epoch_sec": round(ep_sec, 2),
            "train_loss": round(tr_loss_sum / max(n_steps, 1), 5),
            "train_smooth_l1": round(tr_sl1_sum / max(n_steps, 1), 5),
            "train_log_l1": round(tr_log_sum / max(n_steps, 1), 5),
            "train_grad": round(tr_grad_sum / max(n_steps, 1), 5),
            "val_loss": val_m["loss"],
            "val_mae_m": val_m["mae_m"],
            "val_rmse_m": val_m["rmse_m"],
            "val_abs_rel": val_m["abs_rel"],
            "val_delta_1_25_pct": val_m["delta_1_25_pct"],
            "val_delta_1_25_sq_pct": val_m["delta_1_25_sq_pct"],
        }
        history.append(row)
        with open(log_jsonl, "a", encoding="utf-8") as lf_out:
            lf_out.write(json.dumps(row) + "\n")

        improved = val_m["loss"] < best_val_loss - 1e-4
        if improved:
            best_val_loss = val_m["loss"]
            best_epoch = epoch
            best_val_metrics = dict(val_m)
            epochs_without_improve = 0
            ckpt_payload = {
                "model_name": CNN_BACKEND_NAME,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "arch": {
                    "class_name": "LunarDepthUNet",
                    "base_channels": base_channels,
                    "input_width": img_size,
                    "input_height": img_size,
                    "min_depth_m": MIN_DEPTH_M,
                    "max_depth_m": MAX_DEPTH_M,
                    "dropout": 0.06,
                    "use_coord_conv": True,
                    "param_count": p_info["total"],
                },
                "normalization": {
                    "rgb_mean": list(train_ds.rgb_mean),
                    "rgb_std": list(train_ds.rgb_std),
                },
                "split_info": {
                    "dataset": "LuSNAR Moon_1 image0",
                    "total_matched": split.total_matched,
                    "train_frames": len(split.train_stems),
                    "val_frames": len(split.val_stems),
                    "test_frames_held_out": len(split.test_stems),
                    "train_index_range": list(split.train_index_range),
                    "val_index_range": list(split.val_index_range),
                    "test_index_range": list(split.test_index_range),
                    "guard_gap_frames": split.guard_gap_frames,
                },
                "val_metrics": best_val_metrics,
                "train_loss_at_best": row["train_loss"],
            }
            torch.save(ckpt_payload, checkpoint_path)
            mark = " *BEST*"
        else:
            epochs_without_improve += 1
            mark = ""

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:4.1f}s, lr={cur_lr:.5f}) | "
            f"tr_loss={row['train_loss']:.4f} | val_loss={val_m['loss']:.4f} | "
            f"val_MAE={val_m['mae_m']:.3f}m RMSE={val_m['rmse_m']:.3f}m "
            f"AbsRel={val_m['abs_rel']:.4f} d<1.25={val_m['delta_1_25_pct']:.2f}%{mark}",
            flush=True,
        )

        if epochs_without_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no val improvement for {patience} epochs).")
            break

    total_sec = time.perf_counter() - t_start
    curve_png = RESULTS_DIR / "cnn_depth_training_curves.png"
    save_training_curve_plot(history, curve_png)

    summary = {
        "model_name": CNN_BACKEND_NAME,
        "checkpoint_path": str(checkpoint_path),
        "training_log_jsonl": str(log_jsonl),
        "training_curve_png": str(curve_png),
        "param_count": p_info["total"],
        "base_channels": base_channels,
        "input_resolution": [img_size, img_size],
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_train_loss": history[best_epoch - 1]["train_loss"] if best_epoch > 0 else None,
        "best_val_metrics": best_val_metrics,
        "total_training_time_s": round(total_sec, 2),
        "split_info": {
            "total_matched": split.total_matched,
            "train_frames": len(split.train_stems),
            "val_frames": len(split.val_stems),
            "test_frames_held_out": len(split.test_stems),
            "train_index_range": list(split.train_index_range),
            "val_index_range": list(split.val_index_range),
            "test_index_range": list(split.test_index_range),
            "guard_gap_frames": split.guard_gap_frames,
        },
        "history": history,
    }
    hist_json = MODELS_DIR / "cnn_training_history.json"
    hist_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining complete in {total_sec:.1f}s. Best checkpoint (epoch {best_epoch}): {checkpoint_path}")
    print(f"Saved training history: {hist_json}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LunarDepthUNet CNN monocular depth model on LuSNAR")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--width", type=int, default=16, help="Base channel width of LunarDepthUNet")
    ap.add_argument("--img-size", type=int, default=DEFAULT_PROC_W)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1.5e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--train-stride", type=int, default=2)
    ap.add_argument("--val-stride", type=int, default=2)
    ap.add_argument("--test-stride", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint", type=str, default=str(DEFAULT_CNN_CHECKPOINT))
    args = ap.parse_args()

    train_cnn(
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_channels=args.width,
        img_size=args.img_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        train_stride=args.train_stride,
        val_stride=args.val_stride,
        test_stride=args.test_stride,
        num_threads=args.threads,
        seed=args.seed,
        checkpoint_path=Path(args.checkpoint),
    )


if __name__ == "__main__":
    main()

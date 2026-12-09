"""
rover_ai/evaluate_depth_models.py
=================================
Strict apples-to-apples evaluation & visual comparison between:
  1. Existing Calibrated Ridge Regression (`lusnar_calibrated_ridge_v1`)
  2. New Lightweight CNN Encoder-Decoder (`lusnar_depth_cnn_v1`)

Both models are evaluated on the EXACT SAME chronological held-out future test
partition ([840 .. 1093], unseen by both Ridge [0..819] and CNN [0..679/700..819])
using the EXACT SAME valid-pixel mask (excluding 65504 sentinels, sky, non-finite,
< 1.0 m, and >= 60.0 m pixels).

Reports:
  - MAE (m), RMSE (m), AbsRel, delta < 1.25 (%), delta < 1.25^2 (%), delta < 1.25^3 (%)
  - Rock-pixel MAE (m) and AbsRel
  - CPU inference latency (mean & p95 ms/frame)
  - Peak RSS memory (MB)
  - Saves:
      * C:\\LunarData\\Processing\\test_results\\neural_network_evaluation.json
      * C:\\LunarData\\Processing\\test_results\\neural_network_evaluation.csv
      * C:\\LunarData\\Processing\\test_results\\neural_network_comparison.png (12 diverse held-out frames)
      * C:\\LunarData\\models\\cnn_vs_ridge_evaluation.json
      * C:\\LunarData\\Processing\\test_results\\cnn_vs_ridge_comparison_grid.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.cnn_depth_model import (
    CNN_BACKEND_NAME,
    DEFAULT_CNN_CHECKPOINT,
    CNNDepthInferenceEngine,
)
from rover_ai.depth_model import MonocularDepthEstimator, colorize_depth_map
from rover_ai.features import DEFAULT_PROC_H, DEFAULT_PROC_W
from rover_ai.lusnar_depth_dataset import (
    build_chronological_split,
    load_lusnar_rgb_depth_pair,
)

MODELS_DIR = lf.PROJECT_DIR / "models"
RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"


HISTORICAL_RIDGE_BASELINE = {
    "source": "models/model_config.json (40 sampled frames over [820..1093])",
    "mae_m": 1.945,
    "rmse_m": 5.618,
    "abs_rel": 0.1596,
    "delta_1_25_pct": 86.99,
}


def _compute_metrics_from_accum(acc: dict) -> dict[str, float]:
    n = max(acc["px"], 1)
    rn = max(acc["rock_px"], 1)
    return {
        "mae_m": round(acc["abs_sum"] / n, 4),
        "rmse_m": round(float(np.sqrt(acc["sq_sum"] / n)), 4),
        "abs_rel": round(acc["rel_sum"] / n, 4),
        "delta_1_25_pct": round(100.0 * acc["d1"] / n, 2),
        "delta_1_25_sq_pct": round(100.0 * acc["d2"] / n, 2),
        "delta_1_25_cu_pct": round(100.0 * acc["d3"] / n, 2),
        "rock_mae_m": round(acc["rock_abs_sum"] / rn, 4),
        "rock_abs_rel": round(acc["rock_rel_sum"] / rn, 4),
        "valid_pixels_total": int(acc["px"]),
        "excluded_pixels_total": int(acc["excluded_px"]),
        "invalid_pred_pixels_total": int(acc["invalid_pred_px"]),
        "rock_pixels_total": int(acc["rock_px"]),
        "mean_cpu_latency_ms": round(float(np.mean(acc["lat_ms"])), 2),
        "p95_cpu_latency_ms": round(float(np.percentile(acc["lat_ms"], 95)), 2),
    }


def _colorize_abs_error(err_m: np.ndarray, valid: np.ndarray, vmax: float = 6.0) -> np.ndarray:
    norm = np.clip(err_m / max(vmax, 1e-3), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = [10, 12, 18]
    return rgb


def _select_diverse_frames(frame_records: list[dict], count: int = 12) -> list[tuple[str, str]]:
    """Select >= 10 temporally separated, terrain-diverse held-out frames without cherry-picking accuracy."""
    chosen: list[tuple[str, str]] = []
    used: set[str] = set()
    used_indices: list[int] = []

    def pick_best(label: str, key_fn, min_gap: int = 8) -> None:
        ranked = sorted(frame_records, key=key_fn, reverse=True)
        for rec in ranked:
            st = rec["stem"]
            idx = int(rec["idx"])
            if st in used:
                continue
            if any(abs(idx - u) < min_gap for u in used_indices):
                continue
            used.add(st)
            used_indices.append(idx)
            chosen.append((label, st))
            return

    pick_best("Rocks (Dense)", lambda r: r["rock_px"], min_gap=0)
    pick_best("Rocks (Mid-Field)", lambda r: r["rock_px"], min_gap=15)
    pick_best("Uneven / Sloped", lambda r: r["depth_std_m"], min_gap=12)
    pick_best("Distant Horizon", lambda r: r["far_ratio"], min_gap=12)

    # Fill remaining slots uniformly across the held-out chronological sequence
    if len(chosen) < count and frame_records:
        step = max(len(frame_records) // max(count - len(chosen) + 1, 1), 1)
        for pos in range(step // 2, len(frame_records), step):
            if len(chosen) >= count:
                break
            rec = frame_records[pos]
            if rec["stem"] in used or any(abs(int(rec["idx"]) - u) < 6 for u in used_indices):
                continue
            used.add(rec["stem"])
            used_indices.append(int(rec["idx"]))
            chosen.append((f"Held-Out #{rec['idx']}", rec["stem"]))

    for rec in frame_records:
        if len(chosen) >= count:
            break
        if rec["stem"] not in used:
            used.add(rec["stem"])
            chosen.append((f"Held-Out #{rec['idx']}", rec["stem"]))

    return chosen


def evaluate_and_compare(
    checkpoint_path: Path = DEFAULT_CNN_CHECKPOINT,
    test_stride: int = 1,
    num_threads: int = 2,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames_out_dir = RESULTS_DIR / "cnn_vs_ridge_frames"
    frames_out_dir.mkdir(parents=True, exist_ok=True)

    split = build_chronological_split(dataset_dir=lf.DATASET_DIR, test_stride=test_stride)
    test_stems = split.test_stems
    W, H = DEFAULT_PROC_W, DEFAULT_PROC_H

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    # Load Ridge explicitly so backend="auto" never silently substitutes CNN
    ridge_est = MonocularDepthEstimator(prefer_onnx=False, backend="ridge")
    if ridge_est.backend != "lusnar_calibrated_ridge_v1":
        raise RuntimeError(f"Expected preserved Ridge backend, got '{ridge_est.backend}'")
    rss_after_ridge_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    # Load CNN inference module once
    tracemalloc.start()
    cnn_engine = CNNDepthInferenceEngine(checkpoint_path=checkpoint_path, num_threads=num_threads)
    _, cnn_peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_cnn_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    # Warmup both models so cold-start JIT/allocator costs do not skew steady-state CPU latency
    warm_rgb, _, _, _, _ = load_lusnar_rgb_depth_pair(test_stems[0], W, H)
    for _ in range(3):
        ridge_est.estimate(warm_rgb, source_domain="lusnar")
        cnn_engine.predict(warm_rgb, output_size=(W, H))

    def new_acc() -> dict:
        return {
            "abs_sum": 0.0, "sq_sum": 0.0, "rel_sum": 0.0,
            "d1": 0, "d2": 0, "d3": 0, "px": 0,
            "excluded_px": 0, "invalid_pred_px": 0,
            "rock_abs_sum": 0.0, "rock_rel_sum": 0.0, "rock_px": 0,
            "lat_ms": [],
        }

    ridge_acc = new_acc()
    cnn_acc = new_acc()
    frame_records: list[dict] = []

    print(f"Evaluating Ridge vs CNN on {len(test_stems)} held-out future LuSNAR frames (idx {split.test_index_range})...")
    for pos_idx, stem in enumerate(test_stems):
        rgb_s, gt_d, valid, rock_s, sky_s = load_lusnar_rgb_depth_pair(stem, W, H)
        frame_idx = split.test_index_range[0] + pos_idx * test_stride

        # Ridge prediction
        t0 = time.perf_counter()
        r_est = ridge_est.estimate(rgb_s, source_domain="lusnar")
        r_ms = (time.perf_counter() - t0) * 1000.0
        r_pred = r_est.depth_m

        # CNN prediction
        c_pred, _, c_ms = cnn_engine.predict(rgb_s, output_size=(W, H))

        per_model_frame: dict[str, dict[str, float | int]] = {}
        for name, pred, acc, ms in [
            ("ridge", r_pred, ridge_acc, r_ms),
            ("cnn", c_pred, cnn_acc, c_ms),
        ]:
            acc["lat_ms"].append(ms)
            pred_valid = np.isfinite(pred) & (pred > 0.0)
            invalid_pred_cnt = int(np.count_nonzero(valid & (~pred_valid)))
            eval_mask = valid & pred_valid
            excluded_cnt = int(eval_mask.size - np.count_nonzero(eval_mask))

            acc["invalid_pred_px"] += invalid_pred_cnt
            acc["excluded_px"] += excluded_cnt

            g = gt_d[eval_mask]
            p = pred[eval_mask]
            diff = np.abs(p - g)
            sq = (p - g) ** 2
            rel = diff / np.maximum(g, 1e-3)
            ratio = np.maximum(p / np.maximum(g, 1e-3), g / np.maximum(p, 1e-3))

            d1_cnt = int(np.count_nonzero(ratio < 1.25))
            d2_cnt = int(np.count_nonzero(ratio < 1.25 ** 2))
            d3_cnt = int(np.count_nonzero(ratio < 1.25 ** 3))
            px_cnt = int(g.size)

            acc["abs_sum"] += float(diff.sum())
            acc["sq_sum"] += float(sq.sum())
            acc["rel_sum"] += float(rel.sum())
            acc["d1"] += d1_cnt
            acc["d2"] += d2_cnt
            acc["d3"] += d3_cnt
            acc["px"] += px_cnt

            rm = eval_mask & rock_s
            if np.any(rm):
                rg = gt_d[rm]
                rp = pred[rm]
                rdiff = np.abs(rp - rg)
                acc["rock_abs_sum"] += float(rdiff.sum())
                acc["rock_rel_sum"] += float((rdiff / np.maximum(rg, 1e-3)).sum())
                acc["rock_px"] += int(rg.size)

            per_model_frame[name] = {
                "mae_m": round(float(diff.mean()), 4) if px_cnt else 0.0,
                "rmse_m": round(float(np.sqrt(sq.mean())), 4) if px_cnt else 0.0,
                "abs_rel": round(float(rel.mean()), 4) if px_cnt else 0.0,
                "d1_pct": round(100.0 * d1_cnt / max(px_cnt, 1), 2),
                "d2_pct": round(100.0 * d2_cnt / max(px_cnt, 1), 2),
                "d3_pct": round(100.0 * d3_cnt / max(px_cnt, 1), 2),
                "cpu_ms": round(float(ms), 2),
                "invalid_pred_px": invalid_pred_cnt,
            }

        g_v = gt_d[valid]
        depth_std = float(np.std(g_v))
        far_ratio = float(np.mean(g_v > 12.0))
        rock_px_f = int(np.count_nonzero(valid & rock_s))

        frame_records.append({
            "idx": frame_idx,
            "stem": stem,
            "valid_px": int(g_v.size),
            "excluded_px": int(valid.size - g_v.size),
            "rock_px": rock_px_f,
            "gt_mean_m": round(float(g_v.mean()), 3),
            "gt_max_m": round(float(g_v.max()), 3),
            "depth_std_m": round(depth_std, 2),
            "far_ratio": round(far_ratio, 3),
            "cnn_mae_m": per_model_frame["cnn"]["mae_m"],
            "cnn_rmse_m": per_model_frame["cnn"]["rmse_m"],
            "cnn_abs_rel": per_model_frame["cnn"]["abs_rel"],
            "cnn_d1_25_pct": per_model_frame["cnn"]["d1_pct"],
            "cnn_d1_25_sq_pct": per_model_frame["cnn"]["d2_pct"],
            "cnn_d1_25_cu_pct": per_model_frame["cnn"]["d3_pct"],
            "cnn_cpu_ms": per_model_frame["cnn"]["cpu_ms"],
            "cnn_invalid_px": per_model_frame["cnn"]["invalid_pred_px"],
            "ridge_mae_m": per_model_frame["ridge"]["mae_m"],
            "ridge_rmse_m": per_model_frame["ridge"]["rmse_m"],
            "ridge_abs_rel": per_model_frame["ridge"]["abs_rel"],
            "ridge_d1_25_pct": per_model_frame["ridge"]["d1_pct"],
            "ridge_d1_25_sq_pct": per_model_frame["ridge"]["d2_pct"],
            "ridge_d1_25_cu_pct": per_model_frame["ridge"]["d3_pct"],
            "ridge_cpu_ms": per_model_frame["ridge"]["cpu_ms"],
            "cnn_minus_ridge_mae_m": round(
                float(per_model_frame["cnn"]["mae_m"]) - float(per_model_frame["ridge"]["mae_m"]), 4
            ),
        })

    peak_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    ridge_metrics = _compute_metrics_from_accum(ridge_acc)
    cnn_metrics = _compute_metrics_from_accum(cnn_acc)

    # 1) Save 12-image CNN vs GT comparison panel (neural_network_comparison.png)
    chosen_12 = _select_diverse_frames(frame_records, count=12)
    nn_rows = 6
    nn_cols = 8  # Two 4-column blocks side by side: [RGB | GT | CNN | |Err|]
    fig_nn, axes_nn = plt.subplots(nn_rows, nn_cols, figsize=(24, 18.5), dpi=130)
    block_titles = [
        "Original RGB",
        "Ground Truth (m)",
        "CNN Prediction (m)",
        "CNN |Error| (0-6 m)",
    ]
    for i, (tag, stem) in enumerate(chosen_12):
        r_idx = i % nn_rows
        c_off = (i // nn_rows) * 4
        rgb_s, gt_d, valid, _, sky_s = load_lusnar_rgb_depth_pair(stem, W, H)
        c_pred, _, _ = cnn_engine.predict(rgb_s, output_size=(W, H))
        c_err = np.where(valid, np.abs(c_pred - gt_d), 0.0)
        c_mae = float(c_err[valid].mean())
        c_rmse = float(np.sqrt(np.mean((c_pred[valid] - gt_d[valid]) ** 2)))
        c_max = float(c_err[valid].max())

        gt_vis = colorize_depth_map(np.where(valid, gt_d, 60.0), ~valid)
        c_vis = colorize_depth_map(c_pred, sky_s)
        c_err_vis = _colorize_abs_error(c_err, valid, vmax=6.0)

        panel_imgs = [rgb_s, gt_vis, c_vis, c_err_vis]
        panel_subs = [
            f"{tag} ({stem[-9:]})",
            f"Valid {valid.mean()*100:.1f}% | Mean {gt_d[valid].mean():.1f}m",
            f"MAE {c_mae:.2f}m | RMSE {c_rmse:.2f}m",
            f"MaxErr {c_max:.1f}m",
        ]
        for k, (im, sub) in enumerate(zip(panel_imgs, panel_subs)):
            ax = axes_nn[r_idx, c_off + k]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(block_titles[k], fontsize=10, fontweight="bold", pad=6)
            ax.set_xlabel(sub, fontsize=8)

    fig_nn.suptitle(
        f"LunarDepthUNet Held-Out Evaluation ({len(chosen_12)} Examples from {len(test_stems)} Test Frames, "
        f"idx {split.test_index_range[0]}..{split.test_index_range[1]}): "
        f"CNN MAE={cnn_metrics['mae_m']:.3f}m, RMSE={cnn_metrics['rmse_m']:.3f}m, "
        f"d<1.25={cnn_metrics['delta_1_25_pct']:.2f}% | "
        f"Ridge MAE={ridge_metrics['mae_m']:.3f}m, d<1.25={ridge_metrics['delta_1_25_pct']:.2f}%",
        fontsize=12.5,
        fontweight="bold",
    )
    fig_nn.subplots_adjust(left=0.015, right=0.985, top=0.93, bottom=0.04, wspace=0.08, hspace=0.32)
    nn_comp_png = RESULTS_DIR / "neural_network_comparison.png"
    fig_nn.savefig(nn_comp_png)
    plt.close(fig_nn)

    # 2) Also save 4-frame 6-column Ridge vs CNN grid + strips for backward compatibility
    chosen_4 = chosen_12[:4]
    fig, axes = plt.subplots(len(chosen_4), 6, figsize=(19, 3.3 * len(chosen_4)), dpi=140)
    if len(chosen_4) == 1:
        axes = axes[None, :]
    col_titles = [
        "RGB Input",
        "Ground Truth Depth",
        "Ridge Regression",
        "CNN (LunarDepthUNet)",
        "Ridge |Error| (0-6m)",
        "CNN |Error| (0-6m)",
    ]
    visual_files: list[str] = []

    for row_idx, (tag, stem) in enumerate(chosen_4):
        rgb_s, gt_d, valid, _, sky_s = load_lusnar_rgb_depth_pair(stem, W, H)
        r_pred = ridge_est.estimate(rgb_s, source_domain="lusnar").depth_m
        c_pred, _, _ = cnn_engine.predict(rgb_s, output_size=(W, H))

        r_err = np.where(valid, np.abs(r_pred - gt_d), 0.0)
        c_err = np.where(valid, np.abs(c_pred - gt_d), 0.0)
        r_mae = float(r_err[valid].mean())
        c_mae = float(c_err[valid].mean())

        gt_vis = colorize_depth_map(np.where(valid, gt_d, 60.0), ~valid)
        r_vis = colorize_depth_map(r_pred, sky_s)
        c_vis = colorize_depth_map(c_pred, sky_s)
        r_err_vis = _colorize_abs_error(r_err, valid, vmax=6.0)
        c_err_vis = _colorize_abs_error(c_err, valid, vmax=6.0)

        imgs = [rgb_s, gt_vis, r_vis, c_vis, r_err_vis, c_err_vis]
        sub_labels = [
            f"{tag}\n{stem[-9:]}",
            f"Valid: {valid.mean()*100:.1f}%",
            f"MAE: {r_mae:.2f} m",
            f"MAE: {c_mae:.2f} m",
            f"Max: {r_err[valid].max():.1f} m",
            f"Max: {c_err[valid].max():.1f} m",
        ]
        for col_idx, (im, sub) in enumerate(zip(imgs, sub_labels)):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            ax.set_xlabel(sub, fontsize=8.5)

        strip = np.concatenate(imgs, axis=1)
        out_f = frames_out_dir / f"compare_{row_idx + 1:02d}_{stem}.png"
        cv2.imwrite(str(out_f), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        visual_files.append(str(out_f))

    fig.suptitle(
        f"Held-Out LuSNAR Comparison ({len(test_stems)} Future Frames): "
        f"Ridge MAE={ridge_metrics['mae_m']:.3f}m (d<1.25={ridge_metrics['delta_1_25_pct']:.1f}%) vs "
        f"CNN MAE={cnn_metrics['mae_m']:.3f}m (d<1.25={cnn_metrics['delta_1_25_pct']:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    grid_png = RESULTS_DIR / "cnn_vs_ridge_comparison_grid.png"
    fig.savefig(grid_png)
    plt.close(fig)

    cnn_beats_ridge_mae = cnn_metrics["mae_m"] < ridge_metrics["mae_m"]
    cnn_beats_ridge_rmse = cnn_metrics["rmse_m"] < ridge_metrics["rmse_m"]
    cnn_beats_ridge_absrel = cnn_metrics["abs_rel"] < ridge_metrics["abs_rel"]
    cnn_beats_ridge_d1 = cnn_metrics["delta_1_25_pct"] > ridge_metrics["delta_1_25_pct"]
    cnn_beats_ridge_d2 = cnn_metrics["delta_1_25_sq_pct"] > ridge_metrics["delta_1_25_sq_pct"]
    cnn_beats_ridge_d3 = cnn_metrics["delta_1_25_cu_pct"] > ridge_metrics["delta_1_25_cu_pct"]
    cnn_beats_hist = (
        cnn_metrics["mae_m"] < HISTORICAL_RIDGE_BASELINE["mae_m"]
        and cnn_metrics["rmse_m"] < HISTORICAL_RIDGE_BASELINE["rmse_m"]
        and cnn_metrics["abs_rel"] < HISTORICAL_RIDGE_BASELINE["abs_rel"]
        and cnn_metrics["delta_1_25_pct"] > HISTORICAL_RIDGE_BASELINE["delta_1_25_pct"]
    )
    cnn_wins_frame_pct = round(
        100.0 * sum(1 for r in frame_records if r["cnn_mae_m"] < r["ridge_mae_m"]) / max(len(frame_records), 1),
        2,
    )

    nn_json = RESULTS_DIR / "neural_network_evaluation.json"
    nn_csv = RESULTS_DIR / "neural_network_evaluation.csv"

    # Write per-frame CSV
    if frame_records:
        fieldnames = list(frame_records[0].keys())
        with nn_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(frame_records)

    report = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "dataset": "LuSNAR Moon_1 image0",
            "resolution": [W, H],
            "train_frames": len(split.train_stems),
            "train_index_range": list(split.train_index_range),
            "val_frames": len(split.val_stems),
            "val_index_range": list(split.val_index_range),
            "held_out_test_frames": len(test_stems),
            "test_stride": test_stride,
            "test_index_range": list(split.test_index_range),
            "guard_gap_frames": split.guard_gap_frames,
            "valid_mask_rules": "finite & ~sky & depth != 65504 & 1.0 <= depth < 60.0 & finite_positive_pred",
            "cpu_threads": num_threads,
        },
        "historical_ridge_baseline": HISTORICAL_RIDGE_BASELINE,
        "ridge_baseline": {
            "model_name": ridge_est.backend,
            "metrics": ridge_metrics,
        },
        "cnn_model": {
            "model_name": cnn_engine.metadata.model_name,
            "checkpoint_path": str(checkpoint_path),
            "param_count": cnn_engine.metadata.param_count,
            "base_channels": cnn_engine.metadata.base_channels,
            "trained_epochs": cnn_engine.metadata.trained_epochs,
            "metrics": cnn_metrics,
        },
        "comparison": {
            "mae_delta_m": round(cnn_metrics["mae_m"] - ridge_metrics["mae_m"], 4),
            "rmse_delta_m": round(cnn_metrics["rmse_m"] - ridge_metrics["rmse_m"], 4),
            "abs_rel_delta": round(cnn_metrics["abs_rel"] - ridge_metrics["abs_rel"], 4),
            "delta_1_25_diff_pct": round(cnn_metrics["delta_1_25_pct"] - ridge_metrics["delta_1_25_pct"], 2),
            "delta_1_25_sq_diff_pct": round(cnn_metrics["delta_1_25_sq_pct"] - ridge_metrics["delta_1_25_sq_pct"], 2),
            "delta_1_25_cu_diff_pct": round(cnn_metrics["delta_1_25_cu_pct"] - ridge_metrics["delta_1_25_cu_pct"], 2),
            "rock_mae_delta_m": round(cnn_metrics["rock_mae_m"] - ridge_metrics["rock_mae_m"], 4),
            "cnn_wins_frame_pct": cnn_wins_frame_pct,
            "cnn_beats_ridge_mae": cnn_beats_ridge_mae,
            "cnn_beats_ridge_rmse": cnn_beats_ridge_rmse,
            "cnn_beats_ridge_absrel": cnn_beats_ridge_absrel,
            "cnn_beats_ridge_delta_1_25": cnn_beats_ridge_d1,
            "cnn_beats_ridge_delta_1_25_sq": cnn_beats_ridge_d2,
            "cnn_beats_ridge_delta_1_25_cu": cnn_beats_ridge_d3,
            "outperforms_same_frame_ridge": (
                cnn_beats_ridge_mae and cnn_beats_ridge_rmse and cnn_beats_ridge_absrel and cnn_beats_ridge_d1
            ),
            "outperforms_historical_ridge": cnn_beats_hist,
        },
        "memory_mb": {
            "rss_before_mb": round(rss_before_mb, 1),
            "rss_after_ridge_mb": round(rss_after_ridge_mb, 1),
            "rss_after_cnn_mb": round(rss_after_cnn_mb, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "cnn_load_traced_peak_mb": round(cnn_peak_py_bytes / (1024.0 * 1024.0), 2),
        },
        "outputs": {
            "neural_network_evaluation_json": str(nn_json),
            "neural_network_evaluation_csv": str(nn_csv),
            "neural_network_comparison_png": str(nn_comp_png),
        },
        "visualizations": {
            "neural_network_comparison_png": str(nn_comp_png),
            "comparison_grid_png": str(grid_png),
            "frame_strips": visual_files,
            "selected_12_examples": [{"category": tag, "stem": st} for tag, st in chosen_12],
        },
    }

    nn_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (MODELS_DIR / "cnn_vs_ridge_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS_DIR / "cnn_vs_ridge_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Head-to-Head Held-Out Test Evaluation (Same Frames & Valid Mask) ===")
    print(
        f"  Ridge ({ridge_metrics['valid_pixels_total']:,} px): "
        f"MAE={ridge_metrics['mae_m']:.4f} m | RMSE={ridge_metrics['rmse_m']:.4f} m | "
        f"AbsRel={ridge_metrics['abs_rel']:.4f} | d<1.25={ridge_metrics['delta_1_25_pct']:.2f}% | "
        f"d<1.25^2={ridge_metrics['delta_1_25_sq_pct']:.2f}% | d<1.25^3={ridge_metrics['delta_1_25_cu_pct']:.2f}% | "
        f"RockMAE={ridge_metrics['rock_mae_m']:.3f} m | CPU={ridge_metrics['mean_cpu_latency_ms']:.2f} ms"
    )
    print(
        f"  CNN   ({cnn_metrics['valid_pixels_total']:,} px): "
        f"MAE={cnn_metrics['mae_m']:.4f} m | RMSE={cnn_metrics['rmse_m']:.4f} m | "
        f"AbsRel={cnn_metrics['abs_rel']:.4f} | d<1.25={cnn_metrics['delta_1_25_pct']:.2f}% | "
        f"d<1.25^2={cnn_metrics['delta_1_25_sq_pct']:.2f}% | d<1.25^3={cnn_metrics['delta_1_25_cu_pct']:.2f}% | "
        f"RockMAE={cnn_metrics['rock_mae_m']:.3f} m | CPU={cnn_metrics['mean_cpu_latency_ms']:.2f} ms"
    )
    print(f"  CNN beats Ridge per-frame MAE on {cnn_wins_frame_pct:.1f}% of {len(test_stems)} frames")
    print(f"  Peak RSS Memory: {report['memory_mb']['peak_rss_mb']} MB")
    print(f"  Saved evaluation JSON: {nn_json}")
    print(f"  Saved evaluation CSV:  {nn_csv}")
    print(f"  Saved 12-frame grid:   {nn_comp_png}")
    print(f"  Saved Ridge/CNN grid:  {grid_png}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate CNN vs Ridge depth models on held-out LuSNAR frames")
    ap.add_argument("--checkpoint", type=str, default=str(DEFAULT_CNN_CHECKPOINT))
    ap.add_argument("--test-stride", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    evaluate_and_compare(Path(args.checkpoint), test_stride=args.test_stride, num_threads=args.threads)


if __name__ == "__main__":
    main()

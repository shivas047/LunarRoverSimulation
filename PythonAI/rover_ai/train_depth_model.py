"""
rover_ai/train_depth_model.py
=============================
Trains and validates a fast CPU monocular lunar depth & obstacle-protrusion
estimation model directly on real LuSNAR Moon_1 frames (image0/color, depth,
label) using a strict temporal train/test split (first 75% of timeline for
training, last 25% held out for unbiased evaluation).

Model:
  1. Depth Residual Regressor: predicts log(Z / Z_flat) from 25 multi-scale
     visual + camera-geometry features using Ridge regression (closed-form
     normal equations accumulated over training frames).
  2. Obstacle Protrusion Classifier: predicts whether a pixel belongs to a
     protruding rock/boulder (ground-truth elevation > 0.15 m above local
     ground OR semantic Rock class) using L2-regularized linear regression
     with sigmoid calibration.

Outputs (saved in C:\\LunarData\\models):
  - lusnar_monocular_depth_v1.npz
  - model_config.json
  - depth_validation_metrics.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.features import (
    DEFAULT_PROC_H,
    DEFAULT_PROC_W,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    backproject_depth_to_rover,
    compute_flat_ground_prior,
    detect_lunar_sky_mask,
    extract_pixel_features,
)

MODELS_DIR = lf.PROJECT_DIR / "models"
COLOR_DIR = lf.DATASET_DIR / "image0" / "color"
DEPTH_DIR = lf.DATASET_DIR / "image0" / "depth"
LABEL_DIR = lf.DATASET_DIR / "image0" / "label"

ROCK_RGB = np.array([232, 250, 80], dtype=np.uint8)
SKY_RGB = np.array([34, 201, 248], dtype=np.uint8)
INVALID_SENTINEL = 65504.0


def load_frame_targets(stem: str, width: int, height: int, d_rov: np.ndarray, cam_pos: np.ndarray):
    """Load RGB, downsampled ground-truth depth, valid mask, and ground-truth obstacle target."""
    rgb = np.asarray(Image.open(COLOR_DIR / f"{stem}.png").convert("RGB"))
    depth_full = lf.read_lusnar_depth(DEPTH_DIR / f"{stem}.pfm")
    lbl_full = np.asarray(Image.open(LABEL_DIR / f"{stem}.png").convert("RGB"))

    sky_full = np.all(lbl_full == SKY_RGB, axis=2)
    rock_full = np.all(lbl_full == ROCK_RGB, axis=2)

    # Nearest downsample for depth & labels to avoid interpolating across sky/depth edges
    depth_s = cv2.resize(depth_full.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    sky_s = cv2.resize(sky_full.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    rock_s = cv2.resize(rock_full.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0

    valid = (
        np.isfinite(depth_s)
        & (depth_s >= MIN_DEPTH_M)
        & (depth_s < MAX_DEPTH_M)
        & (depth_s != INVALID_SENTINEL)
        & (~sky_s)
    )

    # Ground-truth rover-frame elevation (-Z_rover, since +Z is down)
    pts_r = backproject_depth_to_rover(np.where(valid, depth_s, MAX_DEPTH_M), d_rov, cam_pos)
    elev_m = -pts_r[:, :, 2]  # meters above rover ground plane (ground ~ 0.02..0.4 m)
    # Local ground elevation estimate via large row-wise median so gradual slopes aren't flagged as rocks
    row_ground_elev = np.median(np.where(valid, elev_m, np.nan), axis=1, keepdims=True)
    row_ground_elev = np.where(np.isfinite(row_ground_elev), row_ground_elev, 0.03)
    local_protrusion_m = elev_m - row_ground_elev

    gt_obstacle = valid & (rock_s | (local_protrusion_m > 0.16))
    return rgb, depth_s, valid, gt_obstacle, rock_s, sky_s


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    W, H = DEFAULT_PROC_W, DEFAULT_PROC_H

    stems = sorted(p.stem for p in COLOR_DIR.glob("*.png"))
    n_total = len(stems)
    print(f"Found {n_total} LuSNAR Moon_1 frames.")

    # Strict temporal split: first 75% train, last 25% held-out test
    split_idx = int(n_total * 0.75)
    train_pool = stems[:split_idx]
    test_pool = stems[split_idx:]

    # Sample 120 evenly spaced training frames and 40 evenly spaced held-out test frames
    train_stems = [train_pool[i] for i in np.linspace(0, len(train_pool) - 1, min(120, len(train_pool)), dtype=int)]
    test_stems = [test_pool[i] for i in np.linspace(0, len(test_pool) - 1, min(40, len(test_pool)), dtype=int)]
    print(f"Training on {len(train_stems)} frames (temporal [0..{split_idx-1}]), validating on {len(test_stems)} held-out frames ([{split_idx}..{n_total-1}]).")

    T_rover_cam = np.load(lf.TRANSFORM_NPY)
    cam_pos = T_rover_cam[:3, 3]
    z_flat, d_rov, horizon_mask = compute_flat_ground_prior(W, H)
    log_z_flat = np.log(z_flat)

    n_feat = 25
    XtX = np.zeros((n_feat, n_feat), dtype=np.float64)
    Xty_depth = np.zeros(n_feat, dtype=np.float64)
    Xty_obs = np.zeros(n_feat, dtype=np.float64)
    total_train_px = 0
    total_obs_px = 0

    for i, stem in enumerate(train_stems):
        rgb, depth_s, valid, gt_obs, _, _ = load_frame_targets(stem, W, H, d_rov, cam_pos)
        feats, _, _ = extract_pixel_features(rgb, z_flat, d_rov, W, H)

        m = valid
        X = feats[m].astype(np.float64)
        y_res = (np.log(depth_s[m]) - log_z_flat[m]).astype(np.float64)
        y_obs = gt_obs[m].astype(np.float64)

        # Upweight rock/obstacle pixels slightly (3x) so boulders strongly influence depth residuals
        w = np.where(gt_obs[m], 3.0, 1.0)
        Xw = X * w[:, None]
        XtX += Xw.T @ X
        Xty_depth += Xw.T @ y_res
        Xty_obs += Xw.T @ y_obs
        total_train_px += int(m.sum())
        total_obs_px += int(gt_obs[m].sum())
        if (i + 1) % 30 == 0:
            print(f"  Accumulated {i+1}/{len(train_stems)} train frames ({total_train_px:,} valid px)...")

    # Ridge regularization (do not penalize bias feature 0)
    reg_d = np.eye(n_feat, dtype=np.float64) * 500.0
    reg_d[0, 0] = 0.0
    w_depth = np.linalg.solve(XtX + reg_d, Xty_depth)

    reg_o = np.eye(n_feat, dtype=np.float64) * 500.0
    reg_o[0, 0] = 0.0
    w_obs = np.linalg.solve(XtX + reg_o, Xty_obs)

    print(f"Solved Ridge normal equations in {time.perf_counter() - t0:.2f}s (train obs px={total_obs_px:,}/{total_train_px:,}).")

    # Evaluate on held-out temporal test frames
    abs_errs = []
    sq_errs = []
    rel_errs = []
    d1_hits = 0
    d2_hits = 0
    eval_px = 0
    obs_tp = obs_fp = obs_fn = 0
    inf_times_ms = []

    for stem in test_stems:
        rgb, depth_s, valid, gt_obs, _, _ = load_frame_targets(stem, W, H, d_rov, cam_pos)
        ti0 = time.perf_counter()
        feats, rgb_s, _ = extract_pixel_features(rgb, z_flat, d_rov, W, H)
        pred_res = np.tensordot(feats, w_depth.astype(np.float32), axes=([-1], [0]))
        pred_res = np.clip(pred_res, -1.8, 0.8)
        pred_depth = np.clip(np.exp(log_z_flat + pred_res), MIN_DEPTH_M, MAX_DEPTH_M)
        pred_obs_score = np.clip(np.tensordot(feats, w_obs.astype(np.float32), axes=([-1], [0])), 0.0, 1.0)
        inf_times_ms.append((time.perf_counter() - ti0) * 1000.0)

        m = valid
        gt_d = depth_s[m]
        pr_d = pred_depth[m]
        diff = np.abs(pr_d - gt_d)
        abs_errs.append(float(diff.mean()))
        sq_errs.append(float(np.mean((pr_d - gt_d) ** 2)))
        rel_errs.append(float(np.mean(diff / np.maximum(gt_d, 1e-3))))
        ratio = np.maximum(pr_d / gt_d, gt_d / pr_d)
        d1_hits += int(np.count_nonzero(ratio < 1.25))
        d2_hits += int(np.count_nonzero(ratio < 1.25 ** 2))
        eval_px += int(m.sum())

        pred_obs = (pred_obs_score > 0.35) & m
        gt_o = gt_obs & m
        obs_tp += int(np.count_nonzero(pred_obs & gt_o))
        obs_fp += int(np.count_nonzero(pred_obs & (~gt_o)))
        obs_fn += int(np.count_nonzero((~pred_obs) & gt_o))

    mae_m = float(np.mean(abs_errs))
    rmse_m = float(np.sqrt(np.mean(sq_errs)))
    abs_rel = float(np.mean(rel_errs))
    delta_125 = d1_hits / max(eval_px, 1)
    delta_156 = d2_hits / max(eval_px, 1)
    prec = obs_tp / max(obs_tp + obs_fp, 1)
    rec_s = obs_tp / max(obs_tp + obs_fn, 1)
    f1 = 2 * prec * rec_s / max(prec + rec_s, 1e-9)
    mean_inf_ms = float(np.mean(inf_times_ms))

    print("\n=== Held-Out LuSNAR Temporal Test Metrics ===")
    print(f"  Depth MAE       : {mae_m:.3f} m")
    print(f"  Depth RMSE      : {rmse_m:.3f} m")
    print(f"  Depth AbsRel    : {abs_rel:.4f}")
    print(f"  Accuracy d<1.25 : {delta_125*100:.2f}% | d<1.25^2: {delta_156*100:.2f}%")
    print(f"  Obstacle P/R/F1 : P={prec:.3f}, R={rec_s:.3f}, F1={f1:.3f}")
    print(f"  Mean CPU latency: {mean_inf_ms:.2f} ms/frame ({W}x{H})")

    weights_path = MODELS_DIR / "lusnar_monocular_depth_v1.npz"
    np.savez(
        weights_path,
        w_depth=w_depth.astype(np.float32),
        w_obs=w_obs.astype(np.float32),
        proc_width=np.int32(W),
        proc_height=np.int32(H),
        min_depth_m=np.float32(MIN_DEPTH_M),
        max_depth_m=np.float32(MAX_DEPTH_M),
    )

    config = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "model_name": "lusnar_calibrated_ridge_v1",
        "weights_file": str(weights_path),
        "optional_onnx_path": str(MODELS_DIR / "depth_model.onnx"),
        "processing_resolution": [W, H],
        "feature_count": n_feat,
        "camera_calibration_source": str(lf.TRANSFORM_NPY),
        "training_split": {
            "dataset": "LuSNAR Moon_1 image0",
            "total_frames_available": n_total,
            "train_frames": len(train_stems),
            "test_frames_held_out": len(test_stems),
            "temporal_split_index": split_idx,
            "train_valid_pixels": total_train_px,
        },
        "held_out_lusnar_metrics": {
            "mae_m": round(mae_m, 4),
            "rmse_m": round(rmse_m, 4),
            "abs_rel": round(abs_rel, 4),
            "delta_1_25_pct": round(delta_125 * 100.0, 2),
            "delta_1_25_sq_pct": round(delta_156 * 100.0, 2),
            "obstacle_precision": round(prec, 4),
            "obstacle_recall": round(rec_s, 4),
            "obstacle_f1": round(f1, 4),
            "mean_cpu_inference_ms": round(mean_inf_ms, 2),
        },
        "calibration_disclaimer": (
            "Empirically calibrated against LuSNAR Moon_1 optical-axis ground-truth depth "
            "using validated camera pitch (-20 deg) and height (1.5 m). Distances on Unity "
            "rendered frames are geometry-calibrated approximations subject to sim-to-real "
            "appearance shift unless recalibrated per Unity lighting profile."
        ),
    }

    (MODELS_DIR / "model_config.json").write_text(json.dumps(config, indent=2))
    (MODELS_DIR / "depth_validation_metrics.json").write_text(json.dumps(config["held_out_lusnar_metrics"], indent=2))
    print(f"Saved model weights and config to: {MODELS_DIR}")


if __name__ == "__main__":
    main()

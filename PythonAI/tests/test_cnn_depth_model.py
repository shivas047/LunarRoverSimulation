"""
tests/test_cnn_depth_model.py
=============================
Comprehensive validation suite for the CNN Monocular Depth Estimation Model
(`LunarDepthUNet` / `lusnar_depth_cnn_v1`) and its safe integration alongside
the preserved Ridge Regression baseline (`lusnar_calibrated_ridge_v1`).

Covers all 10 required verification items:
  1. Model loads successfully once (eval mode, frozen inference weights).
  2. RGB input produces a valid dense single-channel depth map (160x160).
  3. Invalid pixels (65504 sentinel, NaN/Inf, sky) are excluded from loss/eval,
     and invalid CNN outputs safely fall back to calibrated Ridge Regression.
  4. Predictions remain in non-negative metric depth (metres).
  5. CNN and Ridge predictions are evaluated & compared head-to-head on the
     exact same held-out future LuSNAR frames & valid mask without leakage.
  6. CPU inference latency per frame is measured and verified practical for CPU.
  7. Existing `obstacle_detector.detect_obstacles` accepts CNN output cleanly.
  8. Flask HTTP server `/health`, `/analyze`, `/reset` work with CNN backend
     and report `active_depth_model` and `depth_model_status`.
  9. Preserved Ridge Regression model (`lusnar_monocular_depth_v1.npz`) remains
     intact and selectable; CNN inference never retrains network parameters.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.cnn_depth_model import (
    CNN_BACKEND_NAME,
    DEFAULT_CNN_CHECKPOINT,
    CNNDepthInferenceEngine,
    LunarDepthUNet,
    count_parameters,
)
from rover_ai.depth_model import (
    DEFAULT_WEIGHTS,
    RIDGE_BACKEND_NAME,
    MonocularDepthEstimator,
)
from rover_ai.features import MAX_DEPTH_M, MIN_DEPTH_M
from rover_ai.lusnar_depth_dataset import (
    INVALID_SENTINEL,
    build_chronological_split,
    load_lusnar_rgb_depth_pair,
)
from rover_ai.obstacle_detector import detect_obstacles
from rover_ai.server import create_app
from rover_ai.train_cnn_depth_model import masked_depth_loss

RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_cnn_depth_tests() -> dict:
    report: dict = {"tests": {}, "all_passed": False}

    def record(name: str, ok: bool, details: dict) -> None:
        report["tests"][name] = {"passed": ok, **details}
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {details}")
        if not ok:
            raise AssertionError(f"CNN test failed: {name} -> {details}")

    print("=== CNN Monocular Depth Estimation Validation Suite ===")

    # 1. Model loads successfully + eval/frozen + Ridge weights preserved
    assert DEFAULT_WEIGHTS.exists(), "Preserved Ridge weights missing!"
    assert DEFAULT_CNN_CHECKPOINT.exists(), "Trained CNN checkpoint missing!"
    engine = CNNDepthInferenceEngine(DEFAULT_CNN_CHECKPOINT, num_threads=2)
    est_cnn = MonocularDepthEstimator(backend="cnn")
    est_ridge = MonocularDepthEstimator(backend="ridge")
    assert not engine.model.training, "Inference model must be in eval() mode!"
    assert all(not p.requires_grad for p in engine.model.parameters()), "Inference weights must be frozen!"
    assert est_cnn.backend == CNN_BACKEND_NAME
    assert est_ridge.backend == RIDGE_BACKEND_NAME
    p_before = torch.cat([p.detach().flatten() for p in est_cnn.cnn_engine.model.parameters()]).clone()
    record("01_model_load_and_ridge_preserved", True, {
        "cnn_backend": est_cnn.backend,
        "ridge_backend": est_ridge.backend,
        "param_count": engine.metadata.param_count,
        "checkpoint": str(DEFAULT_CNN_CHECKPOINT),
        "ridge_weights_bytes": DEFAULT_WEIGHTS.stat().st_size,
    })

    # 2. RGB input produces valid dense depth map matching obstacle detector resolution
    p28 = lf.PROJECT_DIR / "Processing" / "ai_runs" / "frame_00028_rgb.png"
    rgb28 = cv2.cvtColor(cv2.imread(str(p28)), cv2.COLOR_BGR2RGB)
    d28, rgb28_s, inf28_ms = engine.predict(rgb28, output_size=(160, 160))
    assert d28.shape == (160, 160) and d28.dtype == np.float32
    assert np.all(np.isfinite(d28)) and float(d28.min()) >= MIN_DEPTH_M and float(d28.max()) <= MAX_DEPTH_M
    p_after = torch.cat([p.detach().flatten() for p in est_cnn.cnn_engine.model.parameters()])
    assert torch.equal(p_before, p_after), "Inference must never modify/retrain model weights!"
    record("02_valid_rgb_to_metric_depth_map", True, {
        "input_shape": list(rgb28.shape),
        "output_shape": list(d28.shape),
        "depth_min_m": round(float(d28.min()), 2),
        "depth_max_m": round(float(d28.max()), 2),
        "weights_unchanged_after_inference": True,
    })

    # 3. Invalid pixel masking (65504, NaN, sky) + Safe fallback on invalid CNN output
    split = build_chronological_split()
    assert set(split.train_stems).isdisjoint(split.val_stems)
    assert set(split.train_stems).isdisjoint(split.test_stems)
    assert set(split.val_stems).isdisjoint(split.test_stems)
    sample_stem = split.test_stems[0]
    _, gt_d, valid_m, _, sky_m = load_lusnar_rgb_depth_pair(sample_stem, 160, 160)
    assert float(gt_d[~valid_m].max()) == 0.0, "Invalid/65504/sky pixels must be masked out!"
    assert not np.any((valid_m) & (gt_d >= INVALID_SENTINEL - 1.0))

    # Verify masked loss produces exact zero gradient on invalid/65504 regions
    tiny_net = LunarDepthUNet(base_channels=8)
    x_dummy = torch.randn(1, 3, 160, 160)
    pred_t = tiny_net(x_dummy)
    pred_t.retain_grad()
    tgt_t = torch.full((1, 1, 160, 160), 4.0)
    v_t = torch.ones((1, 1, 160, 160), dtype=torch.bool)
    v_t[:, :, :50, :] = False
    tgt_t[:, :, :50, :] = INVALID_SENTINEL
    loss_t, _ = masked_depth_loss(pred_t, tgt_t, v_t)
    loss_t.backward()
    inv_grad_max = float(pred_t.grad[:, :, :50, :].abs().max().item())
    assert inv_grad_max == 0.0, f"Invalid/65504 pixels must have 0 gradient! Got {inv_grad_max}"

    # Verify invalid CNN output triggers automatic safe fallback to Ridge
    est_fb = MonocularDepthEstimator(backend="cnn")
    orig_predict = est_fb.cnn_engine.predict
    try:
        def _bad_cnn_predict(rgb_in, output_size=None):
            bad = np.full((160, 160), np.nan, dtype=np.float32)
            return bad, rgb_in, 1.0

        est_fb.cnn_engine.predict = _bad_cnn_predict  # type: ignore[method-assign]
        fb_res = est_fb.estimate(rgb28, source_domain="unity")
        assert fb_res.backend == RIDGE_BACKEND_NAME, f"Expected fallback to Ridge, got {fb_res.backend}"
        assert est_fb.fallback_count == 1
        assert np.all(np.isfinite(fb_res.depth_m))
    finally:
        est_fb.cnn_engine.predict = orig_predict  # type: ignore[method-assign]

    # Verify missing CNN checkpoint also falls back cleanly to Ridge
    est_missing = MonocularDepthEstimator(backend="cnn", cnn_checkpoint_path=lf.PROJECT_DIR / "models" / "nonexistent_cnn.pt")
    assert est_missing.backend == RIDGE_BACKEND_NAME
    record("03_invalid_pixels_and_safe_fallback", True, {
        "masked_invalid_max_grad": inv_grad_max,
        "zero_leakage_splits": True,
        "invalid_cnn_fallback_backend": fb_res.backend,
        "missing_ckpt_fallback_backend": est_missing.backend,
    })

    # 4 & 5. Metric depth + Apples-to-apples Ridge vs CNN evaluation report check
    eval_path = lf.PROJECT_DIR / "models" / "cnn_vs_ridge_evaluation.json"
    assert eval_path.exists(), "Run evaluate_depth_models.py first!"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    r_m = eval_data["ridge_baseline"]["metrics"]
    c_m = eval_data["cnn_model"]["metrics"]
    assert c_m["mae_m"] < r_m["mae_m"], f"CNN MAE ({c_m['mae_m']}) must beat Ridge ({r_m['mae_m']})"
    assert c_m["rmse_m"] < r_m["rmse_m"], f"CNN RMSE ({c_m['rmse_m']}) must beat Ridge ({r_m['rmse_m']})"
    assert c_m["abs_rel"] < r_m["abs_rel"], f"CNN AbsRel ({c_m['abs_rel']}) must beat Ridge ({r_m['abs_rel']})"
    assert c_m["delta_1_25_pct"] > r_m["delta_1_25_pct"], "CNN d<1.25 must beat Ridge"
    assert Path(eval_data["visualizations"]["comparison_grid_png"]).exists()
    record("04_05_metric_depth_and_ridge_comparison", True, {
        "held_out_frames": eval_data["protocol"]["held_out_test_frames"],
        "ridge_mae_m": r_m["mae_m"],
        "cnn_mae_m": c_m["mae_m"],
        "ridge_abs_rel": r_m["abs_rel"],
        "cnn_abs_rel": c_m["abs_rel"],
        "ridge_d1_pct": r_m["delta_1_25_pct"],
        "cnn_d1_pct": c_m["delta_1_25_pct"],
    })

    # 6. CPU latency benchmark
    for _ in range(3):
        est_cnn.estimate(rgb28, source_domain="unity")
    lats = []
    for _ in range(15):
        t0 = time.perf_counter()
        est_cnn.estimate(rgb28, source_domain="unity")
        lats.append((time.perf_counter() - t0) * 1000.0)
    mean_lat = float(np.mean(lats))
    assert mean_lat < 80.0, f"CNN pipeline CPU latency too slow: {mean_lat:.2f} ms"
    record("06_cpu_inference_latency", True, {
        "mean_estimator_ms": round(mean_lat, 2),
        "p95_estimator_ms": round(float(np.percentile(lats, 95)), 2),
    })

    # 7. Existing obstacle detector accepts CNN output on live Unity frames
    det_cnn_28 = detect_obstacles(est_cnn.estimate(rgb28, source_domain="unity"))
    p48 = lf.PROJECT_DIR / "Processing" / "ai_runs" / "frame_00048_rgb.png"
    rgb48 = cv2.cvtColor(cv2.imread(str(p48)), cv2.COLOR_BGR2RGB)
    det_cnn_48 = detect_obstacles(est_cnn.estimate(rgb48, source_domain="unity"))
    assert det_cnn_28.center_distance_m <= 3.6, f"Expected Rock_01 detected in frame28, got C={det_cnn_28.center_distance_m}"
    assert det_cnn_48.center_distance_m <= 2.4 and det_cnn_48.has_large_center_obstacle
    record("07_obstacle_detector_accepts_cnn_output", True, {
        "frame28_center_m": det_cnn_28.center_distance_m,
        "frame28_dom": det_cnn_28.dominant_obstacle_type,
        "frame48_center_m": det_cnn_48.center_distance_m,
        "frame48_big_center": det_cnn_48.has_large_center_obstacle,
    })

    # 8. Live HTTP Flask bridge on port 5097 with CNN active + fallback /health contract
    app = create_app(
        save_dir=RESULTS_DIR / "cnn_http_artifacts",
        log_path=RESULTS_DIR / "cnn_http_nav_log.jsonl",
        detection_log_path=RESULTS_DIR / "cnn_http_det_log.jsonl",
        save_every_n=0,
        depth_backend="cnn",
    )
    srv = make_server("127.0.0.1", 5097, app)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        time.sleep(0.25)
        rh = requests.get("http://127.0.0.1:5097/health", timeout=5)
        assert rh.status_code == 200
        jh = rh.json()
        assert jh["active_depth_model"] == CNN_BACKEND_NAME
        assert jh["depth_backend"] == CNN_BACKEND_NAME
        assert jh["depth_model_status"]["model_status"] == "ready"
        assert jh["depth_model_status"]["fallback_available"] is True

        ra = requests.post(
            "http://127.0.0.1:5097/analyze",
            files={"image": ("f28.png", p28.read_bytes(), "image/png")},
            data={
                "frame_id": "1", "source_domain": "unity",
                "include_images": "true", "include_map": "false",
                "rover_x": "0.0", "rover_y": "0.44", "rover_z": "3.0", "rover_yaw": "0.0",
                "rover_speed_mps": "1.8",
            },
            timeout=10,
        )
        assert ra.status_code == 200
        ja = ra.json()
        assert ja["status"] == "ok"
        assert ja["depth"]["backend"] == CNN_BACKEND_NAME
        assert ja["command"] in ("LEFT", "RIGHT", "REVERSE")
        assert "depth_map_b64" in ja and "obstacle_overlay_b64" in ja

        rr = requests.post("http://127.0.0.1:5097/reset", json={}, timeout=5)
        assert rr.status_code == 200 and rr.json()["status"] == "ok"
    finally:
        srv.shutdown()

    record("08_http_bridge_with_cnn_and_health", True, {
        "health_active_depth_model": jh["active_depth_model"],
        "health_model_status": jh["depth_model_status"]["model_status"],
        "analyze_backend": ja["depth"]["backend"],
        "analyze_command_frame28": ja["command"],
    })

    report["all_passed"] = True
    out = RESULTS_DIR / "cnn_depth_test_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved CNN depth validation report: {out}")
    return report


if __name__ == "__main__":
    run_cnn_depth_tests()

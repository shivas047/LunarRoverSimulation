"""
tests/test_repo_smoke.py
========================
Standalone repository verification suite for the cloned `PythonAI/` package.
Runs completely without external `C:\\LunarData` datasets or temporary logs,
verifying:
  1. Repo-relative calibration & terrain-surface paths (`lusnar_frames`,
     `camera_to_rover_transform.npy`, `data/LunarTerrain/`).
  2. Loading both `lusnar_depth_cnn_v1` (PyTorch U-Net) and preserved
     `lusnar_calibrated_ridge_v1` fallback from `PythonAI/models/`.
  3. Metric depth inference, invalid-output Ridge fallback, and obstacle detection.
  4. `TerrainCoveragePlanner` initialization and A* waypoint planning.
  5. Live Flask HTTP bridge (`/health`, `/analyze`, `/reset`) matching Unity's
     `RoverAIClient.cs` 320x320 RGB multipart payload contract.
"""

from __future__ import annotations

import io
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from werkzeug.serving import make_server

PYTHON_AI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYTHON_AI_ROOT))

import lusnar_frames as lf  # noqa: E402
from rover_ai.cnn_depth_model import CNN_BACKEND_NAME, DEFAULT_CNN_CHECKPOINT  # noqa: E402
from rover_ai.coverage_planner import DEFAULT_EXPORT_DIR, TerrainCoveragePlanner  # noqa: E402
from rover_ai.depth_model import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_WEIGHTS,
    RIDGE_BACKEND_NAME,
    MonocularDepthEstimator,
)
from rover_ai.features import MAX_DEPTH_M, MIN_DEPTH_M  # noqa: E402
from rover_ai.obstacle_detector import detect_obstacles  # noqa: E402
from rover_ai.server import create_app  # noqa: E402


def _make_synthetic_unity_frame(width: int = 320, height: int = 320) -> np.ndarray:
    """Create a realistic 320x320 lunar horizon + rock scene (dark sky top, bright regolith)."""
    rng = np.random.default_rng(7)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(height * 0.42)
    img[:horizon_y, :] = [2, 3, 5]  # black airless lunar sky

    ground = rng.integers(155, 195, size=(height - horizon_y, width, 3), dtype=np.uint8)
    img[horizon_y:, :] = ground

    # Add a center boulder silhouette + cast shadow
    cy, cx = int(height * 0.58), int(width * 0.50)
    yy, xx = np.ogrid[:height, :width]
    boulder = ((xx - cx) ** 2 + ((yy - cy) * 1.2) ** 2) <= 26 ** 2
    shadow = ((xx - (cx + 18)) ** 2 + ((yy - (cy + 14)) * 1.8) ** 2) <= 22 ** 2
    img[shadow] = [24, 24, 28]
    img[boulder] = [215, 215, 220]
    return img


def run_repo_smoke_tests() -> None:
    print("=== Portable Repository Smoke Verification ===")

    # 1. Verify repo-relative paths resolve inside PythonAI/
    assert lf.PROJECT_DIR.resolve() == PYTHON_AI_ROOT.resolve(), f"Unexpected PROJECT_DIR: {lf.PROJECT_DIR}"
    assert lf.TRANSFORM_NPY.exists(), f"Missing camera transform: {lf.TRANSFORM_NPY}"
    assert DEFAULT_CNN_CHECKPOINT.exists(), f"Missing CNN weights: {DEFAULT_CNN_CHECKPOINT}"
    assert DEFAULT_WEIGHTS.exists(), f"Missing Ridge weights: {DEFAULT_WEIGHTS}"
    assert DEFAULT_CONFIG.exists(), f"Missing model config: {DEFAULT_CONFIG}"
    assert (DEFAULT_EXPORT_DIR / "terrain_manifest.json").exists(), f"Missing terrain manifest in {DEFAULT_EXPORT_DIR}"
    print(f"  [PASS] 01_repo_relative_paths ({lf.PROJECT_DIR})")

    # 2. Verify both CNN and Ridge models load cleanly
    est_cnn = MonocularDepthEstimator(backend="cnn")
    est_ridge = MonocularDepthEstimator(backend="ridge")
    assert est_cnn.backend == CNN_BACKEND_NAME
    assert est_ridge.backend == RIDGE_BACKEND_NAME
    assert est_cnn.w_depth is not None and est_cnn.cnn_engine is not None
    print(f"  [PASS] 02_models_loaded (cnn={est_cnn.backend}, ridge={est_ridge.backend})")

    # 3. Verify inference, metric bounds, sky masking, and obstacle detector
    rgb_320 = _make_synthetic_unity_frame(320, 320)
    d_cnn = est_cnn.estimate(rgb_320, source_domain="unity")
    d_ridge = est_ridge.estimate(rgb_320, source_domain="unity")
    for label, est in (("cnn", d_cnn), ("ridge", d_ridge)):
        assert est.depth_m.shape == (160, 160)
        assert np.all(np.isfinite(est.depth_m))
        assert float(est.depth_m.min()) >= MIN_DEPTH_M - 1e-4
        assert float(est.depth_m.max()) <= MAX_DEPTH_M + 1e-4
        assert np.any(est.sky_mask)
        det = detect_obstacles(est)
        assert det.center_distance_m >= 0.0
        print(
            f"  [PASS] 03_inference_{label}: backend={est.backend}, "
            f"range=[{est.depth_m.min():.2f}, {est.depth_m.max():.2f}]m, "
            f"C={det.center_distance_m:.2f}m"
        )

    # Verify runtime fallback triggers Ridge when CNN output is invalid
    orig_predict = est_cnn.cnn_engine.predict
    try:
        def _bad_predict(rgb_in, output_size=None):
            return np.full((160, 160), np.nan, dtype=np.float32), rgb_in, 1.0

        est_cnn.cnn_engine.predict = _bad_predict  # type: ignore[method-assign]
        fb_est = est_cnn.estimate(rgb_320, source_domain="unity")
        assert fb_est.backend == RIDGE_BACKEND_NAME
        assert est_cnn.fallback_count >= 1
    finally:
        est_cnn.cnn_engine.predict = orig_predict  # type: ignore[method-assign]
    print("  [PASS] 04_runtime_ridge_fallback")

    # 4. Verify terrain coverage planner loads from repo-local terrain cache
    planner = TerrainCoveragePlanner()
    stats = planner.get_coverage_stats()
    assert len(planner.cells) > 0 and stats["accessible_cells_total"] > 0
    print(f"  [PASS] 05_coverage_planner ({stats['accessible_cells_total']} accessible cells)")

    # 5. Verify live Flask HTTP endpoints (/health, /analyze, /reset)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        app = create_app(
            save_dir=tmp / "ai_runs",
            log_path=tmp / "nav.jsonl",
            detection_log_path=tmp / "det.jsonl",
            save_every_n=0,
            depth_backend="auto",
        )
        srv = make_server("127.0.0.1", 5098, app)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            time.sleep(0.2)
            rh = requests.get("http://127.0.0.1:5098/health", timeout=5)
            assert rh.status_code == 200
            jh = rh.json()
            assert jh["active_depth_model"] == CNN_BACKEND_NAME
            assert jh["depth_model_status"]["fallback_available"] is True

            buf = io.BytesIO()
            Image.fromarray(rgb_320).save(buf, format="PNG")
            ra = requests.post(
                "http://127.0.0.1:5098/analyze",
                files={"image": ("rover_00001.png", buf.getvalue(), "image/png")},
                data={
                    "frame_id": "1",
                    "source_domain": "unity",
                    "include_images": "true",
                    "include_map": "true",
                    "rover_x": "0.0",
                    "rover_y": "0.44",
                    "rover_z": "3.0",
                    "rover_yaw": "0.0",
                    "rover_speed_mps": "1.2",
                },
                timeout=15,
            )
            assert ra.status_code == 200
            ja = ra.json()
            assert ja["status"] == "ok"
            assert ja["command"] in ("FORWARD", "LEFT", "RIGHT", "REVERSE", "STOP")
            assert ja["depth"]["backend"] == CNN_BACKEND_NAME
            assert "depth_map_b64" in ja and "obstacle_overlay_b64" in ja and "exploration_map_b64" in ja

            rr = requests.post("http://127.0.0.1:5098/reset", json={}, timeout=5)
            assert rr.status_code == 200 and rr.json()["status"] == "ok"
            print(f"  [PASS] 06_flask_http_bridge (backend={ja['depth']['backend']}, cmd={ja['command']})")
        finally:
            srv.shutdown()

    print("\nAll portable repository smoke tests PASSED.")


if __name__ == "__main__":
    run_repo_smoke_tests()

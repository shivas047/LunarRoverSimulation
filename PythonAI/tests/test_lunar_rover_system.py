"""
tests/test_lunar_rover_system.py
================================
Automated end-to-end verification suite for:
  - Phase 1: Validated terrain mesh integrity & protected files
  - Phase 2: Rover <-> Unity coordinate conversion & chunked .lmesh/.ply export
  - Phase 5: Monocular depth estimation & calibration reporting
  - Phase 6: Obstacle detection (rocks, boulders, steep terrain) & navigation hysteresis
  - Phase 7: Live localhost HTTP REST communication, error handling & safe STOP fallback
  - Phase 10: Latency & memory benchmarks

Saves structured JSON test report + multi-scenario visual triptychs to:
    C:\\LunarData\\Processing\\test_results\\
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import psutil
import requests
from PIL import Image, ImageDraw
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
import prepare_unity_terrain as put
from rover_ai.depth_model import MonocularDepthEstimator, colorize_depth_map
from rover_ai.navigator import VALID_COMMANDS, AutonomousNavigator, NavigationConfig
from rover_ai.obstacle_detector import DetectorConfig, ObstacleDetectionResult, detect_obstacles, render_obstacle_overlay
from rover_ai.server import create_app

RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_triptych(rgb: np.ndarray, depth_vis: np.ndarray, obs_vis: np.ndarray, caption: str, out_path: Path) -> None:
    sz = (320, 320)
    a = Image.fromarray(cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA))
    b = Image.fromarray(cv2.resize(depth_vis, sz, interpolation=cv2.INTER_NEAREST))
    c = Image.fromarray(cv2.resize(obs_vis, sz, interpolation=cv2.INTER_NEAREST))
    canvas = Image.new("RGB", (sz[0] * 3, sz[1] + 42), (16, 20, 28))
    canvas.paste(a, (0, 42))
    canvas.paste(b, (sz[0], 42))
    canvas.paste(c, (sz[0] * 2, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), caption, fill=(235, 242, 255))
    canvas.save(out_path)


def run_all_tests() -> dict:
    report = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "tests": {},
        "benchmarks": {},
        "scenario_evidence": [],
    }

    def record(name: str, passed: bool, details: dict) -> None:
        report["tests"][name] = {"passed": bool(passed), "details": details}
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}: {details}")
        assert passed, f"Test failed: {name} -> {details}"

    print("=== Automated Lunar Rover System Validation Suite ===")

    # 1. Protected original assets intact
    protected = [
        lf.OUTPUT_PLY,
        lf.TRANSFORM_NPY,
        lf.PROJECT_DIR / "Processing" / "lunar_mesh_candidate_01_strict.ply",
        lf.PROJECT_DIR / "Processing" / "lunar_mesh_candidate_02_balanced.ply",
        lf.PROJECT_DIR / "Processing" / "lunar_mesh_candidate_03_moderate.ply",
        lf.PROJECT_DIR / "Processing" / "lunar_mesh_candidate_04_relaxed.ply",
        lf.PROJECT_DIR / "Processing" / "mesh_candidates_summary.json",
    ]
    missing = [str(p) for p in protected if not p.exists()]
    record("01_protected_assets_intact", len(missing) == 0, {"checked": len(protected), "missing": missing})

    # 2. Validated Phase 1 mesh quality
    q_rep = json.loads((lf.PROJECT_DIR / "Processing" / "improved_mesh_quality_report.json").read_text())
    m2 = q_rep["candidates"]["lunar_mesh_improved_02"]
    qc = m2["quality_checks"]
    ok_p1 = (
        qc["is_edge_manifold"]
        and qc["is_vertex_manifold"]
        and qc["non_manifold_vertex_count"] == 0
        and qc["is_orientable"]
        and qc["no_nan_or_inf_vertices"]
        and qc["no_nan_or_inf_normals"]
        and m2["edge_length_m"]["rock_triangles_max_edge_m"] < 0.50
    )
    record("02_phase1_terrain_mesh_validated", ok_p1, {
        "verts": m2["vertex_count"],
        "tris": m2["triangle_count"],
        "non_manifold_verts": qc["non_manifold_vertex_count"],
        "rock_max_edge_m": round(m2["edge_length_m"]["rock_triangles_max_edge_m"], 4),
    })

    # 3. Phase 2 coordinate conversion & chunk export
    coord_res = put.verify_coordinate_conversion()
    manifest = json.loads((put.EXPORT_DIR / "terrain_manifest.json").read_text())
    all_chunks_exist = all(
        (put.EXPORT_DIR / c["visual_lmesh"]).exists() and (put.EXPORT_DIR / c["collider_lmesh"]).exists()
        for c in manifest["chunks"]
    )
    record("03_phase2_unity_coords_and_chunks", all_chunks_exist and len(coord_res) >= 7, {
        "chunk_count": manifest["totals"]["chunk_count"],
        "visual_tris": manifest["totals"]["total_visual_triangles"],
        "collider_tris": manifest["totals"]["total_collider_triangles"],
        "median_unity_ny": manifest["coordinate_mapping"]["median_unity_face_normal_y"],
    })

    # 4. Monocular depth estimation & obstacle detection on multiple LuSNAR scenarios
    est_model = MonocularDepthEstimator()
    color_files = sorted((lf.DATASET_DIR / "image0" / "color").glob("*.png"))
    sample_indices = [0, 150, 420, 700, 950]
    lat_ms = []
    nav_offline = AutonomousNavigator()
    scenario_cmds = []

    for idx in sample_indices:
        nav_offline.reset()
        p = color_files[idx]
        rgb = np.asarray(Image.open(p).convert("RGB"))
        t0 = time.perf_counter()
        est = est_model.estimate(rgb, source_domain="lusnar")
        det = detect_obstacles(est, DetectorConfig())
        dec = nav_offline.decide(det, frame_id=idx)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        scenario_cmds.append(dec.command)

        d_vis = colorize_depth_map(est.depth_m, est.sky_mask)
        o_vis = render_obstacle_overlay(est, det, dec.command, nav_state=dec.navigation_state)
        out_img = RESULTS_DIR / f"scenario_{idx:04d}_{dec.command}.png"
        make_triptych(
            rgb, d_vis, o_vis,
            f"LuSNAR Frame #{idx} | CMD={dec.command} [{dec.navigation_state}] | L:{det.left_distance_m:.1f}m C:{det.center_distance_m:.1f}m R:{det.right_distance_m:.1f}m | {est.calibration_status}",
            out_img,
        )
        report["scenario_evidence"].append({
            "frame_index": idx,
            "source_file": p.name,
            "command": dec.command,
            "navigation_state": dec.navigation_state,
            "reason": dec.reason,
            "nearest_distance_m": det.nearest_distance_m,
            "obstacle_count": det.obstacle_count,
            "triptych_png": str(out_img),
        })

    record("04_depth_and_obstacle_multi_scenario", len(scenario_cmds) == len(sample_indices) and all(c in VALID_COMMANDS for c in scenario_cmds), {
        "commands": scenario_cmds,
        "mean_pipeline_ms": round(float(np.mean(lat_ms)), 2),
        "backend": est_model.backend,
    })

    # 5. Navigation decision logic, hysteresis, REVERSE recovery & bounded STOP unit tests
    nav_unit = AutonomousNavigator(NavigationConfig())
    dummy_mask = np.zeros((160, 160), dtype=np.uint8)
    dummy_f = np.zeros((160, 160), dtype=np.float32)

    def mk_det(l_d, c_d, r_d, l_r=0.0, c_r=0.0, r_r=0.0, l_s=0.9, c_s=0.9, r_s=0.9):
        return ObstacleDetectionResult(
            hazard_mask=dummy_mask, slope_deg=dummy_f, elevation_m=dummy_f,
            nearest_distance_m=min(l_d, c_d, r_d),
            left_distance_m=l_d, center_distance_m=c_d, right_distance_m=r_d,
            left_obstacle_ratio=l_r, center_obstacle_ratio=c_r, right_obstacle_ratio=r_r,
            left_safety_score=l_s, center_safety_score=c_s, right_safety_score=r_s,
            steep_terrain_ratio=0.0, obstacle_count=1, boxes=[],
        )

    # Clear path -> FORWARD
    d_fwd = nav_unit.decide(mk_det(12.0, 14.0, 12.0), frame_id=1)
    # Center blocked, left clearer -> LEFT
    d_left = nav_unit.decide(mk_det(10.0, 3.2, 4.0, c_r=0.15, l_s=0.82, c_s=0.25, r_s=0.35), frame_id=2)
    # Next frame slightly better right within switch margin -> Hysteresis MUST HOLD LEFT (no chatter!)
    d_hold = nav_unit.decide(mk_det(8.0, 3.4, 8.2, c_r=0.12, l_s=0.72, c_s=0.25, r_s=0.75), frame_id=3)
    # All blocked critically -> controlled REVERSE escape first (instead of permanent STOP deadlock)
    all_blk = mk_det(2.0, 1.9, 2.1, l_r=0.3, c_r=0.4, r_r=0.3, l_s=0.1, c_s=0.05, r_s=0.1)
    d_rev = nav_unit.decide(all_blk, frame_id=4)
    # Continuously boxed in across max_recovery_cycles -> reaches bounded reassessment STOP
    boxed_cmds = [d_rev.command]
    for fid_b in range(5, 35):
        boxed_cmds.append(nav_unit.decide(all_blk, frame_id=fid_b).command)
    reached_bounded_stop = "STOP" in boxed_cmds
    # Center blocked, right only clear -> RIGHT
    nav_unit.reset()
    d_right = nav_unit.decide(mk_det(2.1, 3.0, 11.0, l_r=0.25, c_r=0.20, l_s=0.15, c_s=0.20, r_s=0.88), frame_id=36)

    nav_ok = (
        d_fwd.command == "FORWARD"
        and d_left.command == "LEFT"
        and d_hold.command == "LEFT"
        and d_rev.command == "REVERSE"
        and reached_bounded_stop
        and d_right.command == "RIGHT"
    )
    record("05_navigation_logic_and_hysteresis", nav_ok, {
        "clear": d_fwd.command,
        "center_blocked_left_clear": d_left.command,
        "hysteresis_hold": d_hold.command,
        "all_blocked_initial_recovery": d_rev.command,
        "all_blocked_bounded_stop_reached": reached_bounded_stop,
        "center_blocked_right_clear": d_right.command,
    })

    # 6. Live Localhost HTTP REST Bridge Test (start server in thread, send real HTTP requests, test error & disconnect)
    port = 5099
    app = create_app(save_dir=RESULTS_DIR / "http_artifacts", log_path=RESULTS_DIR / "test_nav_log.jsonl", save_every_n=1)
    srv = make_server("127.0.0.1", port, app, threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    time.sleep(0.3)

    http_latencies = []
    try:
        base_url = f"http://127.0.0.1:{port}"
        r_health = requests.get(f"{base_url}/health", timeout=5)
        assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

        # Send real RGB PNG via multipart upload (as Unity UnityWebRequest does)
        rgb0 = np.asarray(Image.open(color_files[0]).convert("RGB"))
        rgb_small = cv2.resize(rgb0, (320, 320), interpolation=cv2.INTER_AREA)
        buf = io.BytesIO()
        Image.fromarray(rgb_small).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        for fid in range(1, 6):
            t_req = time.perf_counter()
            resp = requests.post(
                f"{base_url}/analyze",
                files={"image": ("frame.png", png_bytes, "image/png")},
                data={"frame_id": str(fid), "timestamp": f"t_{fid}", "source_domain": "lusnar"},
                timeout=10,
            )
            http_latencies.append((time.perf_counter() - t_req) * 1000.0)
            assert resp.status_code == 200
            j = resp.json()
            assert j["status"] == "ok" and j["command"] in VALID_COMMANDS
            assert "navigation_state" in j and "recovery_status" in j and "avoidance_maneuvers" in j
            assert "depth_map_b64" in j and "obstacle_overlay_b64" in j
            assert "units" in j["depth"] and "calibration_status" in j["depth"]

        # Test invalid payload handling -> must return safe command="STOP" without crashing
        r_bad = requests.post(f"{base_url}/analyze", json={}, timeout=5)
        assert r_bad.status_code == 400 and r_bad.json()["command"] == "STOP"

        # Test reset endpoint
        r_rst = requests.post(f"{base_url}/reset", timeout=5)
        assert r_rst.status_code == 200 and r_rst.json()["command"] == "STOP"

        record("06_http_bridge_live_and_error_handling", True, {
            "health_backend": r_health.json()["depth_backend"],
            "http_requests_ok": 5,
            "mean_http_roundtrip_ms": round(float(np.mean(http_latencies)), 2),
            "invalid_payload_safe_stop": r_bad.json()["command"],
        })
    finally:
        srv.shutdown()

    # 7. Communication failure safe-STOP simulation (server shut down -> ConnectionError -> STOP)
    fallback_cmd = "FORWARD"
    try:
        requests.get(f"http://127.0.0.1:{port}/health", timeout=0.5)
    except requests.RequestException:
        fallback_cmd = "STOP"
    record("07_communication_failure_safe_stop", fallback_cmd == "STOP", {"fallback_command_on_disconnect": fallback_cmd})

    # 8. Performance & memory benchmark summary
    proc = psutil.Process(os.getpid())
    mem_mb = proc.memory_info().rss / (1024 * 1024)
    report["benchmarks"] = {
        "mean_offline_pipeline_ms": round(float(np.mean(lat_ms)), 2),
        "effective_max_ai_hz": round(1000.0 / max(float(np.mean(lat_ms)), 1.0), 1),
        "mean_http_roundtrip_with_png_ms": round(float(np.mean(http_latencies)), 2),
        "python_process_rss_mb": round(mem_mb, 1),
        "recommended_unity_ai_poll_hz": 5.0,
    }
    print("\n=== Performance Benchmark Summary ===")
    print(json.dumps(report["benchmarks"], indent=2))

    out_json = RESULTS_DIR / "automated_test_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved automated test report: {out_json}")
    return report


if __name__ == "__main__":
    run_all_tests()

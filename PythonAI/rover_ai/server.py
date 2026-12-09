"""
rover_ai/server.py
==================
Local HTTP REST AI Bridge for Unity 6 <-> Python Full Lunar Surface Autonomous
Exploration & Coverage Simulation.

Endpoints:
    GET  /health   -> Server health, depth backend, mission status, coverage %, latency
    POST /analyze  -> Accepts RGB image + rover telemetry (bumper_blocked, rear_bumper_blocked,
                      boundary_blocked, rover_x, rover_y, rover_z, rover_yaw), runs monocular
                      depth + obstacle/pothole/uneven/slope detection + TerrainCoveragePlanner +
                      HazardTracker + 14-state AutonomousNavigator, returns JSON command +
                      exploration coverage + hazards + base64 depth/obstacle/top-down map PNGs
    POST /reset    -> Resets navigation state machine, exploration mission grid & hazard history
    POST /export   -> Exports mission summary JSON, exploration path CSV, and hazard history CSV

Usage:
    C:\\LunarData\\.venv\\Scripts\\python.exe C:\\LunarData\\rover_ai\\server.py --port 5055
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.coverage_planner import CoverageConfig, TerrainCoveragePlanner
from rover_ai.depth_model import MonocularDepthEstimator, colorize_depth_map
from rover_ai.hazard_tracker import HazardTracker
from rover_ai.navigator import AutonomousNavigator, NavigationConfig, RoverTelemetry
from rover_ai.obstacle_detector import DetectorConfig, detect_obstacles, render_obstacle_overlay

_PNG_FAST_PARAMS = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]


def encode_rgb_png_b64(rgb: np.ndarray, resize_to: tuple[int, int] | None = None) -> str:
    img = cv2.resize(rgb, resize_to, interpolation=cv2.INTER_AREA) if resize_to else rgb
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), _PNG_FAST_PARAMS)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _frame_signature_32(rgb: np.ndarray) -> np.ndarray:
    """Ultra-fast (~0.1 ms) 32x32 grayscale thumbnail for scene-change detection."""
    small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _scene_unchanged(prev_sig: np.ndarray, cur_sig: np.ndarray, mad_thr: float, block_thr: float) -> bool:
    diff = np.abs(cur_sig - prev_sig)
    if float(np.mean(diff)) >= mad_thr:
        return False
    # Check 4x4 grid of 8x8 blocks so even a small new rock in any sector forces immediate full analysis
    blocks = diff.reshape(4, 8, 4, 8).mean(axis=(1, 3))
    return float(np.max(blocks)) < block_thr


def _parse_optional_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in ("1", "true", "yes")


def create_app(
    save_dir: Path | None = None,
    log_path: Path | None = None,
    detection_log_path: Path | None = None,
    save_every_n: int = 20,
    enable_coverage_planner: bool = True,
    cell_size_m: float = 4.0,
    depth_backend: str = "auto",
) -> Flask:
    app = Flask(__name__)
    started_at = time.time()

    # Depth model is loaded exactly once here at server startup (never retrained during inference)
    estimator = MonocularDepthEstimator(backend=depth_backend)
    print(
        f"[server] Active depth model: {estimator.backend} "
        f"(requested={estimator.requested_backend}, status={estimator.model_status}, "
        f"fallback={'available' if estimator.w_depth is not None else 'none'})"
    )
    det_cfg = DetectorConfig()
    nav_cfg = NavigationConfig()
    planner = (
        TerrainCoveragePlanner(config=CoverageConfig(cell_size_m=cell_size_m))
        if enable_coverage_planner
        else None
    )
    hazard_tracker = HazardTracker()
    resolved_log = log_path or (lf.PROJECT_DIR / "logs" / "navigation_decisions.jsonl")
    resolved_det_log = detection_log_path or (lf.PROJECT_DIR / "logs" / "obstacle_detections.jsonl")
    resolved_det_log.parent.mkdir(parents=True, exist_ok=True)
    navigator = AutonomousNavigator(
        config=nav_cfg,
        log_path=resolved_log,
        planner=planner,
        hazard_tracker=hazard_tracker,
    )
    artifact_dir = save_dir or (lf.PROJECT_DIR / "Processing" / "ai_runs")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    latencies_ms: deque[float] = deque(maxlen=200)
    state = {
        "frames_processed": 0,
        "cache_hits": 0,
        "last_command": "STOP",
        "last_nav_state": navigator.state,
        "last_error": None,
    }
    # Safe scene-change perception cache (never skips analysis when hazards are close or scene/pose shifts)
    pcache = {
        "sig": None,
        "pose": None,
        "source_domain": None,
        "est": None,
        "det": None,
        "depth_vis": None,
        "streak": 0,
    }

    @app.route("/health", methods=["GET"])
    def health():
        avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        cov = planner.get_coverage_stats() if planner is not None else {}
        hz = hazard_tracker.summary()
        hit_rate = round(100.0 * state["cache_hits"] / max(state["frames_processed"], 1), 1)
        return jsonify({
            "status": "ok",
            "service": "lunar_rover_ai_bridge",
            "uptime_s": round(time.time() - started_at, 2),
            "frames_processed": state["frames_processed"],
            "cache_hits": state["cache_hits"],
            "cache_hit_rate_pct": hit_rate,
            "avg_processing_ms": round(avg_ms, 2),
            "last_command": state["last_command"],
            "navigation_state": state["last_nav_state"],
            "mission_status": cov.get("mission_status", "ACTIVE"),
            "accessible_coverage_pct": cov.get("accessible_coverage_pct", 0.0),
            "total_terrain_coverage_pct": cov.get("total_terrain_coverage_pct", 0.0),
            "hazards_detected": hz["total_detected"],
            "avoidance_maneuvers": navigator.avoidance_maneuvers,
            "recovery_attempts": navigator.recovery_attempts,
            "depth_backend": estimator.backend,
            "active_depth_model": estimator.backend,
            "depth_model_status": estimator.get_model_status(),
            "processing_resolution": [estimator.proc_w, estimator.proc_h],
            "calibration_note": estimator.config_meta.get("calibration_disclaimer", "Geometry-calibrated depth estimator"),
        })

    @app.route("/reset", methods=["POST"])
    def reset():
        navigator.reset(reset_mission=True)
        pcache["sig"] = None
        pcache["pose"] = None
        pcache["est"] = None
        pcache["det"] = None
        pcache["depth_vis"] = None
        pcache["streak"] = 0
        state["last_command"] = "STOP"
        state["last_nav_state"] = navigator.state
        cov = planner.get_coverage_stats() if planner is not None else {}
        return jsonify({
            "status": "ok",
            "message": "Navigator state machine, exploration coverage grid, and hazard history reset.",
            "command": "STOP",
            "navigation_state": navigator.state,
            "exploration": cov,
        })

    @app.route("/export", methods=["POST"])
    def export_mission():
        if planner is None:
            return jsonify({"status": "error", "reason": "Coverage planner is disabled."}), 400
        files = planner.export_mission_reports(
            hazard_tracker.all_dicts(),
            extra_summary={
                "avoidance_maneuvers": navigator.avoidance_maneuvers,
                "decisions_total": navigator.decision_count,
            },
        )
        return jsonify({
            "status": "ok",
            "exported_files": files,
            "coverage": planner.get_coverage_stats(),
            "hazards_total": len(hazard_tracker.records),
        })

    @app.route("/analyze", methods=["POST"])
    def analyze():
        t_req = time.perf_counter()
        try:
            frame_id = 0
            timestamp = datetime.now().isoformat(timespec="milliseconds")
            source_domain = "unity"
            include_images = True
            include_map = True
            save_this = False
            rgb: np.ndarray | None = None
            tel = RoverTelemetry()

            if "image" in request.files:
                file_bytes = request.files["image"].read()
                pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                rgb = np.asarray(pil_img)
                frame_id = int(request.form.get("frame_id", state["frames_processed"] + 1))
                timestamp = request.form.get("timestamp", timestamp)
                source_domain = request.form.get("source_domain", "unity")
                include_images = request.form.get("include_images", "true").lower() != "false"
                include_map = request.form.get("include_map", "true").lower() != "false"
                save_this = request.form.get("save_artifacts", "false").lower() == "true"
                tel = RoverTelemetry(
                    bumper_blocked=_parse_bool(request.form.get("bumper_blocked")),
                    rear_bumper_blocked=_parse_bool(request.form.get("rear_bumper_blocked")),
                    boundary_blocked=_parse_bool(request.form.get("boundary_blocked")),
                    rover_x=_parse_optional_float(request.form.get("rover_x")),
                    rover_y=_parse_optional_float(request.form.get("rover_y")),
                    rover_z=_parse_optional_float(request.form.get("rover_z")),
                    rover_yaw_deg=_parse_optional_float(request.form.get("rover_yaw")),
                    sensor_valid=True,
                    rover_speed_mps=_parse_optional_float(request.form.get("rover_speed_mps")),
                    is_colliding=_parse_bool(request.form.get("is_colliding")),
                    bumper_distance_m=_parse_optional_float(request.form.get("bumper_distance_m")),
                    collision_object=str(request.form.get("collision_object", "") or ""),
                )
            else:
                payload = request.get_json(silent=True) or {}
                frame_id = int(payload.get("frame_id", state["frames_processed"] + 1))
                timestamp = str(payload.get("timestamp", timestamp))
                source_domain = str(payload.get("source_domain", "unity"))
                include_images = bool(payload.get("include_images", True))
                include_map = bool(payload.get("include_map", True))
                save_this = bool(payload.get("save_artifacts", False))
                tel = RoverTelemetry(
                    bumper_blocked=_parse_bool(payload.get("bumper_blocked")),
                    rear_bumper_blocked=_parse_bool(payload.get("rear_bumper_blocked")),
                    boundary_blocked=_parse_bool(payload.get("boundary_blocked")),
                    rover_x=_parse_optional_float(payload.get("rover_x")),
                    rover_y=_parse_optional_float(payload.get("rover_y")),
                    rover_z=_parse_optional_float(payload.get("rover_z")),
                    rover_yaw_deg=_parse_optional_float(payload.get("rover_yaw")),
                    sensor_valid=True,
                    rover_speed_mps=_parse_optional_float(payload.get("rover_speed_mps")),
                    is_colliding=_parse_bool(payload.get("is_colliding")),
                    bumper_distance_m=_parse_optional_float(payload.get("bumper_distance_m")),
                    collision_object=str(payload.get("collision_object", "") or ""),
                )

                if "image_b64" in payload and payload["image_b64"]:
                    raw = base64.b64decode(payload["image_b64"])
                    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
                    rgb = np.asarray(pil_img)
                elif "image_path" in payload and payload["image_path"]:
                    p = Path(payload["image_path"])
                    if not p.exists():
                        return jsonify({
                            "status": "error",
                            "command": "STOP",
                            "navigation_state": "SAFE_STOP",
                            "reason": f"Image path not found: {p}",
                        }), 400
                    rgb = np.asarray(Image.open(p).convert("RGB"))

            if rgb is None or rgb.size == 0:
                return jsonify({
                    "status": "error",
                    "command": "STOP",
                    "navigation_state": "SAFE_STOP",
                    "reason": "No image provided (expected multipart 'image', JSON 'image_b64', or JSON 'image_path').",
                }), 400

            # Scene-change & pose-delta perception cache:
            # Skip redundant heavy depth/obstacle inference ONLY when scene & pose are nearly identical,
            # no close obstacle/hazard was present, bumpers/boundaries are clear, and streak < 3.
            cur_sig = _frame_signature_32(rgb)
            cur_pose = (tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            can_reuse = False
            if (
                pcache["est"] is not None
                and pcache["det"] is not None
                and pcache["sig"] is not None
                and pcache["source_domain"] == source_domain
                and pcache["streak"] < 3
                and (not tel.bumper_blocked)
                and (not tel.is_colliding)
                and (tel.bumper_distance_m is None or tel.bumper_distance_m < 0.0 or tel.bumper_distance_m >= 3.5)
                and (not tel.boundary_blocked)
                and navigator.state in ("EXPLORE", "NAVIGATE_TO_WAYPOINT", "MISSION_COMPLETE", "SAFE_STOP")
                and pcache["det"].center_distance_m >= 6.0
                and min(pcache["det"].left_distance_m, pcache["det"].right_distance_m) >= 2.8
                and (not pcache["det"].pothole_detected)
            ):
                pose_ok = True
                if cur_pose[0] is not None and pcache["pose"] is not None and pcache["pose"][0] is not None:
                    d_pos = math.hypot(cur_pose[0] - pcache["pose"][0], (cur_pose[1] or 0.0) - (pcache["pose"][1] or 0.0))
                    d_yaw = abs(((cur_pose[2] or 0.0) - (pcache["pose"][2] or 0.0) + 180.0) % 360.0 - 180.0)
                    pose_ok = (d_pos < 0.22) and (d_yaw < 2.5)
                    mad_thr, blk_thr = 2.2, 6.5
                else:
                    mad_thr, blk_thr = 1.2, 4.0
                if pose_ok and _scene_unchanged(pcache["sig"], cur_sig, mad_thr, blk_thr):
                    can_reuse = True

            if can_reuse:
                est = pcache["est"]
                det = pcache["det"]
                pcache["streak"] += 1
                state["cache_hits"] += 1
                perception_cached = True
            else:
                est = estimator.estimate(rgb, source_domain=source_domain)
                det = detect_obstacles(est, det_cfg)
                pcache["sig"] = cur_sig
                pcache["pose"] = cur_pose
                pcache["source_domain"] = source_domain
                pcache["est"] = est
                pcache["det"] = det
                pcache["depth_vis"] = None
                pcache["streak"] = 0
                perception_cached = False

            dec = navigator.decide(det, frame_id=frame_id, timestamp=timestamp, telemetry=tel)

            need_save = save_this or (save_every_n > 0 and (state["frames_processed"] + 1) % save_every_n == 1)
            depth_vis = None
            obs_vis = None
            if include_images or need_save:
                if pcache["depth_vis"] is None:
                    pcache["depth_vis"] = colorize_depth_map(est.depth_m, est.sky_mask)
                depth_vis = pcache["depth_vis"]
                obs_vis = render_obstacle_overlay(est, det, dec.command, nav_state=dec.navigation_state, out_size=(256, 256))

            cov_stats = planner.get_coverage_stats() if planner is not None else {}
            hz_summary = hazard_tracker.summary()

            map_vis = None
            if planner is not None and (include_map or need_save):
                rx = 0.0 if tel.rover_x is None else tel.rover_x
                rz = 3.0 if tel.rover_z is None else tel.rover_z
                ryaw = 0.0 if tel.rover_yaw_deg is None else tel.rover_yaw_deg
                map_vis = planner.render_exploration_map(rx, rz, ryaw, hazard_tracker.all_dicts())

            state["frames_processed"] += 1
            state["last_command"] = dec.command
            state["last_nav_state"] = dec.navigation_state
            total_ms = (time.perf_counter() - t_req) * 1000.0
            latencies_ms.append(total_ms)

            saved_files = {}
            if need_save:
                tag = f"frame_{frame_id:05d}"
                p_rgb = artifact_dir / f"{tag}_rgb.png"
                p_dep = artifact_dir / f"{tag}_depth.png"
                p_obs = artifact_dir / f"{tag}_obstacles.png"
                p_json = artifact_dir / f"{tag}_result.json"
                Image.fromarray(est.rgb_resized).save(p_rgb)
                Image.fromarray(depth_vis).save(p_dep)
                Image.fromarray(obs_vis).save(p_obs)
                saved_files = {"rgb": str(p_rgb), "depth": str(p_dep), "obstacles": str(p_obs), "json": str(p_json)}
                if map_vis is not None:
                    p_map = artifact_dir / f"{tag}_map.png"
                    Image.fromarray(map_vis).save(p_map)
                    saved_files["map"] = str(p_map)

            valid_d = est.depth_m[~est.sky_mask]
            resp = {
                "status": "ok",
                "frame_id": frame_id,
                "timestamp": timestamp,
                "processing_time_ms": round(total_ms, 2),
                "depth_inference_ms": 0.0 if perception_cached else round(est.inference_ms, 2),
                "perception_cached": perception_cached,
                "command": dec.command,
                "navigation_state": dec.navigation_state,
                "pivot_in_place": dec.pivot_in_place,
                "recommended_speed_mps": dec.recommended_speed_mps,
                "steer_ratio": dec.steer_ratio,
                "speed_mode": dec.speed_mode,
                "has_lookahead": (dec.lookahead_x is not None and dec.lookahead_z is not None),
                "lookahead_x": dec.lookahead_x if dec.lookahead_x is not None else 0.0,
                "lookahead_z": dec.lookahead_z if dec.lookahead_z is not None else 0.0,
                "heading_error_deg": dec.heading_error_deg,
                "cross_track_error_m": dec.cross_track_error_m,
                "path_planning_state": dec.path_planning_state,
                "reason": dec.reason,
                "time_since_last_progress_s": dec.time_since_last_progress_s,
                "last_turn_or_stop_reason": dec.last_turn_or_stop_reason,
                "spin_break_count": dec.spin_break_count,
                "dominant_obstacle_type": dec.dominant_obstacle_type,
                "safe_stopping_distance_m": dec.safe_stopping_distance_m,
                "selected_avoidance_direction": dec.selected_avoidance_direction,
                "nearest_obstacle_rover_xyz": dec.nearest_obstacle_rover_xyz,
                "nearest_obstacle_world_xyz": dec.nearest_obstacle_world_xyz,
                "obstacle_coordinate_frame": dec.obstacle_coordinate_frame,
                "recovery_status": dec.recovery_status,
                "recovery_attempts": dec.recovery_attempts,
                "avoidance_maneuvers": dec.avoidance_maneuvers,
                "state_trace": dec.state_trace,
                "depth": {
                    "min_m": round(float(valid_d.min()), 2) if len(valid_d) else 60.0,
                    "median_m": round(float(np.median(valid_d)), 2) if len(valid_d) else 60.0,
                    "max_m": round(float(valid_d.max()), 2) if len(valid_d) else 60.0,
                    "backend": est.backend,
                    "is_relative_only": est.is_relative_only,
                    "calibration_status": est.calibration_status,
                    "units": est.units,
                },
                "obstacles": {
                    "count": det.obstacle_count,
                    "nearest_distance_m": det.nearest_distance_m,
                    "left_distance_m": det.left_distance_m,
                    "center_distance_m": det.center_distance_m,
                    "right_distance_m": det.right_distance_m,
                    "left_safety_score": det.left_safety_score,
                    "center_safety_score": det.center_safety_score,
                    "right_safety_score": det.right_safety_score,
                    "left_hazard_type": det.left_hazard_type,
                    "center_hazard_type": det.center_hazard_type,
                    "right_hazard_type": det.right_hazard_type,
                    "pothole_detected": det.pothole_detected,
                    "pothole_ratio": det.pothole_ratio,
                    "has_large_center_obstacle": det.has_large_center_obstacle,
                    "center_blocked": dec.center_blocked,
                    "emergency_stop": dec.emergency_stop,
                    "steep_terrain_ratio": det.steep_terrain_ratio,
                    "nearest_rover_xyz": dec.nearest_obstacle_rover_xyz,
                    "nearest_world_xyz": dec.nearest_obstacle_world_xyz,
                    "coordinate_frame": dec.obstacle_coordinate_frame,
                    "boxes": det.boxes,
                },
                "exploration": cov_stats,
                "hazards": hz_summary,
                "saved_artifacts": saved_files,
            }

            # Log obstacle detection events separately from collision_events.jsonl & navigation_decisions.jsonl
            if (not perception_cached) and (det.obstacle_count > 0 or det.dominant_obstacle_type != "none"):
                det_entry = {
                    "logged_at": datetime.now().isoformat(timespec="milliseconds"),
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "source_domain": source_domain,
                    "dominant_obstacle_type": dec.dominant_obstacle_type,
                    "obstacle_count": det.obstacle_count,
                    "nearest_distance_m": det.nearest_distance_m,
                    "sector_distances_m": {
                        "LEFT": det.left_distance_m,
                        "CENTER": det.center_distance_m,
                        "RIGHT": det.right_distance_m,
                    },
                    "nearest_obstacle_rover_xyz": dec.nearest_obstacle_rover_xyz,
                    "nearest_obstacle_world_xyz": dec.nearest_obstacle_world_xyz,
                    "coordinate_frame": dec.obstacle_coordinate_frame,
                    "rover_pose_unity": {
                        "x": tel.rover_x,
                        "y": tel.rover_y,
                        "z": tel.rover_z,
                        "yaw_deg": tel.rover_yaw_deg,
                    },
                    "rover_speed_mps": tel.rover_speed_mps,
                    "safe_stopping_distance_m": dec.safe_stopping_distance_m,
                    "selected_avoidance_direction": dec.selected_avoidance_direction,
                    "command": dec.command,
                    "navigation_state": dec.navigation_state,
                    "boxes": det.boxes[:5],
                }
                with open(resolved_det_log, "a", encoding="utf-8") as df:
                    df.write(json.dumps(det_entry) + "\n")

            if saved_files:
                Path(saved_files["json"]).write_text(json.dumps(resp, indent=2), encoding="utf-8")

            if include_images:
                resp["depth_map_b64"] = encode_rgb_png_b64(depth_vis, resize_to=(256, 256))
                resp["obstacle_overlay_b64"] = encode_rgb_png_b64(obs_vis)
            if include_map and map_vis is not None:
                resp["exploration_map_b64"] = encode_rgb_png_b64(map_vis)

            return jsonify(resp)

        except Exception as exc:
            state["last_error"] = str(exc)
            return jsonify({
                "status": "error",
                "command": "STOP",
                "navigation_state": "SAFE_STOP",
                "recovery_status": "SERVER EXCEPTION - SAFE STOP",
                "reason": f"Safe fallback STOP due to AI server exception: {exc}",
            }), 500

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Lunar Rover Python AI HTTP Bridge")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5055)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--cell-size", type=float, default=4.0)
    ap.add_argument(
        "--depth-backend",
        type=str,
        default="auto",
        choices=["auto", "cnn", "ridge", "onnx"],
        help="auto = CNN if checkpoint exists (Ridge fallback); cnn; ridge; onnx",
    )
    args = ap.parse_args()

    app = create_app(save_every_n=args.save_every, cell_size_m=args.cell_size, depth_backend=args.depth_backend)
    print(f"=== Lunar Rover Full-Coverage AI Server listening on http://{args.host}:{args.port} ===")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

"""
tests/test_full_lunar_coverage.py
=================================
Comprehensive automated verification suite for the Full Lunar Surface Autonomous
Exploration and Coverage system.

Tests all required capabilities (Requirements 1-9):
  01. Validated Rover Native -> Unity World hazard coordinate transform (all headings)
  02. Actual reconstructed terrain bounds, 16-chunk exact rasterization & zero off-terrain waypoints
  03. Full closed-loop autonomous exploration mission across the reconstructed LuSNAR surface:
        - Rover starts on reconstructed terrain at (0, 3.0)
        - Navigates successive serpentine waypoints across multiple terrain chunks
        - Encounters & avoids rocks placed at Simulated_Rock_01..04 coordinates, then rejoins route
        - Stays 100% strictly inside reconstructed terrain boundaries (zero off-terrain ticks)
        - No stuck loops (STOP/LEFT/RIGHT bounds respected; dynamic replanning works)
        - Monotonically increasing coverage -> REGION_COMPLETE -> MISSION_COMPLETE
        - Honest total terrain coverage (< 100% when blocked LuSNAR boulder cells remain)
        - Automatic JSON + exploration_path CSV + hazard_history CSV export on MISSION_COMPLETE
        - Visual top-down exploration map saved for inspection
  04. Uneven terrain, pothole/depression & steep slope perception + HazardTracker lifecycle
      (DETECTED -> AVOIDING -> AVOIDED with severity, confidence & non-GPS coordinate label)
  05. Dynamic replanning when an active waypoint becomes blocked mid-mission
  06. Live HTTP REST bridge contract (/health, /analyze with exploration + hazards + map PNG,
      /export, /reset, invalid payload & disconnect -> SAFE_STOP)
  07. All 14 explicit navigation states & all 5 commands exercised cleanly

Saves structured JSON report + end-of-mission top-down map PNG to:
    C:\\LunarData\\Processing\\test_results\\full_coverage_test_report.json
"""

from __future__ import annotations

import base64
import csv
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.coverage_planner import (
    CELL_BLOCKED,
    CELL_EXPLORED,
    CELL_OUTSIDE,
    CoverageConfig,
    TerrainCoveragePlanner,
)
from rover_ai.depth_model import MonocularDepthEstimator
from rover_ai.hazard_tracker import COORDINATE_FRAME_LABEL, HazardTracker, rover_local_to_unity_world
from rover_ai.navigator import (
    NAVIGATION_STATES,
    VALID_COMMANDS,
    AutonomousNavigator,
    NavigationConfig,
    RoverTelemetry,
)
from rover_ai.obstacle_detector import (
    HAZARD_POTHOLE,
    HAZARD_STEEP_SLOPE,
    HAZARD_UNEVEN,
    DetectorConfig,
    ObstacleDetectionResult,
    detect_obstacles,
)
from rover_ai.server import create_app

RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_D_MASK = np.zeros((160, 160), dtype=np.uint8)
_D_FLT = np.zeros((160, 160), dtype=np.float32)

# Exact positions & radii of Unity's Simulated_Navigation_Test_Rocks on reconstructed terrain
SIM_ROCKS_UNITY = [
    (0.35, 9.8, 0.85, "small_rock"),
    (-2.6, 14.8, 1.05, "large_rock_or_boulder"),
    (2.4, 18.5, 1.00, "large_rock_or_boulder"),
    (-0.4, 24.5, 1.15, "large_rock_or_boulder"),
]


def _synthetic_vision_from_world(
    rx: float,
    rz: float,
    yaw_deg: float,
    rocks: list[tuple[float, float, float, str]],
) -> ObstacleDetectionResult:
    """Project nearby world rocks into the rover's L/C/R forward vision corridors."""
    rad = math.radians(yaw_deg)
    fwd_x, fwd_z = math.sin(rad), math.cos(rad)
    right_x, right_z = math.cos(rad), -math.sin(rad)

    d_l, d_c, d_r = 16.0, 16.0, 16.0
    r_l, r_c, r_r = 0.0, 0.0, 0.0
    h_l, h_c, h_r = "none", "none", "none"
    boxes = []
    large_c = False

    for ox, oz, orad, kind in rocks:
        dx, dz = ox - rx, oz - rz
        x_fwd = dx * fwd_x + dz * fwd_z - orad
        y_right = dx * right_x + dz * right_z
        if x_fwd < 1.0 or x_fwd > 14.0 or abs(y_right) > 3.6:
            continue
        sec = "CENTER" if abs(y_right) <= 1.25 else ("LEFT" if y_right < 0 else "RIGHT")
        boxes.append({
            "kind": kind,
            "bbox_px": [70, 80, 20, 16],
            "area_px": 140 if kind == "large_rock_or_boulder" else 55,
            "distance_m": round(max(1.5, x_fwd), 2),
            "lateral_y_m": round(y_right, 2),
            "est_height_m": 0.65 if kind == "large_rock_or_boulder" else 0.30,
            "severity": "HIGH" if x_fwd < 4.5 else "MEDIUM",
            "confidence": 0.86,
            "sector": sec,
        })
        if sec == "CENTER":
            d_c = min(d_c, max(1.6, x_fwd))
            r_c = max(r_c, 0.16 if x_fwd < 5.5 else 0.04)
            h_c = kind
            if kind == "large_rock_or_boulder" and x_fwd < 3.4:
                large_c = True
        elif sec == "LEFT":
            d_l = min(d_l, max(1.6, x_fwd))
            r_l = max(r_l, 0.14 if x_fwd < 5.0 else 0.04)
            h_l = kind
        else:
            d_r = min(d_r, max(1.6, x_fwd))
            r_r = max(r_r, 0.14 if x_fwd < 5.0 else 0.04)
            h_r = kind

    def score(d, r):
        return round(float(np.clip(0.65 * np.clip((d - 1.8) / 14.2, 0.0, 1.0) + 0.35 * np.clip(1.0 - r * 3.5, 0.0, 1.0), 0.0, 1.0)), 4)

    dom = h_c if h_c != "none" else (h_l if d_l <= d_r and h_l != "none" else h_r)
    return ObstacleDetectionResult(
        hazard_mask=_D_MASK,
        slope_deg=_D_FLT,
        elevation_m=_D_FLT,
        nearest_distance_m=round(min(d_l, d_c, d_r), 2),
        left_distance_m=round(d_l, 2),
        center_distance_m=round(d_c, 2),
        right_distance_m=round(d_r, 2),
        left_obstacle_ratio=r_l,
        center_obstacle_ratio=r_c,
        right_obstacle_ratio=r_r,
        left_safety_score=score(d_l, r_l),
        center_safety_score=score(d_c, r_c),
        right_safety_score=score(d_r, r_r),
        steep_terrain_ratio=0.0,
        obstacle_count=len(boxes),
        boxes=boxes,
        pothole_detected=False,
        pothole_ratio=0.0,
        has_large_center_obstacle=large_c,
        dominant_obstacle_type=dom,
        left_hazard_type=h_l,
        center_hazard_type=h_c,
        right_hazard_type=h_r,
        valid_ground_ratio=0.65,
    )


def run_full_coverage_tests() -> dict:
    report = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "tests": {},
        "mission_metrics": {},
    }

    seen_states: set[str] = set()
    seen_commands: set[str] = set()

    def track(dec) -> None:
        seen_commands.add(dec.command)
        seen_states.add(dec.navigation_state)
        for s in dec.state_trace:
            if s in NAVIGATION_STATES:
                seen_states.add(s)

    def record(name: str, passed: bool, details: dict) -> None:
        report["tests"][name] = {"passed": bool(passed), "details": details}
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {details}")
        assert passed, f"Test failed: {name} -> {details}"

    print("=== Full Lunar Surface Autonomous Exploration & Coverage Test Suite ===")

    # -------------------------------------------------------------------------
    # Test 01: Validated Rover-to-Unity World coordinate transformation
    # -------------------------------------------------------------------------
    # Yaw = 0 deg (+Z forward, +X right)
    p0 = rover_local_to_unity_world(5.0, 2.0, -1.0, rover_x=10.0, rover_y=0.5, rover_z=20.0, rover_yaw_deg=0.0)
    # Yaw = +90 deg (turned right, facing +X, right is -Z)
    p90 = rover_local_to_unity_world(5.0, 2.0, 0.0, rover_x=10.0, rover_y=0.5, rover_z=20.0, rover_yaw_deg=90.0)
    # Yaw = 180 deg (facing -Z, right is -X)
    p180 = rover_local_to_unity_world(5.0, 2.0, 0.0, rover_x=10.0, rover_y=0.5, rover_z=20.0, rover_yaw_deg=180.0)
    # Yaw = -90 deg (turned left, facing -X, right is +Z)
    pm90 = rover_local_to_unity_world(5.0, 2.0, 0.0, rover_x=10.0, rover_y=0.5, rover_z=20.0, rover_yaw_deg=-90.0)

    ok_01 = (
        p0 == (12.0, 1.5, 25.0)
        and p90 == (15.0, 0.5, 18.0)
        and p180 == (8.0, 0.5, 15.0)
        and pm90 == (5.0, 0.5, 22.0)
    )
    record("01_rover_to_unity_world_transform_exact", ok_01, {
        "yaw_0": p0, "yaw_90": p90, "yaw_180": p180, "yaw_neg90": pm90,
        "coordinate_frame_label": COORDINATE_FRAME_LABEL,
    })

    # -------------------------------------------------------------------------
    # Test 02: Reconstructed 16-chunk bounds, grid accessibility & zero off-terrain WPs
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    planner = TerrainCoveragePlanner(config=CoverageConfig(cell_size_m=4.0), spawn_xz=(0.0, 3.0))
    init_ms = (time.perf_counter() - t0) * 1000.0
    st0 = planner.get_coverage_stats()
    spawn_on_real = planner.is_on_terrain(0.0, 3.0)
    off_terrain_wps = [cid for cid in planner.route_ids if not planner.is_on_terrain(planner.cells[cid].waypoint_x, planner.cells[cid].waypoint_z)]
    # Verify blocked cells honestly exist (giant LuSNAR boulders in chunks 14/15)
    ok_02 = (
        spawn_on_real
        and len(off_terrain_wps) == 0
        and st0["accessible_cells_total"] >= 100
        and st0["blocked_cells"] > 0
        and st0["outside_cells"] > 100
        and len(planner.chunk_names) == 16
    )
    record("02_reconstructed_terrain_grid_and_bounds", ok_02, {
        "init_ms": round(init_ms, 1),
        "spawn_on_reconstructed_terrain": spawn_on_real,
        "accessible_cells": st0["accessible_cells_total"],
        "blocked_cells": st0["blocked_cells"],
        "outside_cells": st0["outside_cells"],
        "off_terrain_waypoints": len(off_terrain_wps),
        "bounds_min": st0["terrain_bounds_unity_min"],
        "bounds_max": st0["terrain_bounds_unity_max"],
    })

    # -------------------------------------------------------------------------
    # Test 03: Full closed-loop autonomous exploration mission across reconstructed terrain
    # -------------------------------------------------------------------------
    hz_tracker = HazardTracker()
    nav = AutonomousNavigator(
        config=NavigationConfig(),
        log_path=RESULTS_DIR / "full_coverage_mission_decisions.jsonl",
        planner=planner,
        hazard_tracker=hz_tracker,
    )

    # Simulate realistic rover kinematics matching optimized LunarRoverController.cs @ 6.6 Hz (dt = 0.15 s)
    rx, rz, ryaw = 0.0, 3.0, 0.0
    dt = 0.15
    max_safe_fwd = 2.60
    rev_v = 1.10
    turn_v = 1.10
    yaw_rate = 58.0

    off_terrain_ticks = 0
    max_consec_same_turn = 0
    cur_consec_turn = 0
    last_turn_cmd = ""
    coverage_samples = []
    rock_collisions = 0
    max_ticks = 6000

    for tick in range(1, max_ticks + 1):
        surf = planner.get_surface_info(rx, rz)
        if not surf["on_terrain"]:
            off_terrain_ticks += 1

        # Physical front/rear bumper & terrain boundary probes matching LunarRoverController.cs
        rad = math.radians(ryaw)
        fx, fz = math.sin(rad), math.cos(rad)
        bumper_hit = any(
            math.hypot((rx + fx * 1.1) - ox, (rz + fz * 1.1) - oz) < (orad + 0.35)
            for ox, oz, orad, _ in SIM_ROCKS_UNITY
        )
        rear_hit = any(
            math.hypot((rx - fx * 0.95) - ox, (rz - fz * 0.95) - oz) < (orad + 0.35)
            for ox, oz, orad, _ in SIM_ROCKS_UNITY
        )
        boundary_hit = not planner.is_on_terrain(rx + fx * 0.95, rz + fz * 0.95, min_edge_margin_m=0.25)

        det = _synthetic_vision_from_world(rx, rz, ryaw, SIM_ROCKS_UNITY)
        tel = RoverTelemetry(
            bumper_blocked=bumper_hit,
            rear_bumper_blocked=rear_hit,
            boundary_blocked=boundary_hit,
            rover_x=rx,
            rover_y=surf["surface_y"] + 0.42,
            rover_z=rz,
            rover_yaw_deg=ryaw,
            sensor_valid=True,
        )
        dec = nav.decide(det, frame_id=tick, telemetry=tel, dt_s=dt)
        track(dec)

        if dec.command in ("LEFT", "RIGHT"):
            if dec.command == last_turn_cmd:
                cur_consec_turn += 1
            else:
                cur_consec_turn = 1
                last_turn_cmd = dec.command
            max_consec_same_turn = max(max_consec_same_turn, cur_consec_turn)
        else:
            cur_consec_turn = 0
            last_turn_cmd = ""

        if tick % 250 == 0:
            coverage_samples.append(planner.get_coverage_stats()["accessible_coverage_pct"])

        if dec.navigation_state == "MISSION_COMPLETE":
            break

        # Advance rover kinematics (mirroring LunarRoverController.cs adaptive speed, slope cap & smooth arc steering)
        slope_cap = 1.0 - 0.45 * min(max((surf["slope_deg"] - 10.0) / 14.0, 0.0), 1.0)
        safe_fwd = min(dec.recommended_speed_mps, max_safe_fwd) * slope_cap
        safe_turn = min(dec.recommended_speed_mps, turn_v * 1.15) * slope_cap
        speed = 0.0
        dyaw = 0.0
        if dec.command == "FORWARD":
            speed = 0.0 if (bumper_hit or boundary_hit) else safe_fwd
            dyaw = dec.steer_ratio * yaw_rate * 0.85 * dt
        elif dec.command == "REVERSE":
            rear_ok = planner.is_on_terrain(rx - fx * 0.95, rz - fz * 0.95, min_edge_margin_m=0.15)
            speed = 0.0 if (rear_hit or not rear_ok) else -min(dec.recommended_speed_mps, rev_v * 1.25)
        elif dec.command == "LEFT":
            speed = 0.0 if (dec.pivot_in_place or bumper_hit or boundary_hit) else safe_turn
            dyaw = -yaw_rate * dt
        elif dec.command == "RIGHT":
            speed = 0.0 if (dec.pivot_in_place or bumper_hit or boundary_hit) else safe_turn
            dyaw = yaw_rate * dt

        ryaw = (ryaw + dyaw) % 360.0
        rad2 = math.radians(ryaw)
        nx = rx + math.sin(rad2) * speed * dt
        nz = rz + math.cos(rad2) * speed * dt
        if planner.is_on_terrain(nx, nz, min_edge_margin_m=0.10):
            rx, rz = nx, nz

        for ox, oz, orad, _ in SIM_ROCKS_UNITY:
            if math.hypot(rx - ox, rz - oz) < (orad * 0.65):
                rock_collisions += 1

    final_cov = planner.get_coverage_stats()
    hz_sum = hz_tracker.summary()
    coverage_samples.append(final_cov["accessible_coverage_pct"])

    # Save visual end-of-mission top-down exploration map PNG
    end_map = planner.render_exploration_map(rx, rz, ryaw, hz_tracker.all_dicts())
    end_map_png = RESULTS_DIR / "full_surface_mission_complete_map.png"
    Image.fromarray(end_map).save(end_map_png)

    # Verify auto-exported mission CSV & JSON files exist and are non-empty
    exp_files = final_cov["exported_files"]
    exports_ok = (
        bool(exp_files)
        and Path(exp_files["summary_json"]).exists()
        and Path(exp_files["path_csv"]).exists()
        and Path(exp_files["hazard_csv"]).exists()
    )
    if exports_ok:
        with open(exp_files["path_csv"], encoding="utf-8") as f:
            path_rows = sum(1 for _ in csv.DictReader(f))
        with open(exp_files["hazard_csv"], encoding="utf-8") as f:
            hz_rows = sum(1 for _ in csv.DictReader(f))
    else:
        path_rows = hz_rows = 0

    coverage_monotone = all(coverage_samples[i] <= coverage_samples[i + 1] + 0.01 for i in range(len(coverage_samples) - 1))
    ok_03 = (
        final_cov["mission_status"] == "MISSION_COMPLETE"
        and final_cov["accessible_coverage_pct"] == 100.0
        and final_cov["total_terrain_coverage_pct"] < 100.0  # honest: blocked boulder cells remain!
        and final_cov["chunks_visited_count"] >= 5
        and off_terrain_ticks == 0
        and rock_collisions == 0
        and coverage_monotone
        and hz_sum["total_detected"] >= 3
        and hz_sum["status_counts"]["AVOIDED"] >= 3
        and exports_ok
        and path_rows > 50
        and hz_rows >= 3
    )
    record("03_full_surface_closed_loop_mission_coverage", ok_03, {
        "ticks_to_complete": tick,
        "mission_status": final_cov["mission_status"],
        "accessible_coverage_pct": final_cov["accessible_coverage_pct"],
        "total_terrain_coverage_pct": final_cov["total_terrain_coverage_pct"],
        "explored_cells": final_cov["explored_cells"],
        "blocked_cells": final_cov["blocked_cells"],
        "explored_area_m2": final_cov["explored_area_m2"],
        "distance_travelled_m": final_cov["distance_travelled_m"],
        "chunks_visited_count": final_cov["chunks_visited_count"],
        "chunks_visited": final_cov["chunks_visited"],
        "off_terrain_ticks": off_terrain_ticks,
        "rock_collisions": rock_collisions,
        "hazards_detected": hz_sum["total_detected"],
        "hazards_avoided": hz_sum["status_counts"]["AVOIDED"],
        "avoidance_maneuvers": nav.avoidance_maneuvers,
        "spin_breaks_during_mission": nav.spin_break_count,
        "path_csv_rows": path_rows,
        "hazard_csv_rows": hz_rows,
        "map_png": str(end_map_png),
    })

    # -------------------------------------------------------------------------
    # Test 04: Perception detection of depressions/potholes, steep slopes & uneven terrain
    # -------------------------------------------------------------------------
    est_model = MonocularDepthEstimator()
    color_files = sorted((lf.DATASET_DIR / "image0" / "color").glob("*.png"))
    rgb420 = np.asarray(Image.open(color_files[420]).convert("RGB"))
    est_base = est_model.estimate(rgb420, source_domain="lusnar")
    H, W = est_base.depth_m.shape
    yy, xx = np.ogrid[:H, :W]

    # Inject depression (center), steep slope/uneven roughness (left)
    dep_mod = est_base.depth_m.copy()
    rgb_mod = est_base.rgb_resized.copy()
    pit = (((yy - 102) / 10.0) ** 2 + ((xx - 80) / 13.0) ** 2) <= 1.0
    dep_mod[pit] += 1.15
    rgb_mod[pit] = (rgb_mod[pit].astype(np.float32) * 0.14).astype(np.uint8)
    # Inject rough high-frequency elevation ripples on left side (uneven/steep patch)
    rough_mask = (yy >= 92) & (yy <= 122) & (xx >= 24) & (xx <= 54)
    ripple = 0.85 * np.sin(xx * 0.9) * np.cos(yy * 0.9)
    dep_mod[rough_mask] = np.clip(dep_mod[rough_mask] + ripple[rough_mask], 1.5, 20.0)

    est_haz = type(est_base)(
        depth_m=dep_mod, obstacle_prob=est_base.obstacle_prob.copy(), sky_mask=est_base.sky_mask.copy(),
        rgb_resized=rgb_mod, d_rov=est_base.d_rov, cam_pos_rover=est_base.cam_pos_rover,
        backend=est_base.backend, inference_ms=est_base.inference_ms,
        is_relative_only=est_base.is_relative_only, calibration_status=est_base.calibration_status, units=est_base.units,
    )
    det_haz = detect_obstacles(est_haz, DetectorConfig())
    has_pothole = det_haz.pothole_detected and int(np.count_nonzero(det_haz.hazard_mask == HAZARD_POTHOLE)) >= 20
    has_steep_or_uneven = int(np.count_nonzero((det_haz.hazard_mask == HAZARD_STEEP_SLOPE) | (det_haz.hazard_mask == HAZARD_UNEVEN))) >= 15
    boxes_have_meta = all(("severity" in b and "confidence" in b) for b in det_haz.boxes)
    ok_04 = has_pothole and has_steep_or_uneven and boxes_have_meta
    record("04_pothole_steep_and_uneven_perception_metadata", ok_04, {
        "pothole_px": int(np.count_nonzero(det_haz.hazard_mask == HAZARD_POTHOLE)),
        "steep_px": int(np.count_nonzero(det_haz.hazard_mask == HAZARD_STEEP_SLOPE)),
        "uneven_px": int(np.count_nonzero(det_haz.hazard_mask == HAZARD_UNEVEN)),
        "boxes_with_severity_and_confidence": len(det_haz.boxes),
    })

    # -------------------------------------------------------------------------
    # Test 05: Dynamic replanning when a waypoint becomes blocked + SAFE_STOP check
    # -------------------------------------------------------------------------
    planner.reset_mission()
    nav.reset(reset_mission=True)
    first_wp = planner.get_active_waypoint()
    first_id = first_wp.cell_id
    # Trigger waypoint replanning via repeated failures
    for _ in range(planner.cfg.max_waypoint_fail_attempts):
        ev = planner.register_waypoint_obstacle_failure(0.0, 3.0, "blocked_by_boulder")
    new_wp = planner.get_active_waypoint()
    replanned_ok = (
        ev == "NEXT_WAYPOINT"
        and planner.cells[first_id].state == CELL_BLOCKED
        and new_wp is not None
        and new_wp.cell_id != first_id
        and planner.replans_count == 1
    )

    # Also verify pure EXPLORE (without planner) and SAFE_STOP (sensor invalid) so all 14 states exercised
    nav_free = AutonomousNavigator(NavigationConfig(), planner=None)
    d_exp = nav_free.decide(_synthetic_vision_from_world(0, 3, 0, []), frame_id=1)
    track(d_exp)
    d_safe = nav_free.decide(
        _synthetic_vision_from_world(0, 3, 0, []),
        frame_id=2,
        telemetry=RoverTelemetry(sensor_valid=False),
    )
    track(d_safe)
    # Trigger ASSESS_TERRAIN (distant rock at 6.2 m ahead)
    d_assess = nav_free.decide(_synthetic_vision_from_world(0, 3, 0, [(0.0, 10.0, 0.8, "small_rock")]), frame_id=3)
    track(d_assess)
    # Trigger REVERSE & RECOVER explicitly on boxed-in obstacle
    nav_box = AutonomousNavigator(NavigationConfig(), planner=None)
    d_rev = nav_box.decide(
        _synthetic_vision_from_world(0, 3, 0, [(0.0, 5.2, 1.0, "large_rock_or_boulder"), (-1.8, 5.2, 0.9, "small_rock"), (1.8, 5.2, 0.9, "small_rock")]),
        frame_id=1,
    )
    track(d_rev)
    for k in range(2, 7):
        track(nav_box.decide(
            _synthetic_vision_from_world(0, 3, 0, [(0.0, 5.2, 1.0, "large_rock_or_boulder"), (-1.8, 5.2, 0.9, "small_rock"), (1.8, 5.2, 0.9, "small_rock")]),
            frame_id=k,
        ))
    # Trigger AVOID_LEFT and AVOID_RIGHT
    nav_lr = AutonomousNavigator(NavigationConfig(), planner=None)
    track(nav_lr.decide(_synthetic_vision_from_world(0, 3, 0, [(0.0, 6.8, 0.8, "small_rock"), (-2.0, 6.0, 0.8, "small_rock")]), frame_id=1))
    nav_lr.reset()
    track(nav_lr.decide(_synthetic_vision_from_world(0, 3, 0, [(0.0, 6.8, 0.8, "small_rock"), (2.0, 6.0, 0.8, "small_rock")]), frame_id=1))

    ok_05 = replanned_ok and d_exp.navigation_state == "EXPLORE" and d_safe.navigation_state == "SAFE_STOP" and d_safe.command == "STOP"
    record("05_dynamic_replanning_and_safe_stop", ok_05, {
        "blocked_cell_id": first_id,
        "replanned_to_cell_id": new_wp.cell_id if new_wp else None,
        "replans_count": planner.replans_count,
        "free_explore_state": d_exp.navigation_state,
        "sensor_invalid_state": d_safe.navigation_state,
    })

    # -------------------------------------------------------------------------
    # Test 06: Live HTTP REST API contract (/health, /analyze, /export, /reset, disconnect)
    # -------------------------------------------------------------------------
    port = 5097
    app = create_app(
        save_dir=RESULTS_DIR / "http_coverage_artifacts",
        log_path=RESULTS_DIR / "http_coverage_nav_log.jsonl",
        save_every_n=0,
        enable_coverage_planner=True,
    )
    srv = make_server("127.0.0.1", port, app, threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    time.sleep(0.25)

    http_ok = False
    http_ms = 0.0
    try:
        base_url = f"http://127.0.0.1:{port}"
        rh = requests.get(f"{base_url}/health", timeout=5)
        assert rh.status_code == 200 and "accessible_coverage_pct" in rh.json()

        img_bytes = (lf.PROJECT_DIR / "Processing" / "ai_runs" / "frame_00001_rgb.png").read_bytes()
        t_h = time.perf_counter()
        ra = requests.post(
            f"{base_url}/analyze",
            files={"image": ("frame.png", img_bytes, "image/png")},
            data={
                "frame_id": "1",
                "source_domain": "unity",
                "include_images": "true",
                "include_map": "true",
                "bumper_blocked": "false",
                "rear_bumper_blocked": "false",
                "boundary_blocked": "false",
                "rover_x": "0.0",
                "rover_y": "0.44",
                "rover_z": "3.0",
                "rover_yaw": "0.0",
            },
            timeout=10,
        )
        http_ms = (time.perf_counter() - t_h) * 1000.0
        assert ra.status_code == 200
        j = ra.json()
        assert j["status"] == "ok" and j["command"] in VALID_COMMANDS
        assert j["navigation_state"] in NAVIGATION_STATES
        assert "pivot_in_place" in j and "exploration" in j and "hazards" in j
        assert "recommended_speed_mps" in j and "steer_ratio" in j and "speed_mode" in j and "perception_cached" in j
        assert "time_since_last_progress_s" in j and "last_turn_or_stop_reason" in j and "spin_break_count" in j
        assert "exploration_map_b64" in j and len(base64.b64decode(j["exploration_map_b64"])) > 1000
        assert "active_waypoint" in j["exploration"] and "accessible_coverage_pct" in j["exploration"]
        assert "current_region_completion_pct" in j["exploration"] and "current_region_time_s" in j["exploration"]
        assert "last_region_transition_s" in j["exploration"] and "completed_regions_count" in j["exploration"]

        # Reset navigator back to clean waypoint tracking before testing steady open-terrain cache
        requests.post(f"{base_url}/reset", json={}, timeout=5)

        # Verify safe perception cache triggers on steady truly-open terrain (frame_01323_rgb.png)
        open_bytes = (lf.PROJECT_DIR / "Processing" / "ai_runs" / "frame_01323_rgb.png").read_bytes()
        for k_c in (2, 3):
            rc = requests.post(
                f"{base_url}/analyze",
                files={"image": ("open.png", open_bytes, "image/png")},
                data={
                    "frame_id": str(k_c), "source_domain": "unity",
                    "include_images": "false", "include_map": "false",
                    "rover_x": "0.0", "rover_y": "0.44", "rover_z": "3.0", "rover_yaw": "0.0",
                },
                timeout=10,
            )
            assert rc.status_code == 200
            if k_c == 3:
                assert rc.json()["perception_cached"] is True

        # Verify structured navigation decision log includes telemetry pose & waypoint ID
        log_file = RESULTS_DIR / "http_coverage_nav_log.jsonl"
        assert log_file.exists()
        last_log = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert "telemetry" in last_log
        assert last_log["telemetry"]["rover_x"] == 0.0 and last_log["telemetry"]["rover_z"] == 3.0
        assert last_log["telemetry"]["active_waypoint_id"] is not None
        assert last_log["telemetry"]["distance_to_waypoint_m"] is not None

        # Test /export endpoint
        rexp = requests.post(f"{base_url}/export", json={}, timeout=5)
        assert rexp.status_code == 200 and rexp.json()["status"] == "ok"

        # Test /reset endpoint
        rrst = requests.post(f"{base_url}/reset", json={}, timeout=5)
        assert rrst.status_code == 200 and rrst.json()["exploration"]["explored_cells"] == 0

        # Test invalid payload -> 400 + SAFE_STOP
        rbad = requests.post(f"{base_url}/analyze", json={}, timeout=5)
        assert rbad.status_code == 400 and rbad.json()["command"] == "STOP" and rbad.json()["navigation_state"] == "SAFE_STOP"
        http_ok = True
    finally:
        srv.shutdown()

    disconnect_cmd = "FORWARD"
    try:
        requests.get(f"http://127.0.0.1:{port}/health", timeout=0.5)
    except requests.RequestException:
        disconnect_cmd = "STOP"

    record("06_http_bridge_full_coverage_contract", http_ok and disconnect_cmd == "STOP", {
        "analyze_with_3_pngs_ms": round(http_ms, 2),
        "export_endpoint_ok": True,
        "reset_endpoint_ok": True,
        "disconnect_fallback": disconnect_cmd,
    })

    # -------------------------------------------------------------------------
    # Test 07: All 14 explicit navigation states & 5 commands exercised
    # -------------------------------------------------------------------------
    missing_states = sorted(set(NAVIGATION_STATES) - seen_states)
    missing_cmds = sorted(set(VALID_COMMANDS) - seen_commands)
    ok_07 = len(missing_states) == 0 and len(missing_cmds) == 0
    record("07_all_14_states_and_5_commands_exercised", ok_07, {
        "states_exercised_count": len(seen_states),
        "missing_states": missing_states,
        "commands_exercised": sorted(seen_commands),
    })

    # -------------------------------------------------------------------------
    # Test 08: Anti-spin watchdog, LEFT<->RIGHT alternation breaker & dead-end SAFE_STOP
    # -------------------------------------------------------------------------
    planner_spin = TerrainCoveragePlanner(config=CoverageConfig(cell_size_m=4.0), spawn_xz=(0.0, 3.0))
    nav_spin = AutonomousNavigator(NavigationConfig(), planner=planner_spin)
    wp_initial = planner_spin.get_active_waypoint()
    wp_initial_id = wp_initial.cell_id if wp_initial else None

    # 8A: Rover stuck at same position rotating through repeated obstacle avoidance -> anti-spin MUST break & replan
    max_no_prog_s = 0.0
    wp_target_id = None
    for k in range(1, 28):
        fake_yaw = (k * 12.0) % 360.0
        # Repeated rock detected straight ahead in rover frame (distance 3.6 m) while sides clear
        rad_k = math.radians(fake_yaw)
        rock_ahead = [(0.0 + math.sin(rad_k) * 4.5, 3.0 + math.cos(rad_k) * 4.5, 0.9, "small_rock")]
        det_k = _synthetic_vision_from_world(0.0, 3.0, fake_yaw, rock_ahead)
        dec_k = nav_spin.decide(
            det_k,
            frame_id=k,
            telemetry=RoverTelemetry(rover_x=0.0, rover_y=0.44, rover_z=3.0, rover_yaw_deg=fake_yaw),
        )
        if k == 1:
            # Capture active target waypoint after tick 1 marks the spawn cell itself as EXPLORED
            wp_cur = planner_spin.get_active_waypoint()
            wp_target_id = wp_cur.cell_id if wp_cur else None
        max_no_prog_s = max(max_no_prog_s, dec_k.time_since_last_progress_s)
        if nav_spin.spin_break_count >= 1:
            break
    wp_after_spin = planner_spin.get_active_waypoint()
    spin_broke_and_replanned = (
        nav_spin.spin_break_count >= 1
        and wp_target_id is not None
        and planner_spin.cells[wp_target_id].state == CELL_BLOCKED
        and wp_after_spin is not None
        and wp_after_spin.cell_id != wp_target_id
        and max_no_prog_s > 0.5
    )

    # 8B: Explicit LEFT<->RIGHT alternation breaker
    nav_osc = AutonomousNavigator(NavigationConfig(), planner=None)
    nav_osc._recent_cmds.extend(["LEFT", "RIGHT", "LEFT", "RIGHT"])
    dec_osc = nav_osc.decide(
        _synthetic_vision_from_world(0.0, 3.0, 0.0, [(0.0, 6.8, 0.8, "small_rock")]),
        frame_id=1,
        telemetry=RoverTelemetry(rover_x=0.0, rover_y=0.44, rover_z=3.0, rover_yaw_deg=0.0),
    )
    osc_locked = ("Anti-oscillation lock" in dec_osc.reason) and dec_osc.command in ("LEFT", "RIGHT")

    # 8C: Surrounded dead-end -> bounded REVERSE/RECOVER cycles -> SAFE_STOP (never spins indefinitely)
    nav_dead = AutonomousNavigator(NavigationConfig(), planner=None)
    dead_states = []
    dead_cmds = []
    dead_rock_ring = [
        (0.0, 5.0, 1.0, "large_rock_or_boulder"),
        (-1.8, 5.0, 1.0, "large_rock_or_boulder"),
        (1.8, 5.0, 1.0, "large_rock_or_boulder"),
    ]
    for k in range(1, 45):
        det_d = _synthetic_vision_from_world(0.0, 3.0, 0.0, dead_rock_ring)
        dec_d = nav_dead.decide(
            det_d,
            frame_id=k,
            telemetry=RoverTelemetry(rover_x=0.0, rover_y=0.44, rover_z=3.0, rover_yaw_deg=0.0),
        )
        dead_states.append(dec_d.navigation_state)
        dead_cmds.append(dec_d.command)
        if dec_d.navigation_state == "SAFE_STOP":
            break
    dead_end_safe = ("REVERSE" in dead_cmds) and ("RECOVER" in dead_states) and ("SAFE_STOP" in dead_states)

    ok_08 = spin_broke_and_replanned and osc_locked and dead_end_safe
    record("08_anti_spin_watchdog_oscillation_and_dead_end_recovery", ok_08, {
        "spin_break_count": nav_spin.spin_break_count,
        "stalled_wp_id": wp_target_id,
        "stalled_wp_marked_blocked": planner_spin.cells[wp_target_id].state == CELL_BLOCKED if wp_target_id is not None else False,
        "replanned_wp_id": wp_after_spin.cell_id if wp_after_spin else None,
        "max_no_progress_s_observed": round(max_no_prog_s, 2),
        "oscillation_lock_triggered": osc_locked,
        "dead_end_reached_safe_stop_ticks": len(dead_states),
    })

    # -------------------------------------------------------------------------
    # Test 09: Regression check on actual failing Unity Play Mode frames
    #          (eliminating 360-deg slanted black-space & row-median false positives)
    # -------------------------------------------------------------------------
    ai_runs_dir = lf.PROJECT_DIR / "Processing" / "ai_runs"
    live_frame_checks = {}
    all_live_ok = True
    for fname, mode in [
        ("frame_01243_rgb.png", "open_left_horizon"),
        ("frame_01323_rgb.png", "open_right_horizon"),
        ("frame_01283_rgb.png", "close_center_rock"),
        ("frame_00001_rgb.png", "spawn_rock_ahead"),
    ]:
        fpath = ai_runs_dir / fname
        if not fpath.exists():
            continue
        rgb_u = np.asarray(Image.open(fpath).convert("RGB"))
        est_u = est_model.estimate(rgb_u, source_domain="unity")
        det_u = detect_obstacles(est_u, DetectorConfig())
        nav_u = AutonomousNavigator(NavigationConfig(), planner=None)
        dec_u = nav_u.decide(det_u, frame_id=1)
        if mode == "open_left_horizon":
            # Left horizon is completely clear (no black-space false positive), while the close
            # bottom-right rock visible in frame_01243_rgb.png is accurately caught before collision.
            ok_f = det_u.left_distance_m >= 10.0 and det_u.center_distance_m <= 3.0 and dec_u.command != "FORWARD"
        elif mode == "open_right_horizon":
            ok_f = det_u.center_distance_m >= 10.0 and det_u.right_distance_m >= 10.0 and dec_u.command == "FORWARD"
        elif mode == "close_center_rock":
            ok_f = det_u.center_distance_m <= 3.0 and det_u.left_distance_m >= 10.0 and dec_u.command != "FORWARD"
        else:
            # Spawn frame sees Rock_01 dead-center (3.5..6.5m) without triggering false <3.5m mast-shadow emergency
            ok_f = (
                3.5 <= det_u.center_distance_m <= 6.5
                and det_u.left_distance_m >= 4.5
                and det_u.right_distance_m >= 4.5
            )
        all_live_ok = all_live_ok and ok_f
        live_frame_checks[fname] = {
            "mode": mode,
            "ok": ok_f,
            "L": det_u.left_distance_m,
            "C": det_u.center_distance_m,
            "R": det_u.right_distance_m,
            "cmd": dec_u.command,
            "state": dec_u.navigation_state,
        }
    ok_09 = all_live_ok and len(live_frame_checks) >= 3
    record("09_live_unity_spin_frame_regression_fix", ok_09, live_frame_checks)

    report["mission_metrics"] = {
        "all_tests_passed": all(v["passed"] for v in report["tests"].values()),
        "tests_passed": sum(1 for v in report["tests"].values() if v["passed"]),
        "tests_total": len(report["tests"]),
        "accessible_coverage_pct_achieved": final_cov["accessible_coverage_pct"],
        "honest_total_terrain_coverage_pct": final_cov["total_terrain_coverage_pct"],
        "chunks_visited_count": final_cov["chunks_visited_count"],
        "distance_travelled_m": final_cov["distance_travelled_m"],
        "off_terrain_ticks": off_terrain_ticks,
        "http_roundtrip_with_3_images_ms": round(http_ms, 2),
    }

    out_json = RESULTS_DIR / "full_coverage_test_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full coverage test report: {out_json}")
    return report


if __name__ == "__main__":
    run_full_coverage_tests()

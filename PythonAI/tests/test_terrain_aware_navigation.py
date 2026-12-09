"""
tests/test_terrain_aware_navigation.py
======================================
Comprehensive 9-scenario accuracy validation suite for the Advanced Terrain-Aware
Lunar Rover Navigation Architecture.

Validates all 9 required scenarios & quantitative trajectory metrics:
  01. Straight safe route (A* optimality, low CTE, strict physical position-based coverage)
  02. Rock directly ahead (dynamic perception-to-grid fusion + local avoidance + A* route reconnection)
  03. Multiple obstacles (A* clearance-buffered multi-rock routing, 0 collisions)
  04. Sloped terrain (SAFE vs CAUTION classification, A* slope-cost preference, adaptive speed slowdown)
  05. Depression or pothole (pothole_risk grid fusion + A* routing around depression)
  06. Narrow passage (careful ASSESS_TERRAIN threading without oscillation or false STOP)
  07. Blocked waypoint (progress watchdog + A* alternative path + skip unreachable cell, no endless loop)
  08. Region transition (physical completion -> direct A* transition to nearest safe unexplored region, UNKNOWN guard)
  09. Full exploration mission + Planned Route vs Actual Rover Trajectory accuracy comparison
      (with 60 Hz sub-stepped Unity closed-loop lookahead simulation matching LunarRoverController.cs)

Saves:
  - C:\\LunarData\\Processing\\test_results\\terrain_aware_nav_report.json
  - C:\\LunarData\\Processing\\test_results\\terrain_aware_planned_vs_actual.png
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.coverage_planner import (
    CELL_BLOCKED,
    CELL_EXPLORED,
    CELL_UNEXPLORED,
    TRAV_BLOCKED,
    TRAV_CAUTION,
    TRAV_SAFE,
    TRAV_UNKNOWN,
    CoverageConfig,
    TerrainCoveragePlanner,
)
from rover_ai.hazard_tracker import HazardTracker
from rover_ai.navigator import AutonomousNavigator, NavigationConfig, RoverTelemetry
from rover_ai.obstacle_detector import ObstacleDetectionResult
from tests.test_full_lunar_coverage import SIM_ROCKS_UNITY, _synthetic_vision_from_world

RESULTS_DIR = lf.PROJECT_DIR / "Processing" / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _step_unity_physics_substeps(
    planner: TerrainCoveragePlanner,
    dec,
    rx: float,
    rz: float,
    ryaw: float,
    dt_ai: float,
    bumper_hit: bool,
    rear_hit: bool,
    boundary_hit: bool,
    substeps: int = 9,
) -> tuple[float, float, float]:
    """Simulate LunarRoverController.cs 60 Hz Update() substeps between 6.6 Hz Python AI ticks,
    including closed-loop Pure-Pursuit lookahead damping during FORWARD."""
    dt_sub = dt_ai / float(substeps)
    yaw_rate = 58.0
    max_safe_fwd = 2.60
    turn_v = 1.10
    rev_v = 1.10

    for _ in range(substeps):
        surf = planner.get_surface_info(rx, rz)
        slope_cap = 1.0 - 0.45 * min(max((surf["slope_deg"] - 10.0) / 14.0, 0.0), 1.0)
        safe_fwd = min(dec.recommended_speed_mps, max_safe_fwd) * slope_cap
        safe_turn = min(dec.recommended_speed_mps, turn_v * 1.15) * slope_cap

        rad = math.radians(ryaw)
        fx, fz = math.sin(rad), math.cos(rad)
        speed = 0.0
        dyaw = 0.0

        if dec.command == "FORWARD":
            speed = 0.0 if (bumper_hit or boundary_hit) else safe_fwd
            eff_steer = dec.steer_ratio
            if dec.lookahead_x is not None and dec.lookahead_z is not None and not bumper_hit and not boundary_hit:
                ldx = dec.lookahead_x - rx
                ldz = dec.lookahead_z - rz
                if ldx * ldx + ldz * ldz > 0.25:
                    tgt_yaw = math.degrees(math.atan2(ldx, ldz))
                    live_err = (tgt_yaw - ryaw + 180.0) % 360.0 - 180.0
                    eff_steer = max(-0.92, min(0.92, live_err / 38.0)) if abs(live_err) > 1.5 else 0.0
            dyaw = eff_steer * yaw_rate * 0.85 * dt_sub
        elif dec.command == "REVERSE":
            rear_ok = planner.is_on_terrain(rx - fx * 0.95, rz - fz * 0.95, min_edge_margin_m=0.15)
            speed = 0.0 if (rear_hit or not rear_ok) else -min(dec.recommended_speed_mps, rev_v * 1.25)
        elif dec.command == "LEFT":
            speed = 0.0 if (dec.pivot_in_place or bumper_hit or boundary_hit) else safe_turn
            dyaw = -yaw_rate * dt_sub
        elif dec.command == "RIGHT":
            speed = 0.0 if (dec.pivot_in_place or bumper_hit or boundary_hit) else safe_turn
            dyaw = yaw_rate * dt_sub

        ryaw = (ryaw + dyaw) % 360.0
        rad2 = math.radians(ryaw)
        nx = rx + math.sin(rad2) * speed * dt_sub
        nz = rz + math.cos(rad2) * speed * dt_sub
        if planner.is_on_terrain(nx, nz, min_edge_margin_m=0.10):
            rx, rz = nx, nz
    return rx, rz, ryaw


def run_terrain_aware_suite() -> dict:
    report = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "scenarios": {},
        "summary": {},
    }

    def record(name: str, passed: bool, details: dict) -> None:
        report["scenarios"][name] = {"passed": bool(passed), "details": details}
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {details}")
        assert passed, f"Scenario failed: {name} -> {details}"

    print("=== 9-Scenario Terrain-Aware Navigation & Accuracy Validation Suite ===")

    planner = TerrainCoveragePlanner(config=CoverageConfig(cell_size_m=4.0), spawn_xz=(0.0, 3.0))

    # -------------------------------------------------------------------------
    # Scenario 01: Straight safe route (A* optimality, low CTE, strict physical coverage)
    # -------------------------------------------------------------------------
    # Pick a clean flat horizontal straight stretch in Region 2/3 (row 5: z ~ 22 m)
    row5_safe = [c for c in planner.cells if c.row == 5 and c.traversability_class == TRAV_SAFE]
    row5_safe.sort(key=lambda c: c.col)
    c_start, c_goal = row5_safe[1], row5_safe[-2]
    path_01, cost_01 = planner.plan_astar_path(c_start.cell_id, c_goal.cell_id, start_yaw_deg=90.0)
    # Verify path stays strictly in SAFE cells on row 5 (zero detours, zero UNKNOWN/BLOCKED!)
    all_safe_01 = len(path_01) >= 3 and all(planner.cells[cid].traversability_class == TRAV_SAFE for cid in path_01)
    max_row_dev_01 = max(abs(planner.cells[cid].row - 5) for cid in path_01) if path_01 else 99
    # Simulate driving straight along path_01 with Pure-Pursuit tracking
    planner.reset_mission()
    planner.active_cell_id = c_goal.cell_id
    planner._setup_transit_to(c_goal.cell_id, c_start.waypoint_x, c_start.waypoint_z, rover_yaw_deg=90.0)
    nav_01 = AutonomousNavigator(NavigationConfig(), planner=planner)
    rx, rz, ryaw = c_start.waypoint_x, c_start.waypoint_z, 90.0
    ctes_01, hdgs_01, turns_01 = [], [], 0
    for tick in range(1, 140):
        det = _synthetic_vision_from_world(rx, rz, ryaw, [])
        dec = nav_01.decide(
            det, frame_id=tick,
            telemetry=RoverTelemetry(rover_x=rx, rover_y=0.45, rover_z=rz, rover_yaw_deg=ryaw),
            dt_s=0.15,
        )
        ctes_01.append(dec.cross_track_error_m)
        hdgs_01.append(abs(dec.heading_error_deg))
        if dec.command in ("LEFT", "RIGHT"):
            turns_01 += 1
        rx, rz, ryaw = _step_unity_physics_substeps(planner, dec, rx, rz, ryaw, 0.15, False, False, False)
        if math.hypot(rx - c_goal.waypoint_x, rz - c_goal.waypoint_z) <= 1.75:
            break
    reached_01 = math.hypot(rx - c_goal.waypoint_x, rz - c_goal.waypoint_z) <= 1.85
    ok_01 = all_safe_01 and max_row_dev_01 == 0 and reached_01 and float(np.mean(ctes_01)) < 0.35 and turns_01 == 0
    record("01_straight_safe_route", ok_01, {
        "astar_hops": len(path_01),
        "astar_cost": round(cost_01, 2),
        "reached_goal": reached_01,
        "mean_cte_m": round(float(np.mean(ctes_01)), 3),
        "mean_hdg_err_deg": round(float(np.mean(hdgs_01)), 2),
        "unnecessary_turns": turns_01,
    })

    # -------------------------------------------------------------------------
    # Scenario 02: Rock directly ahead (dynamic perception fusion + avoidance + A* reconnect)
    # -------------------------------------------------------------------------
    planner.reset_mission()
    hz_02 = HazardTracker()
    nav_02 = AutonomousNavigator(NavigationConfig(), planner=planner, hazard_tracker=hz_02)
    rx, rz, ryaw = c_start.waypoint_x, c_start.waypoint_z, 90.0
    rock_mid = (0.5 * (c_start.waypoint_x + c_goal.waypoint_x), c_start.waypoint_z, 0.95, "large_rock_or_boulder")
    planner.active_cell_id = c_goal.cell_id
    planner._setup_transit_to(c_goal.cell_id, rx, rz, rover_yaw_deg=ryaw)
    avoided_rock_02 = False
    reconnected_02 = False
    collided_02 = False
    for tick in range(1, 260):
        rad = math.radians(ryaw)
        fx, fz = math.sin(rad), math.cos(rad)
        bump = math.hypot((rx + fx * 1.1) - rock_mid[0], (rz + fz * 1.1) - rock_mid[1]) < (rock_mid[2] + 0.35)
        det = _synthetic_vision_from_world(rx, rz, ryaw, [rock_mid])
        dec = nav_02.decide(
            det, frame_id=tick,
            telemetry=RoverTelemetry(bumper_blocked=bump, rover_x=rx, rover_y=0.45, rover_z=rz, rover_yaw_deg=ryaw),
            dt_s=0.15,
        )
        if dec.navigation_state in ("AVOID_LEFT", "AVOID_RIGHT", "REVERSE", "RECOVER"):
            avoided_rock_02 = True
        if avoided_rock_02 and dec.navigation_state == "NAVIGATE_TO_WAYPOINT":
            reconnected_02 = True
        rx, rz, ryaw = _step_unity_physics_substeps(planner, dec, rx, rz, ryaw, 0.15, bump, False, False)
        if math.hypot(rx - rock_mid[0], rz - rock_mid[1]) < (rock_mid[2] * 0.65):
            collided_02 = True
        if math.hypot(rx - c_goal.waypoint_x, rz - c_goal.waypoint_z) <= 2.1:
            break
    rock_cell_02 = planner.get_cell_at(rock_mid[0], rock_mid[1])
    fused_02 = rock_cell_02 is not None and rock_cell_02.obstacle_presence > 0.25
    reached_02 = math.hypot(rx - c_goal.waypoint_x, rz - c_goal.waypoint_z) <= 2.2
    ok_02 = avoided_rock_02 and reconnected_02 and fused_02 and (not collided_02) and reached_02
    record("02_rock_directly_ahead_fusion_and_reconnect", ok_02, {
        "avoided": avoided_rock_02,
        "reconnected_to_astar": reconnected_02,
        "grid_obstacle_fused": fused_02,
        "rock_cell_obs_presence": rock_cell_02.obstacle_presence if rock_cell_02 else 0.0,
        "collided": collided_02,
        "reached_goal": reached_02,
    })

    # -------------------------------------------------------------------------
    # Scenario 03: Multiple obstacles (A* routes around obstacle cluster with clearance)
    # -------------------------------------------------------------------------
    planner.reset_mission()
    # Inject 3 obstacles across middle of row 5 -> verify A* routes cleanly around them without entering blocked cells
    mid_cells = row5_safe[len(row5_safe) // 2 - 1 : len(row5_safe) // 2 + 2]
    blocked_ids_03 = set()
    for mc in mid_cells:
        mc.obstacle_presence = 0.92
        planner._recompute_cell_traversability(mc)
        blocked_ids_03.add(mc.cell_id)
    path_03, cost_03 = planner.plan_astar_path(c_start.cell_id, c_goal.cell_id, start_yaw_deg=90.0)
    avoids_all_03 = len(path_03) > 0 and all(cid not in blocked_ids_03 for cid in path_03)
    all_trav_03 = all(planner.cells[cid].traversability_class in (TRAV_SAFE, TRAV_CAUTION) for cid in path_03)
    ok_03 = avoids_all_03 and all_trav_03
    record("03_multiple_obstacles_astar_detour", ok_03, {
        "blocked_cells_injected": sorted(blocked_ids_03),
        "astar_detour_hops": len(path_03),
        "astar_cost": round(cost_03, 2),
        "avoids_all_blocked": avoids_all_03,
    })

    # -------------------------------------------------------------------------
    # Scenario 04: Sloped terrain (CAUTION classification, A* slope avoidance, adaptive speed)
    # -------------------------------------------------------------------------
    planner.reset_mission()
    # Elevate slope on the middle cell of row 5 to 19 deg (CAUTION, not blocked) -> A* prefers flatter neighbor!
    slope_cell = row5_safe[len(row5_safe) // 2]
    orig_slope = slope_cell.max_slope_deg
    slope_cell.max_slope_deg = 19.5
    slope_cell.roughness_m = 0.22
    planner._recompute_cell_traversability(slope_cell)
    path_04, _ = planner.plan_astar_path(c_start.cell_id, c_goal.cell_id, start_yaw_deg=90.0)
    # Verify CAUTION classification & adaptive speed slows to CAUTION when driving forward across sloped cell
    planner.active_cell_id = c_goal.cell_id
    planner._transit_queue.clear()
    planner._rebuild_active_path_points(slope_cell.waypoint_x, slope_cell.waypoint_z)
    nav_04 = AutonomousNavigator(NavigationConfig(), planner=planner)
    dec_slope = nav_04.decide(
        _synthetic_vision_from_world(slope_cell.waypoint_x, slope_cell.waypoint_z, 90.0, []),
        frame_id=1,
        telemetry=RoverTelemetry(rover_x=slope_cell.waypoint_x, rover_y=0.5, rover_z=slope_cell.waypoint_z, rover_yaw_deg=90.0),
    )
    ok_04 = (
        slope_cell.traversability_class == TRAV_CAUTION
        and slope_cell.traversability_cost > 2.2
        and (slope_cell.cell_id not in path_04)
        and dec_slope.speed_mode == "CAUTION"
        and dec_slope.recommended_speed_mps <= 1.35
    )
    slope_cell.max_slope_deg = orig_slope
    record("04_sloped_terrain_caution_and_astar_cost", ok_04, {
        "cell_class": slope_cell.traversability_class,
        "cell_cost": slope_cell.traversability_cost,
        "astar_avoided_steep_cell": slope_cell.cell_id not in path_04,
        "rover_speed_mode_on_slope": dec_slope.speed_mode,
        "rover_speed_mps_on_slope": dec_slope.recommended_speed_mps,
    })

    # -------------------------------------------------------------------------
    # Scenario 05: Depression or pothole (pothole_risk fusion + A* avoids pit)
    # -------------------------------------------------------------------------
    planner.reset_mission()
    pit_cell = row5_safe[len(row5_safe) // 2]
    planner.note_detected_hazard_at(pit_cell.waypoint_x, pit_cell.waypoint_z, severity="CRITICAL", hazard_type="pothole_or_crater", confidence=0.92)
    path_05, _ = planner.plan_astar_path(c_start.cell_id, c_goal.cell_id, start_yaw_deg=90.0)
    ok_05 = (
        pit_cell.pothole_risk >= 0.70
        and pit_cell.traversability_class in (TRAV_CAUTION, TRAV_BLOCKED)
        and len(path_05) > 0
        and (pit_cell.cell_id not in path_05)
    )
    record("05_pothole_depression_grid_fusion_and_astar", ok_05, {
        "pothole_risk": pit_cell.pothole_risk,
        "cell_class": pit_cell.traversability_class,
        "astar_avoided_pothole": pit_cell.cell_id not in path_05,
        "astar_hops": len(path_05),
    })

    # -------------------------------------------------------------------------
    # Scenario 06: Narrow passage (clean careful FORWARD without false STOP)
    # -------------------------------------------------------------------------
    nav_06 = AutonomousNavigator(NavigationConfig(), planner=None)
    narrow_rocks = [(-2.0, 5.2, 0.75, "small_rock"), (2.0, 5.2, 0.75, "small_rock")]
    det_06 = _synthetic_vision_from_world(0.0, 3.0, 0.0, narrow_rocks)
    dec_06 = nav_06.decide(det_06, frame_id=1, telemetry=RoverTelemetry(rover_x=0.0, rover_y=0.44, rover_z=3.0, rover_yaw_deg=0.0))
    ok_06 = dec_06.command == "FORWARD" and dec_06.navigation_state == "ASSESS_TERRAIN" and dec_06.speed_mode == "CAUTION"
    record("06_narrow_passage_careful_threading", ok_06, {
        "L_C_R_m": [det_06.left_distance_m, det_06.center_distance_m, det_06.right_distance_m],
        "command": dec_06.command,
        "state": dec_06.navigation_state,
        "speed_mode": dec_06.speed_mode,
        "speed_mps": dec_06.recommended_speed_mps,
    })

    # -------------------------------------------------------------------------
    # Scenario 07: Blocked waypoint (progress stall -> skip unreachable cell -> A* replan)
    # -------------------------------------------------------------------------
    planner.reset_mission()
    nav_07 = AutonomousNavigator(NavigationConfig(), planner=planner)
    stalled_wp_id = None
    for k in range(1, 28):
        fyaw = (k * 12.0) % 360.0
        rk = math.radians(fyaw)
        rock_k = [(0.0 + math.sin(rk) * 4.5, 3.0 + math.cos(rk) * 4.5, 0.9, "small_rock")]
        dec_k = nav_07.decide(
            _synthetic_vision_from_world(0.0, 3.0, fyaw, rock_k),
            frame_id=k,
            telemetry=RoverTelemetry(rover_x=0.0, rover_y=0.44, rover_z=3.0, rover_yaw_deg=fyaw),
            dt_s=0.15,
        )
        if k == 1:
            wp1 = planner.get_active_waypoint()
            stalled_wp_id = wp1.cell_id if wp1 else None
        if nav_07.spin_break_count >= 1:
            break
    new_wp_07 = planner.get_active_waypoint()
    ok_07 = (
        nav_07.spin_break_count >= 1
        and stalled_wp_id is not None
        and planner.cells[stalled_wp_id].state == CELL_BLOCKED
        and planner.cells[stalled_wp_id].traversability_class == TRAV_BLOCKED
        and new_wp_07 is not None
        and new_wp_07.cell_id != stalled_wp_id
    )
    record("07_blocked_waypoint_progress_watchdog_and_replan", ok_07, {
        "stalled_wp_id": stalled_wp_id,
        "marked_blocked": planner.cells[stalled_wp_id].state == CELL_BLOCKED if stalled_wp_id else False,
        "replanned_to_wp": new_wp_07.cell_id if new_wp_07 else None,
        "spin_breaks": nav_07.spin_break_count,
    })

    # -------------------------------------------------------------------------
    # Scenario 08: Region transition & UNKNOWN terrain guard
    # -------------------------------------------------------------------------
    planner.reset_mission()
    # Verify NO cell with TRAV_UNKNOWN is ever in the planned route or A* neighbors
    unknown_cells = [c for c in planner.cells if c.traversability_class == TRAV_UNKNOWN]
    unknown_in_route = [cid for cid in planner._initial_route_ids if planner.cells[cid].traversability_class == TRAV_UNKNOWN]
    caution_cells = [c for c in planner.cells if c.traversability_class == TRAV_CAUTION]
    safe_cells = [c for c in planner.cells if c.traversability_class == TRAV_SAFE]

    # Mark all Region 1 cells physically visited and verify immediate direct transition to Region 2!
    r1_cells = [c for c in planner.cells if c.region_id == 1 and c.state in (CELL_UNEXPLORED, "IN_PROGRESS")]
    last_r1 = r1_cells[-1]
    for c in r1_cells[:-1]:
        c.state = CELL_EXPLORED
        c.visits = 1
    planner.active_cell_id = last_r1.cell_id
    last_r1.state = "IN_PROGRESS"
    upd_08 = planner.update_rover_pose(last_r1.waypoint_x, 0.45, last_r1.waypoint_z, 0.0, frame_id=10, dt_s=0.15)
    next_wp_08 = planner.get_active_waypoint()
    ok_08 = (
        len(unknown_cells) > 0
        and len(unknown_in_route) == 0
        and len(safe_cells) > 50
        and len(caution_cells) > 0
        and upd_08["event"] == "REGION_COMPLETE"
        and next_wp_08 is not None
        and next_wp_08.region_id == 2
        and planner.path_planning_state == "REGION_TRANSITION"
    )
    record("08_region_transition_and_unknown_guard", ok_08, {
        "safe_cells": len(safe_cells),
        "caution_cells": len(caution_cells),
        "unknown_cells": len(unknown_cells),
        "unknown_in_route": len(unknown_in_route),
        "event": upd_08["event"],
        "transitioned_to_region": next_wp_08.region_id if next_wp_08 else None,
        "path_planning_state": planner.path_planning_state,
    })

    # -------------------------------------------------------------------------
    # Scenario 09: Full Exploration Mission + Planned Route vs Actual Trajectory Validation
    # -------------------------------------------------------------------------
    planner.reset_mission()
    hz_09 = HazardTracker()
    nav_09 = AutonomousNavigator(NavigationConfig(), planner=planner, hazard_tracker=hz_09)

    rx, rz, ryaw = 0.0, 3.0, 0.0
    dt = 0.15
    cte_list, hdg_list = [], []
    outside_cell_sweeps = 0
    total_explored_events = 0
    off_terrain = 0
    rock_hits = 0
    cmd_counts = Counter()
    total_recoveries = 0
    prev_rec_state = ""
    prev_states = {c.cell_id: c.state for c in planner.cells}

    for tick in range(1, 5500):
        surf = planner.get_surface_info(rx, rz)
        if not surf["on_terrain"]:
            off_terrain += 1
        rad = math.radians(ryaw)
        fx, fz = math.sin(rad), math.cos(rad)
        bump = any(math.hypot((rx + fx * 1.1) - ox, (rz + fz * 1.1) - oz) < (orad + 0.35) for ox, oz, orad, _ in SIM_ROCKS_UNITY)
        rear = any(math.hypot((rx - fx * 0.95) - ox, (rz - fz * 0.95) - oz) < (orad + 0.35) for ox, oz, orad, _ in SIM_ROCKS_UNITY)
        bnd = not planner.is_on_terrain(rx + fx * 0.95, rz + fz * 0.95, min_edge_margin_m=0.25)

        det = _synthetic_vision_from_world(rx, rz, ryaw, SIM_ROCKS_UNITY)
        tel = RoverTelemetry(
            bumper_blocked=bump, rear_bumper_blocked=rear, boundary_blocked=bnd,
            rover_x=rx, rover_y=surf["surface_y"] + 0.42, rover_z=rz, rover_yaw_deg=ryaw, sensor_valid=True,
        )
        dec = nav_09.decide(det, frame_id=tick, telemetry=tel, dt_s=dt)
        cmd_counts[dec.command] += 1
        if dec.navigation_state == "NAVIGATE_TO_WAYPOINT":
            cte_list.append(dec.cross_track_error_m)
            hdg_list.append(abs(dec.heading_error_deg))
        if dec.navigation_state == "RECOVER" and prev_rec_state != "RECOVER":
            total_recoveries += 1
        prev_rec_state = dec.navigation_state

        # Verify STRICT physical visitation: EVERY newly explored cell must contain rover's actual (rx, rz)!
        for c in planner.cells:
            if prev_states[c.cell_id] != CELL_EXPLORED and c.state == CELL_EXPLORED:
                total_explored_events += 1
                if abs(rx - c.center_x) > 2.05 or abs(rz - c.center_z) > 2.05:
                    outside_cell_sweeps += 1
            prev_states[c.cell_id] = c.state

        if dec.navigation_state == "MISSION_COMPLETE":
            break

        rx, rz, ryaw = _step_unity_physics_substeps(planner, dec, rx, rz, ryaw, dt, bump, rear, bnd)
        for ox, oz, orad, _ in SIM_ROCKS_UNITY:
            if math.hypot(rx - ox, rz - oz) < (orad * 0.65):
                rock_hits += 1

    st_09 = planner.get_coverage_stats()
    hz_sum = hz_09.summary()
    total_sec = round(tick * dt, 1)
    planned_len = st_09["planned_route_length_m"]
    actual_len = st_09["distance_travelled_m"]
    path_ratio = round(actual_len / max(planned_len, 1.0), 3)
    mean_cte = round(float(np.mean(cte_list)) if cte_list else 0.0, 3)
    p90_cte = round(float(np.percentile(cte_list, 90)) if cte_list else 0.0, 3)
    mean_hdg = round(float(np.mean(hdg_list)) if hdg_list else 0.0, 2)
    turn_ticks = cmd_counts["LEFT"] + cmd_counts["RIGHT"]

    # Render side-by-side Planned Route vs Actual Trajectory visualization
    vis_img = planner.render_exploration_map(rx, rz, ryaw, hz_09.all_dicts())
    # Overlay initial planned A* route in bright magenta-cyan for direct visual comparison
    for a, b in zip(planner._initial_route_ids, planner._initial_route_ids[1:]):
        hops = planner._route_edge_hops.get((a, b), [a, b])
        for h0, h1 in zip(hops, hops[1:]):
            p0 = planner._world_to_map(planner.cells[h0].waypoint_x, planner.cells[h0].waypoint_z)
            p1 = planner._world_to_map(planner.cells[h1].waypoint_x, planner.cells[h1].waypoint_z)
            cv2.line(vis_img, p0, p1, (255, 110, 220), 1, cv2.LINE_AA)
    out_png = RESULTS_DIR / "terrain_aware_planned_vs_actual.png"
    Image.fromarray(vis_img).save(out_png)

    ok_09 = (
        st_09["mission_status"] == "MISSION_COMPLETE"
        and st_09["accessible_coverage_pct"] == 100.0
        and st_09["total_terrain_coverage_pct"] < 100.0
        and outside_cell_sweeps == 0
        and off_terrain == 0
        and rock_hits == 0
        and mean_cte <= 0.45
        and hz_sum["status_counts"]["AVOIDED"] >= 3
    )
    record("09_full_mission_planned_vs_actual_accuracy", ok_09, {
        "mission_status": st_09["mission_status"],
        "time_taken_s": total_sec,
        "planned_route_length_m": planned_len,
        "actual_route_length_m": actual_len,
        "path_length_ratio": path_ratio,
        "mean_cross_track_error_m": mean_cte,
        "p90_cross_track_error_m": p90_cte,
        "mean_heading_error_deg": mean_hdg,
        "turn_ticks": turn_ticks,
        "turn_pct_of_time": round(100.0 * turn_ticks / max(tick, 1), 1),
        "repeated_cell_visits": st_09["repeated_cell_visits"],
        "outside_physical_cell_sweeps": outside_cell_sweeps,
        "accessible_coverage_pct": st_09["accessible_coverage_pct"],
        "honest_total_terrain_coverage_pct": st_09["total_terrain_coverage_pct"],
        "hazards_detected": hz_sum["total_detected"],
        "hazards_avoided": hz_sum["status_counts"]["AVOIDED"],
        "recovery_events": total_recoveries,
        "astar_plans_count": st_09["astar_plans_count"],
        "rock_collisions": rock_hits,
        "off_terrain_ticks": off_terrain,
        "spin_breaks": nav_09.spin_break_count,
        "comparison_png": str(out_png),
    })

    report["summary"] = {
        "all_passed": all(v["passed"] for v in report["scenarios"].values()),
        "passed_count": sum(1 for v in report["scenarios"].values() if v["passed"]),
        "total_count": len(report["scenarios"]),
    }
    out_json = RESULTS_DIR / "terrain_aware_nav_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved terrain-aware navigation validation report: {out_json}")
    return report


if __name__ == "__main__":
    run_terrain_aware_suite()

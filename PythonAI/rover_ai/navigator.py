"""
rover_ai/navigator.py
=====================
Full Lunar Surface Autonomous Exploration, Systematic Coverage & Intelligent
Obstacle Avoidance 14-State Controller.

14 Explicit Navigation States:
    1.  EXPLORE                    - Open lunar exploration when no active waypoint grid is attached
    2.  NAVIGATE_TO_WAYPOINT       - Systematic waypoint-guided coverage along serpentine terrain route
    3.  ASSESS_TERRAIN             - Cautious approach / narrow-passage evaluation while advancing
    4.  OBSTACLE_DETECTED          - Confirmed hazard (rock, boulder, pothole, steep/uneven, bumper)
    5.  EVALUATE_ALTERNATIVE_PATHS - Multi-sector L/C/R + boundary + memory path evaluation
    6.  AVOID_LEFT                 - Committed bounded left avoidance maneuver (LEFT)
    7.  AVOID_RIGHT                - Committed bounded right avoidance maneuver (RIGHT)
    8.  REVERSE                    - Controlled reverse escape from close obstacle / dead end / edge
    9.  RECOVER                    - Multi-stage alternate-direction recovery pivot
    10. RESUME_EXPLORATION         - Post-avoidance forward clearance verification before rejoining route
    11. NEXT_WAYPOINT              - Waypoint reached/replanned transition onto next serpentine cell
    12. REGION_COMPLETE            - All accessible cells in current terrain region completed
    13. MISSION_COMPLETE           - All safely accessible reconstructed terrain cells explored
    14. SAFE_STOP                  - Genuine safety stop (boxed in after recovery cycles or sensor/comm failure)

Commands:
    FORWARD | LEFT | RIGHT | REVERSE | STOP
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rover_ai.hazard_tracker import COORDINATE_FRAME_LABEL, rover_local_to_unity_world
from rover_ai.obstacle_detector import ObstacleDetectionResult

if TYPE_CHECKING:
    from rover_ai.coverage_planner import TerrainCoveragePlanner
    from rover_ai.hazard_tracker import HazardTracker

VALID_COMMANDS = ("FORWARD", "LEFT", "RIGHT", "REVERSE", "STOP")

NAVIGATION_STATES = (
    "EXPLORE",
    "NAVIGATE_TO_WAYPOINT",
    "ASSESS_TERRAIN",
    "OBSTACLE_DETECTED",
    "EVALUATE_ALTERNATIVE_PATHS",
    "AVOID_LEFT",
    "AVOID_RIGHT",
    "REVERSE",
    "RECOVER",
    "RESUME_EXPLORATION",
    "NEXT_WAYPOINT",
    "REGION_COMPLETE",
    "MISSION_COMPLETE",
    "SAFE_STOP",
)


@dataclass
class NavigationConfig:
    # Clearance thresholds (metres)
    critical_distance_m: float = 2.35
    avoid_distance_m: float = 5.0
    approach_distance_m: float = 7.5
    safe_turn_clearance_m: float = 3.0
    side_proactive_distance_m: float = 3.1
    narrow_passage_center_m: float = 6.5
    hysteresis_clear_margin_m: float = 0.85

    # Obstacle coverage & slope limits
    max_center_obstacle_ratio: float = 0.08
    max_side_obstacle_ratio: float = 0.18
    max_steep_ratio: float = 0.35
    min_side_safety_score: float = 0.34
    direction_switch_margin: float = 0.14

    # Waypoint steering thresholds (degrees)
    waypoint_align_enter_deg: float = 40.0     # smooth arc steering handles 0..40 deg while driving FORWARD at full adaptive speed
    waypoint_align_exit_deg: float = 14.0      # hysteresis exit back into smooth arc FORWARD once aligned within 14 deg
    pivot_turn_angle_deg: float = 70.0         # crisp zero-overshoot pivot for sharp row-end turns (>= 70 deg) or near outer terrain edge

    # Terrain-adaptive speed profile (m/s, realistic & physically safe lunar rover speeds)
    speed_flat_fast_mps: float = 2.45          # safe flat open terrain (slope <= 9 deg, C >= 8 m)
    speed_normal_mps: float = 1.95             # standard open terrain
    speed_caution_mps: float = 1.25            # uneven/sloped terrain, close approach, or narrow passage
    speed_turn_arc_mps: float = 1.10           # tight-radius interior curving turn (40..70 deg heading error)
    speed_avoid_mps: float = 1.05              # active rock/pothole avoidance turn
    speed_reverse_mps: float = 1.10            # controlled reverse escape

    # Timed maneuver & bounded recovery parameters (AI ticks @ ~6.6 Hz live / 4.5 Hz nominal)
    min_turn_frames: int = 2
    max_turn_frames: int = 6
    reverse_frames: int = 4
    boundary_reverse_frames: int = 2
    recover_turn_frames: int = 4
    resume_verify_frames: int = 2
    waypoint_bypass_forward_frames: int = 3    # hold brief forward clearance past bypassed rock before re-aiming at WP
    max_recovery_cycles: int = 3
    stop_reassess_frames: int = 4
    failed_direction_ttl: int = 12
    stuck_position_eps_m: float = 0.08
    stuck_window_frames: int = 6
    blocked_zone_radius_m: float = 2.2
    # Progress-based anti-spin watchdog
    progress_timeout_s: float = 10.0           # max time without measurable progress before breaking cycle
    progress_min_step_m: float = 0.45          # net displacement or waypoint reduction resetting progress timer
    spin_window_frames: int = 16               # rolling pose window to detect spinning in place
    spin_min_yaw_deg: float = 115.0            # cumulative heading rotation with <0.55m motion = spin cycle
    nominal_tick_sec: float = 0.16             # nominal AI tick interval (~6.25 Hz)


@dataclass
class RoverTelemetry:
    bumper_blocked: bool = False
    rear_bumper_blocked: bool = False
    boundary_blocked: bool = False
    rover_x: float | None = None
    rover_y: float | None = None
    rover_z: float | None = None
    rover_yaw_deg: float | None = None
    sensor_valid: bool = True
    rover_speed_mps: float | None = None
    is_colliding: bool = False
    bumper_distance_m: float | None = None
    collision_object: str = ""


@dataclass
class SafeStoppingBreakdown:
    total_m: float
    reaction_m: float
    braking_m: float
    safety_margin_m: float
    effective_decel_mps2: float
    speed_mps: float
    slope_deg: float


def compute_safe_stopping_distance(
    speed_mps: float,
    slope_deg: float = 0.0,
    obstacle_type: str = "none",
    has_uncertainty_hazard: bool = False,
    reaction_time_s: float = 0.35,
    nominal_decel_mps2: float = 3.6,
    rover_half_length_m: float = 0.95,
    min_stopping_distance_m: float = 2.05,
) -> SafeStoppingBreakdown:
    """Physics-based dynamic safe stopping distance under lunar gravity (1.62 m/s^2):

        Stopping distance = reaction distance + braking distance + safety margin

    Adapts to current rover speed, terrain slope, surface/depth uncertainty,
    obstacle size/class, and rover half-length.
    """
    v = max(0.0, float(speed_mps))
    slope = max(0.0, min(35.0, float(slope_deg)))
    slope_rad = math.radians(slope)

    # Lunar gravity (1.62 m/s^2) reduces effective braking deceleration on slopes
    a_eff = max(1.2, nominal_decel_mps2 * math.cos(slope_rad) - 1.62 * math.sin(slope_rad))
    d_react = v * reaction_time_s
    d_brake = (v * v) / (2.0 * a_eff)

    if obstacle_type in ("large_rock_or_boulder", "pothole_or_crater"):
        size_pad = 0.50
    elif obstacle_type in ("small_rock", "steep_terrain", "uneven_terrain"):
        size_pad = 0.25
    else:
        size_pad = 0.15

    uncertainty_pad = 0.45 + (0.20 if has_uncertainty_hazard else 0.0)
    slope_pad = 0.02 * slope
    d_margin = rover_half_length_m + uncertainty_pad + size_pad + slope_pad
    total = max(min_stopping_distance_m, d_react + d_brake + d_margin)

    return SafeStoppingBreakdown(
        total_m=round(total, 2),
        reaction_m=round(d_react, 2),
        braking_m=round(d_brake, 2),
        safety_margin_m=round(d_margin, 2),
        effective_decel_mps2=round(a_eff, 2),
        speed_mps=round(v, 2),
        slope_deg=round(slope, 1),
    )


@dataclass
class NavigationDecision:
    command: str
    navigation_state: str
    reason: str
    center_blocked: bool
    emergency_stop: bool
    pivot_in_place: bool
    turn_hold_remaining: int
    dominant_obstacle_type: str
    recovery_status: str
    recovery_attempts: int
    avoidance_maneuvers: int
    sector_scores: dict[str, float]
    sector_distances_m: dict[str, float]
    recommended_speed_mps: float = 1.6
    steer_ratio: float = 0.0
    speed_mode: str = "NORMAL"
    lookahead_x: float | None = None
    lookahead_z: float | None = None
    heading_error_deg: float = 0.0
    cross_track_error_m: float = 0.0
    path_planning_state: str = "ASTAR_READY"
    time_since_last_progress_s: float = 0.0
    last_turn_or_stop_reason: str = "None"
    spin_break_count: int = 0
    safe_stopping_distance_m: float = 2.05
    selected_avoidance_direction: str = "NONE"
    nearest_obstacle_rover_xyz: list[float] | None = None
    nearest_obstacle_world_xyz: list[float] | None = None
    obstacle_coordinate_frame: str = COORDINATE_FRAME_LABEL
    state_trace: list[str] = field(default_factory=list)


def _wrap_angle_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class AutonomousNavigator:
    """14-state continuous exploration, terrain coverage, obstacle avoidance & recovery controller."""

    def __init__(
        self,
        config: NavigationConfig = NavigationConfig(),
        log_path: Path | None = None,
        planner: TerrainCoveragePlanner | None = None,
        hazard_tracker: HazardTracker | None = None,
    ) -> None:
        self.cfg = config
        self.log_path = Path(log_path) if log_path is not None else None
        self.planner = planner
        self.hazard_tracker = hazard_tracker
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.reset(reset_mission=False)

    def reset(self, reset_mission: bool = True) -> None:
        self.state: str = "NAVIGATE_TO_WAYPOINT" if self.planner is not None else "EXPLORE"
        self.last_command: str = "STOP"
        self.active_turn: str | None = None
        self.turn_elapsed_frames: int = 0
        self.reverse_remaining: int = 0
        self.recover_turn_remaining: int = 0
        self.recover_direction: str | None = None
        self.resume_remaining: int = 0
        self.stop_reassess_remaining: int = 0
        self.recovery_attempts: int = 0
        self.avoidance_maneuvers: int = 0
        self.decision_count: int = 0
        self.explore_streak: int = 0
        self.last_turn_preference: str = "LEFT"
        self._aligning_direction: str | None = None
        self._boundary_turn_dir: str | None = None
        self._mission_exported: bool = False

        # Progress-based anti-spin diagnostics
        self.time_since_last_progress_s: float = 0.0
        self.last_turn_or_stop_reason: str = "Initialized"
        self.spin_break_count: int = 0
        self._last_tick_mono: float | None = None
        self._progress_anchor_xz: tuple[float, float] | None = None
        self._progress_best_wp_dist: float = 1e9
        self._progress_wp_id: int | None = None
        self._spin_pose_window: deque[tuple[float, float, float]] = deque(maxlen=self.cfg.spin_window_frames)
        self._recent_cmds: deque[str] = deque(maxlen=8)
        self._anti_spin_cooldown: int = 0

        self.failed_directions: dict[str, int] = {"LEFT": 0, "RIGHT": 0}
        self.blocked_zones: deque[tuple[float, float]] = deque(maxlen=16)
        self.pose_history: deque[tuple[float, float, float | None]] = deque(maxlen=self.cfg.stuck_window_frames)
        self._stuck_cmd_track: str = "STOP"
        self._last_recommended_speed_mps: float = 0.0
        self._last_stop_breakdown: SafeStoppingBreakdown = compute_safe_stopping_distance(0.0)

        if reset_mission:
            if self.planner is not None:
                self.planner.reset_mission()
            if self.hazard_tracker is not None:
                self.hazard_tracker.reset()

    def _update_progress_and_spin_monitor(self, tel: RoverTelemetry, dt_s: float | None = None) -> tuple[bool, bool, str]:
        """Track measurable forward progress, repeated heading cycles (spinning in place),
        and LEFT<->RIGHT alternation. Returns (spin_or_timeout, oscillation_detected, detail)."""
        if dt_s is not None and dt_s > 0.0:
            dt = float(dt_s)
        else:
            now = time.monotonic()
            if self._last_tick_mono is None:
                dt = self.cfg.nominal_tick_sec
            else:
                wall_dt = now - self._last_tick_mono
                dt = min(max(wall_dt, self.cfg.nominal_tick_sec), 1.5)
            self._last_tick_mono = now

        if self._anti_spin_cooldown > 0:
            self._anti_spin_cooldown -= 1

        made_progress = False
        if tel.rover_x is not None and tel.rover_z is not None:
            rx, rz = float(tel.rover_x), float(tel.rover_z)
            ryaw = 0.0 if tel.rover_yaw_deg is None else float(tel.rover_yaw_deg)
            self._spin_pose_window.append((rx, rz, ryaw))

            if self._progress_anchor_xz is None:
                self._progress_anchor_xz = (rx, rz)
            elif math.hypot(rx - self._progress_anchor_xz[0], rz - self._progress_anchor_xz[1]) >= self.cfg.progress_min_step_m:
                self._progress_anchor_xz = (rx, rz)
                made_progress = True

            if self.planner is not None:
                wp = self.planner.get_active_waypoint()
                if wp is not None:
                    d_wp = math.hypot(wp.waypoint_x - rx, wp.waypoint_z - rz)
                    if wp.cell_id != self._progress_wp_id:
                        self._progress_wp_id = wp.cell_id
                        self._progress_best_wp_dist = d_wp
                        made_progress = True
                    elif d_wp + 0.35 <= self._progress_best_wp_dist:
                        self._progress_best_wp_dist = d_wp
                        made_progress = True
        elif self.last_command == "FORWARD":
            made_progress = True

        if made_progress or self.state == "MISSION_COMPLETE":
            self.time_since_last_progress_s = 0.0
        else:
            self.time_since_last_progress_s = round(self.time_since_last_progress_s + dt, 2)

        # Check LEFT<->RIGHT ping-pong alternation over recent commands
        osc_detected = False
        if len(self._recent_cmds) >= 4:
            tail4 = list(self._recent_cmds)[-4:]
            if tail4 in (["LEFT", "RIGHT", "LEFT", "RIGHT"], ["RIGHT", "LEFT", "RIGHT", "LEFT"]):
                osc_detected = True

        # Check repeated position + heading rotation cycle (spinning in same spot)
        spin_detected = False
        spin_detail = ""
        if self._anti_spin_cooldown == 0 and len(self._spin_pose_window) >= max(12, self.cfg.spin_window_frames - 2):
            xs = [p[0] for p in self._spin_pose_window]
            zs = [p[1] for p in self._spin_pose_window]
            spread_m = math.hypot(max(xs) - min(xs), max(zs) - min(zs))
            cum_yaw = 0.0
            signed_yaw = 0.0
            pts = list(self._spin_pose_window)
            for k in range(1, len(pts)):
                dy = _wrap_angle_deg(pts[k][2] - pts[k - 1][2])
                cum_yaw += abs(dy)
                signed_yaw += dy
            net_yaw = abs(signed_yaw)

            # Allow a clean, monotonic single-direction waypoint alignment or boundary U-turn (<= 205 deg)
            # at serpentine row ends without false-positive spin breaks.
            wp_err_now, _ = self._waypoint_heading_error(tel)
            clean_wp_uturn = (
                self.state == "NAVIGATE_TO_WAYPOINT"
                and (
                    (self._aligning_direction is not None and wp_err_now is not None and abs(wp_err_now) > self.cfg.waypoint_align_exit_deg)
                    or (self._boundary_turn_dir is not None)
                )
                and (cum_yaw - net_yaw) < 25.0
                and cum_yaw < 205.0
            )
            if spread_m < 0.55 and cum_yaw >= self.cfg.spin_min_yaw_deg and not clean_wp_uturn:
                spin_detected = True
                spin_detail = f"Spin cycle detected (spread={spread_m:.2f}m, rot={cum_yaw:.0f}deg, net={net_yaw:.0f}deg)"

        if self._anti_spin_cooldown == 0 and self.time_since_last_progress_s >= self.cfg.progress_timeout_s:
            spin_detected = True
            spin_detail = spin_detail or f"No progress for {self.time_since_last_progress_s:.1f}s"

        return spin_detected, osc_detected, spin_detail

    def _decay_memory(self) -> None:
        for d in ("LEFT", "RIGHT"):
            if self.failed_directions[d] > 0:
                self.failed_directions[d] -= 1

    def _mark_failed_direction(self, direction: str) -> None:
        if direction in ("LEFT", "RIGHT"):
            self.failed_directions[direction] = self.cfg.failed_direction_ttl

    def _record_blocked_zone(self, tel: RoverTelemetry) -> None:
        if tel.rover_x is not None and tel.rover_z is not None:
            pos = (float(tel.rover_x), float(tel.rover_z))
            if not any(math.hypot(pos[0] - bx, pos[1] - bz) < 1.0 for bx, bz in self.blocked_zones):
                self.blocked_zones.append(pos)

    def _check_stuck(self, tel: RoverTelemetry) -> bool:
        if tel.rover_x is None or tel.rover_z is None:
            return False
        if self.last_command not in ("FORWARD", "LEFT", "RIGHT"):
            self.pose_history.clear()
            self._stuck_cmd_track = self.last_command
            return False
        if self.last_command != self._stuck_cmd_track:
            self.pose_history.clear()
            self._stuck_cmd_track = self.last_command
        self.pose_history.append((float(tel.rover_x), float(tel.rover_z), tel.rover_yaw_deg))
        if len(self.pose_history) < self.cfg.stuck_window_frames:
            return False
        x0, z0, y0 = self.pose_history[0]
        x1, z1, y1 = self.pose_history[-1]
        moved = math.hypot(x1 - x0, z1 - z0)
        if self.last_command == "FORWARD":
            return moved < self.cfg.stuck_position_eps_m
        if y0 is None or y1 is None:
            return False
        dyaw = abs(_wrap_angle_deg(y1 - y0))
        return moved < self.cfg.stuck_position_eps_m and dyaw < 4.0

    def _blocked_zone_penalty(self, direction: str, tel: RoverTelemetry) -> float:
        if tel.rover_x is None or tel.rover_z is None or tel.rover_yaw_deg is None or not self.blocked_zones:
            return 0.0
        yaw_rad = math.radians(tel.rover_yaw_deg + (-45.0 if direction == "LEFT" else 45.0))
        probe_x = tel.rover_x + math.sin(yaw_rad) * 2.5
        probe_z = tel.rover_z + math.cos(yaw_rad) * 2.5
        for bx, bz in self.blocked_zones:
            if math.hypot(probe_x - bx, probe_z - bz) < self.cfg.blocked_zone_radius_m:
                return 0.18
        return 0.0

    def _boundary_direction_penalty(self, direction: str, tel: RoverTelemetry) -> float:
        """Strongly penalize turning toward an off-terrain boundary drop-off."""
        if self.planner is None or tel.rover_x is None or tel.rover_z is None or tel.rover_yaw_deg is None:
            return 0.0
        delta = -45.0 if direction == "LEFT" else 45.0
        rad = math.radians(tel.rover_yaw_deg + delta)
        px = tel.rover_x + math.sin(rad) * 2.2
        pz = tel.rover_z + math.cos(rad) * 2.2
        if not self.planner.is_on_terrain(px, pz, min_edge_margin_m=0.55):
            return 0.45
        return 0.0

    def _waypoint_heading_error(self, tel: RoverTelemetry) -> tuple[float | None, float | None]:
        """Return (signed_angle_err_deg, distance_m) to active waypoint, or (None, None)."""
        if self.planner is None or tel.rover_x is None or tel.rover_z is None or tel.rover_yaw_deg is None:
            return None, None
        wp = self.planner.get_active_waypoint()
        if wp is None:
            return None, None
        dx = wp.waypoint_x - float(tel.rover_x)
        dz = wp.waypoint_z - float(tel.rover_z)
        dist = math.hypot(dx, dz)
        target_yaw = math.degrees(math.atan2(dx, dz))
        err = _wrap_angle_deg(target_yaw - float(tel.rover_yaw_deg))
        return err, dist

    def _select_best_turn_direction(
        self,
        det: ObstacleDetectionResult,
        tel: RoverTelemetry,
        l_safe: bool,
        r_safe: bool,
        force_alternate: bool = False,
    ) -> tuple[str | None, float, float]:
        l_pen = (
            (0.35 if self.failed_directions["LEFT"] > 0 else 0.0)
            + self._blocked_zone_penalty("LEFT", tel)
            + self._boundary_direction_penalty("LEFT", tel)
        )
        r_pen = (
            (0.35 if self.failed_directions["RIGHT"] > 0 else 0.0)
            + self._blocked_zone_penalty("RIGHT", tel)
            + self._boundary_direction_penalty("RIGHT", tel)
        )
        if det.left_hazard_type in ("pothole_or_crater", "steep_terrain"):
            l_pen += 0.12
        if det.right_hazard_type in ("pothole_or_crater", "steep_terrain"):
            r_pen += 0.12

        # Gentle waypoint bearing bias so avoidance stays aligned with exploration route when both sides safe
        wp_err, _ = self._waypoint_heading_error(tel)
        l_bias = 0.07 if (wp_err is not None and wp_err < -12.0) else 0.0
        r_bias = 0.07 if (wp_err is not None and wp_err > 12.0) else 0.0

        l_adj = det.left_safety_score - l_pen + l_bias
        r_adj = det.right_safety_score - r_pen + r_bias

        if force_alternate:
            # If right next to terrain edge, prioritize turning back onto reconstructed terrain first
            if self.planner is not None and tel.rover_x is not None and tel.rover_z is not None and tel.rover_yaw_deg is not None:
                if tel.boundary_blocked or self.planner.is_approaching_boundary(tel.rover_x, tel.rover_z, tel.rover_yaw_deg):
                    inward = self.planner.best_inward_turn_direction(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
                    return inward, l_adj, r_adj
            if self.failed_directions["LEFT"] > 0 and self.failed_directions["RIGHT"] == 0:
                return "RIGHT", l_adj, r_adj
            if self.failed_directions["RIGHT"] > 0 and self.failed_directions["LEFT"] == 0:
                return "LEFT", l_adj, r_adj
            if abs(l_adj - r_adj) < 0.08:
                alt = "RIGHT" if self.last_turn_preference == "LEFT" else "LEFT"
                return alt, l_adj, r_adj
            return ("LEFT" if l_adj >= r_adj else "RIGHT"), l_adj, r_adj

        if l_safe and r_safe:
            if abs(l_adj - r_adj) < 0.03:
                return self.last_turn_preference, l_adj, r_adj
            return ("LEFT" if l_adj > r_adj else "RIGHT"), l_adj, r_adj
        if l_safe:
            return "LEFT", l_adj, r_adj
        if r_safe:
            return "RIGHT", l_adj, r_adj
        return None, l_adj, r_adj

    def _start_reverse(
        self,
        reason_prefix: str,
        trace: list[str],
        tel: RoverTelemetry,
        frames: int | None = None,
    ) -> tuple[str, str, str]:
        self._record_blocked_zone(tel)
        self.state = "REVERSE"
        trace.append("REVERSE")
        n_frames = frames if frames is not None else self.cfg.reverse_frames
        self.reverse_remaining = max(0, n_frames - 1)
        self.active_turn = None
        self.turn_elapsed_frames = 0
        self._aligning_direction = None
        self.avoidance_maneuvers += 1
        self.recovery_attempts += 1
        status = f"REVERSING (1/{n_frames}, cycle {self.recovery_attempts}/{self.cfg.max_recovery_cycles})"
        return "REVERSE", f"{reason_prefix} -> Controlled REVERSE ({n_frames} ticks).", status

    def _maybe_replan_stalled_waypoint(self, tel: RoverTelemetry, trace: list[str], failure_reason: str | None = None) -> str:
        if self.planner is None or tel.rover_x is None or tel.rover_z is None:
            return "CONTINUE_CURRENT"
        if failure_reason is not None:
            ev = self.planner.register_waypoint_obstacle_failure(tel.rover_x, tel.rover_z, failure_reason)
        else:
            ev = self.planner.check_waypoint_stall_and_replan(tel.rover_x, tel.rover_z)
        if ev == "NEXT_WAYPOINT":
            trace.append("NEXT_WAYPOINT")
        elif ev == "MISSION_COMPLETE":
            trace.append("MISSION_COMPLETE")
        return ev

    def _handle_mission_complete(
        self,
        det: ObstacleDetectionResult,
        trace: list[str],
        frame_id: int,
        timestamp: str | None,
    ) -> NavigationDecision:
        self.state = "MISSION_COMPLETE"
        if trace[-1] != "MISSION_COMPLETE":
            trace.append("MISSION_COMPLETE")
        if self.planner is not None and not self._mission_exported:
            hz_list = self.hazard_tracker.all_dicts() if self.hazard_tracker is not None else []
            self.planner.export_mission_reports(
                hz_list,
                extra_summary={
                    "avoidance_maneuvers": self.avoidance_maneuvers,
                    "decisions_total": self.decision_count,
                },
            )
            self._mission_exported = True
        stats = self.planner.get_coverage_stats() if self.planner is not None else {}
        acc = stats.get("accessible_coverage_pct", 100.0)
        tot = stats.get("total_terrain_coverage_pct", 100.0)
        blk = stats.get("blocked_cells", 0)
        return self._finalize(
            det,
            "STOP",
            f"MISSION COMPLETE: All safely accessible terrain explored (Accessible={acc:.1f}%, Total Terrain={tot:.1f}%, Blocked={blk} cells).",
            False,
            False,
            "MISSION COMPLETE",
            trace,
            frame_id,
            timestamp,
        )

    def decide(
        self,
        det: ObstacleDetectionResult,
        frame_id: int = 0,
        timestamp: str | None = None,
        telemetry: RoverTelemetry | None = None,
        dt_s: float | None = None,
    ) -> NavigationDecision:
        cfg = self.cfg
        tel = telemetry or RoverTelemetry()
        self.decision_count += 1
        self._decay_memory()
        trace: list[str] = [self.state]

        # 0. Sensor validity safety guard -> SAFE_STOP
        if not tel.sensor_valid or det.valid_ground_ratio < 0.02:
            self.state = "SAFE_STOP"
            trace.append("SAFE_STOP")
            return self._finalize(
                det, "STOP", "SAFE_STOP: Invalid or empty visual sensor input.",
                True, True, "SENSOR INVALID - SAFE STOP", trace, frame_id, timestamp,
            )

        # 1. Update terrain coverage planner & check mission/region/waypoint progress
        if self.planner is not None:
            if self.planner.mission_status == "MISSION_COMPLETE":
                return self._handle_mission_complete(det, trace, frame_id, timestamp)
            if tel.rover_x is not None and tel.rover_z is not None:
                upd = self.planner.update_rover_pose(
                    tel.rover_x,
                    0.44 if tel.rover_y is None else tel.rover_y,
                    tel.rover_z,
                    0.0 if tel.rover_yaw_deg is None else tel.rover_yaw_deg,
                    frame_id=frame_id,
                    nav_state=self.state,
                    command=self.last_command,
                    timestamp=timestamp,
                    dt_s=dt_s,
                )
                ev = upd["event"]
                if ev == "MISSION_COMPLETE":
                    return self._handle_mission_complete(det, trace, frame_id, timestamp)
                if ev == "REGION_COMPLETE":
                    trace.append("REGION_COMPLETE")
                    trace.append("NEXT_WAYPOINT")
                elif ev == "NEXT_WAYPOINT":
                    trace.append("NEXT_WAYPOINT")

                # Check if current waypoint has stalled across too many ticks -> replan!
                stall_ev = self._maybe_replan_stalled_waypoint(tel, trace, failure_reason=None)
                if stall_ev == "MISSION_COMPLETE":
                    return self._handle_mission_complete(det, trace, frame_id, timestamp)

        # 2. Extract perception metrics & compute physics-based dynamic safe stopping distance
        c_dist = det.center_distance_m
        l_dist = det.left_distance_m
        r_dist = det.right_distance_m
        obs_type = det.dominant_obstacle_type

        # Fuse physical Unity bumper/collision telemetry so rocks below camera FOV can never be driven into
        bumper_phys_blocked = bool(tel.bumper_blocked or tel.is_colliding)
        if tel.bumper_distance_m is not None and 0.0 <= tel.bumper_distance_m < 1.35:
            c_dist = min(c_dist, round(tel.bumper_distance_m + 0.96, 2))
            if tel.bumper_distance_m <= 0.90:
                bumper_phys_blocked = True

        # Estimate local slope & current speed for physics-based dynamic stopping distance
        local_slope_deg = min(30.0, det.steep_terrain_ratio * 25.0)
        if (
            self.planner is not None
            and tel.rover_x is not None
            and tel.rover_z is not None
            and tel.rover_yaw_deg is not None
        ):
            td_now = self.planner.get_local_terrain_difficulty(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            local_slope_deg = max(local_slope_deg, float(td_now["max_slope_deg"]))

        eff_speed_mps = (
            abs(float(tel.rover_speed_mps))
            if tel.rover_speed_mps is not None
            else min(self._last_recommended_speed_mps, 1.50)
        )
        stop_info = compute_safe_stopping_distance(
            speed_mps=eff_speed_mps,
            slope_deg=local_slope_deg,
            obstacle_type=obs_type,
            has_uncertainty_hazard=(det.pothole_detected or det.steep_terrain_ratio > 0.12),
        )
        self._last_stop_breakdown = stop_info

        dyn_critical = max(cfg.critical_distance_m, stop_info.total_m)
        dyn_avoid = max(cfg.avoid_distance_m, stop_info.total_m + 1.15)
        dyn_approach = max(cfg.approach_distance_m, dyn_avoid + 2.25)

        c_critical = (c_dist <= dyn_critical) or bumper_phys_blocked
        c_pothole = det.center_hazard_type == "pothole_or_crater" and c_dist < dyn_avoid + 1.0
        c_uneven = det.center_hazard_type == "uneven_terrain" and c_dist < dyn_avoid - 0.5
        c_blocked = (
            c_critical
            or c_pothole
            or c_uneven
            or c_dist < dyn_avoid
            or (det.has_large_center_obstacle and c_dist < dyn_avoid + 0.45)
            or det.center_obstacle_ratio > cfg.max_center_obstacle_ratio
            or det.steep_terrain_ratio > cfg.max_steep_ratio
        )
        c_clear_hyst = (
            (not bumper_phys_blocked)
            and (not tel.boundary_blocked)
            and (c_dist >= dyn_avoid + cfg.hysteresis_clear_margin_m)
            and (det.center_obstacle_ratio <= cfg.max_center_obstacle_ratio * 0.75)
            and (det.steep_terrain_ratio <= cfg.max_steep_ratio * 0.85)
            and (det.center_hazard_type != "pothole_or_crater" or c_dist >= dyn_avoid + 1.5)
        )

        l_safe = (
            (l_dist >= cfg.safe_turn_clearance_m)
            and (det.left_obstacle_ratio <= cfg.max_side_obstacle_ratio)
            and (det.left_safety_score >= cfg.min_side_safety_score)
            and (det.left_hazard_type != "pothole_or_crater" or l_dist >= dyn_avoid)
        )
        r_safe = (
            (r_dist >= cfg.safe_turn_clearance_m)
            and (det.right_obstacle_ratio <= cfg.max_side_obstacle_ratio)
            and (det.right_safety_score >= cfg.min_side_safety_score)
            and (det.right_hazard_type != "pothole_or_crater" or r_dist >= dyn_avoid)
        )

        # 3. Progress-based anti-spin & oscillation watchdog (never spin endlessly in one spot!)
        spin_or_timeout, osc_detected, spin_detail = self._update_progress_and_spin_monitor(tel, dt_s=dt_s)
        if osc_detected and self.state not in ("REVERSE", "MISSION_COMPLETE", "SAFE_STOP"):
            # Break LEFT<->RIGHT alternation immediately by committing to the safer / waypoint side
            chosen_osc, _, _ = self._select_best_turn_direction(det, tel, l_safe, r_safe, force_alternate=False)
            commit_dir = chosen_osc or self.last_turn_preference
            self._recent_cmds.clear()
            self.state = "AVOID_LEFT" if commit_dir == "LEFT" else "AVOID_RIGHT"
            trace.append(self.state)
            self.active_turn = commit_dir
            self.turn_elapsed_frames = 1
            self.last_turn_preference = commit_dir
            return self._finalize(
                det, commit_dir,
                f"Anti-oscillation lock: breaking LEFT/RIGHT alternation -> committed {self.state}.",
                c_blocked, False, "ANTI-OSCILLATION LOCK", trace, frame_id, timestamp, turn_hold=cfg.min_turn_frames, tel=tel,
            )

        if spin_or_timeout and self.state not in ("MISSION_COMPLETE", "SAFE_STOP"):
            self.spin_break_count += 1
            self._anti_spin_cooldown = 8
            self._spin_pose_window.clear()
            self.pose_history.clear()
            self._boundary_turn_dir = None
            self.failed_directions = {"LEFT": 0, "RIGHT": 0}
            self.time_since_last_progress_s = 0.0

            # 1) Stop repeated turning, reassess terrain & skip unreachable waypoint via A* replanning
            if self.planner is not None and tel.rover_x is not None and tel.rover_z is not None:
                wp_cur = self.planner.get_active_waypoint()
                if wp_cur is not None:
                    ev_sp = self.planner.mark_waypoint_blocked_and_replan(
                        self.planner.active_cell_id if self.planner.active_cell_id is not None else wp_cur.cell_id,
                        tel.rover_x,
                        tel.rover_z,
                        f"anti_spin_replan ({spin_detail})",
                        rover_yaw_deg=tel.rover_yaw_deg,
                    )
                    if ev_sp == "MISSION_COMPLETE":
                        return self._handle_mission_complete(det, trace, frame_id, timestamp)
                    trace.append("NEXT_WAYPOINT")

            # Choose decisive breakout action (prefer clear forward exit, else reverse/safe_stop — never drive into rock!)
            if (not bumper_phys_blocked) and (not tel.boundary_blocked) and (not c_blocked) and c_dist >= max(3.2, dyn_avoid):
                self.state = "RESUME_EXPLORATION"
                trace.append("RESUME_EXPLORATION")
                self.resume_remaining = 3
                self.recovery_attempts = 0
                return self._finalize(
                    det, "FORWARD",
                    f"Anti-spin breakout ({spin_detail}): driving FORWARD along clear corridor (C={c_dist:.2f} m).",
                    False, False, "ANTI-SPIN BREAKOUT -> FWD", trace, frame_id, timestamp, tel=tel,
                )
            if self.recovery_attempts >= cfg.max_recovery_cycles and (not l_safe) and (not r_safe):
                self.state = "SAFE_STOP"
                trace.append("SAFE_STOP")
                self.stop_reassess_remaining = cfg.stop_reassess_frames
                return self._finalize(
                    det, "STOP",
                    f"SAFE_STOP ({spin_detail}): All routes obstructed after {self.recovery_attempts} recovery cycles.",
                    True, True, "ANTI-SPIN SAFE STOP", trace, frame_id, timestamp, tel=tel,
                )
            cmd, reason, rec_status = self._start_reverse(f"Anti-spin breakout ({spin_detail})", trace, tel)
            return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

        # 4. Stuck detection -> controlled REVERSE + potential waypoint replan
        stuck = self._check_stuck(tel)
        if stuck and self.state not in ("REVERSE", "RECOVER", "SAFE_STOP"):
            self.pose_history.clear()
            replan_ev = self._maybe_replan_stalled_waypoint(tel, trace, failure_reason="rover_stuck_no_progress")
            if replan_ev == "MISSION_COMPLETE":
                return self._handle_mission_complete(det, trace, frame_id, timestamp)
            cmd, reason, rec_status = self._start_reverse(
                f"Stuck/zero-progress detected while commanding {self.last_command}", trace, tel
            )
            return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

        # 4. Physical terrain boundary guard -> REVERSE briefly & turn strictly inward onto real terrain
        if tel.boundary_blocked and self.state not in ("REVERSE", "RECOVER"):
            cmd, reason, rec_status = self._start_reverse(
                "Reconstructed terrain boundary reached — reversing to stay on real LuSNAR surface",
                trace,
                tel,
                frames=cfg.boundary_reverse_frames,
            )
            return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

        # =====================================================================
        # STATE: REVERSE
        # =====================================================================
        if self.state == "REVERSE":
            if self.reverse_remaining > 0 and (not tel.rear_bumper_blocked):
                step = max(1, cfg.reverse_frames - self.reverse_remaining)
                self.reverse_remaining -= 1
                rec_status = f"REVERSING (remaining={self.reverse_remaining}, cycle {self.recovery_attempts}/{cfg.max_recovery_cycles})"
                return self._finalize(
                    det, "REVERSE",
                    f"Continuing controlled REVERSE to clear {obs_type} (C={c_dist:.2f} m).",
                    True, False, rec_status, trace, frame_id, timestamp, tel=tel,
                )
            self.reverse_remaining = 0
            self.state = "RECOVER"
            trace.append("RECOVER")
            chosen, l_adj, r_adj = self._select_best_turn_direction(det, tel, l_safe, r_safe, force_alternate=True)
            self.recover_direction = chosen or ("RIGHT" if self.last_turn_preference == "LEFT" else "LEFT")
            self.last_turn_preference = self.recover_direction
            self.recover_turn_remaining = cfg.recover_turn_frames - 1
            rec_status = f"RECOVERY PIVOT -> {self.recover_direction} (1/{cfg.recover_turn_frames})"
            rear_note = " (rear bumper guard triggered)" if tel.rear_bumper_blocked else ""
            return self._finalize(
                det, self.recover_direction,
                f"Reverse complete{rear_note}; pivoting {self.recover_direction} toward open terrain (L_adj={l_adj:.2f}, R_adj={r_adj:.2f}).",
                c_blocked, False, rec_status, trace, frame_id, timestamp, pivot=True, tel=tel,
            )

        # =====================================================================
        # STATE: SAFE_STOP (Bounded reassessment when genuinely boxed in)
        # =====================================================================
        if self.state == "SAFE_STOP":
            if c_clear_hyst:
                self.stop_reassess_remaining = 0
                self.recovery_attempts = 0
                self.state = "RESUME_EXPLORATION"
                trace.append("RESUME_EXPLORATION")
                self.resume_remaining = cfg.resume_verify_frames - 1
                return self._finalize(
                    det, "FORWARD",
                    f"Path cleared during SAFE_STOP reassessment (C={c_dist:.2f} m); resuming exploration.",
                    False, False, "PATH CLEARED - RESUMING", trace, frame_id, timestamp, tel=tel,
                )
            if l_safe or r_safe:
                self.stop_reassess_remaining = 0
                chosen, _, _ = self._select_best_turn_direction(det, tel, l_safe, r_safe)
                self.state = "AVOID_LEFT" if chosen == "LEFT" else "AVOID_RIGHT"
                trace.append(self.state)
                self.active_turn = chosen
                self.turn_elapsed_frames = 1
                self.last_turn_preference = chosen
                return self._finalize(
                    det, chosen,
                    f"Corridor opened ({chosen}) during SAFE_STOP reassessment; escaping.",
                    True, False, f"ESCAPING -> {chosen}", trace, frame_id, timestamp, pivot=True, tel=tel,
                )
            if self.stop_reassess_remaining > 0:
                self.stop_reassess_remaining -= 1
                if self.stop_reassess_remaining == 0:
                    self.recovery_attempts = max(0, cfg.max_recovery_cycles - 1)
                    self.state = "RECOVER"
            return self._finalize(
                det, "STOP",
                f"SAFE_STOP (No Safe Path): All corridors blocked (L={l_dist:.2f}, C={c_dist:.2f}, R={r_dist:.2f} m); reassessing.",
                True, True, f"NO SAFE PATH - SAFE STOP ({self.stop_reassess_remaining})", trace, frame_id, timestamp, tel=tel,
            )

        # =====================================================================
        # STATE: RECOVER (Alternate-direction recovery pivot)
        # =====================================================================
        if self.state == "RECOVER":
            if c_clear_hyst and self.recover_turn_remaining <= (cfg.recover_turn_frames - cfg.min_turn_frames):
                # Ensure not aiming straight off the reconstructed terrain boundary before resuming forward
                approaching_edge = (
                    self.planner is not None
                    and tel.rover_x is not None
                    and tel.rover_z is not None
                    and tel.rover_yaw_deg is not None
                    and self.planner.is_approaching_boundary(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
                )
                if not approaching_edge:
                    self.state = "RESUME_EXPLORATION"
                    trace.append("RESUME_EXPLORATION")
                    self.resume_remaining = (cfg.waypoint_bypass_forward_frames if self.planner is not None else cfg.resume_verify_frames) - 1
                    self.recover_turn_remaining = 0
                    return self._finalize(
                        det, "FORWARD",
                        f"Recovery pivot {self.recover_direction} cleared path (C={c_dist:.2f} m); verifying forward progress.",
                        False, False, "RECOVERY SUCCEEDED - RESUMING", trace, frame_id, timestamp, tel=tel,
                    )

            if self.recover_turn_remaining > 0:
                step = cfg.recover_turn_frames - self.recover_turn_remaining + 1
                self.recover_turn_remaining -= 1
                rec_dir = self.recover_direction or "LEFT"
                rec_status = f"RECOVERY PIVOT -> {rec_dir} ({step}/{cfg.recover_turn_frames})"
                return self._finalize(
                    det, rec_dir,
                    f"Executing recovery pivot {rec_dir} ({step}/{cfg.recover_turn_frames}); C={c_dist:.2f} m.",
                    c_blocked, False, rec_status, trace, frame_id, timestamp, pivot=True, tel=tel,
                )

            # Pivot finished -> resume if clear, else mark direction failed & replan/escalate
            if not c_blocked and not tel.boundary_blocked:
                self.state = "RESUME_EXPLORATION"
                trace.append("RESUME_EXPLORATION")
                self.resume_remaining = cfg.resume_verify_frames - 1
                return self._finalize(
                    det, "FORWARD",
                    f"Recovery complete; forward corridor clear to {c_dist:.2f} m -> RESUME_EXPLORATION.",
                    False, False, "RECOVERY COMPLETE", trace, frame_id, timestamp, tel=tel,
                )

            if self.recover_direction:
                self._mark_failed_direction(self.recover_direction)

            replan_ev = self._maybe_replan_stalled_waypoint(tel, trace, failure_reason=f"recovery_blocked ({obs_type})")
            if replan_ev == "MISSION_COMPLETE":
                return self._handle_mission_complete(det, trace, frame_id, timestamp)

            if self.recovery_attempts >= cfg.max_recovery_cycles and (not l_safe) and (not r_safe):
                self.state = "SAFE_STOP"
                trace.append("SAFE_STOP")
                self.stop_reassess_remaining = cfg.stop_reassess_frames
                return self._finalize(
                    det, "STOP",
                    f"SAFE_STOP (No Safe Path): Exhausted {self.recovery_attempts} recovery cycles with L={l_dist:.2f}, C={c_dist:.2f}, R={r_dist:.2f} m.",
                    True, True, f"NO SAFE PATH - SAFE STOP ({self.recovery_attempts}/{cfg.max_recovery_cycles})", trace, frame_id, timestamp, tel=tel,
                )

            cmd, reason, rec_status = self._start_reverse(
                f"Recovery pivot {self.recover_direction} still blocked ({obs_type} at {c_dist:.2f} m)", trace, tel
            )
            return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

        # =====================================================================
        # STATES: AVOID_LEFT / AVOID_RIGHT (Bounded feedback-verified avoidance)
        # =====================================================================
        if self.state in ("AVOID_LEFT", "AVOID_RIGHT"):
            turn_dir = "LEFT" if self.state == "AVOID_LEFT" else "RIGHT"

            if bumper_phys_blocked or (c_critical and not l_safe and not r_safe):
                self._mark_failed_direction(turn_dir)
                cmd, reason, rec_status = self._start_reverse(
                    f"Critical blockage during {self.state} (C={c_dist:.2f} m, stop={stop_info.total_m:.2f} m, bumper={bumper_phys_blocked})", trace, tel
                )
                return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

            if self.turn_elapsed_frames >= cfg.min_turn_frames and c_clear_hyst:
                self.state = "RESUME_EXPLORATION"
                trace.append("RESUME_EXPLORATION")
                self.resume_remaining = (cfg.waypoint_bypass_forward_frames if self.planner is not None else cfg.resume_verify_frames) - 1
                self.active_turn = None
                self.turn_elapsed_frames = 0
                return self._finalize(
                    det, "FORWARD",
                    f"Cleared {obs_type} via {self.state} (C={c_dist:.2f} m); transitioning to RESUME_EXPLORATION.",
                    False, False, "IDLE", trace, frame_id, timestamp, tel=tel,
                )

            if self.turn_elapsed_frames >= cfg.max_turn_frames:
                self._mark_failed_direction(turn_dir)
                replan_ev = self._maybe_replan_stalled_waypoint(tel, trace, failure_reason=f"avoid_limit ({obs_type})")
                if replan_ev == "MISSION_COMPLETE":
                    return self._handle_mission_complete(det, trace, frame_id, timestamp)
                cmd, reason, rec_status = self._start_reverse(
                    f"{self.state} hit max bound ({cfg.max_turn_frames} ticks) with path still blocked (C={c_dist:.2f} m)", trace, tel
                )
                return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

            chosen_safe = l_safe if turn_dir == "LEFT" else r_safe
            other_safe = r_safe if turn_dir == "LEFT" else l_safe
            if (not chosen_safe) and (not other_safe):
                self._mark_failed_direction(turn_dir)
                cmd, reason, rec_status = self._start_reverse(
                    f"Both sides blocked during {self.state} (L={l_dist:.2f}, R={r_dist:.2f} m)", trace, tel
                )
                return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

            self.turn_elapsed_frames += 1
            hold_left = max(0, cfg.max_turn_frames - self.turn_elapsed_frames)
            tight_pivot = (c_dist <= dyn_critical + 0.35) or det.has_large_center_obstacle
            return self._finalize(
                det, turn_dir,
                f"Executing {self.state} ({self.turn_elapsed_frames}/{cfg.max_turn_frames}): C={c_dist:.2f} m (stop={stop_info.total_m:.2f} m), L={l_dist:.2f} m, R={r_dist:.2f} m.",
                c_blocked, False, "AVOIDING", trace, frame_id, timestamp, turn_hold=hold_left, pivot=tight_pivot, tel=tel,
            )

        # =====================================================================
        # STATE: RESUME_EXPLORATION (Verify clear forward progress before rejoining route)
        # =====================================================================
        if self.state == "RESUME_EXPLORATION":
            if c_blocked:
                return self._handle_obstacle_and_evaluate(det, tel, c_critical, l_safe, r_safe, trace, frame_id, timestamp)
            if (
                self.planner is not None
                and tel.rover_x is not None
                and tel.rover_z is not None
                and tel.rover_yaw_deg is not None
                and self.planner.is_approaching_boundary(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            ):
                self.resume_remaining = 0
            if self.resume_remaining > 0:
                self.resume_remaining -= 1
                return self._finalize(
                    det, "FORWARD",
                    f"RESUME_EXPLORATION: Verifying safe forward travel (C={c_dist:.2f} m, safety={det.center_safety_score:.2f}).",
                    False, False, "IDLE", trace, frame_id, timestamp, tel=tel,
                )
            self.recovery_attempts = 0
            self.explore_streak += 1
            self.state = "NAVIGATE_TO_WAYPOINT" if self.planner is not None else "EXPLORE"
            trace.append(self.state)
            # Reconnect smoothly with global terrain-aware A* exploration route after obstacle avoidance!
            if self.planner is not None and tel.rover_x is not None and tel.rover_z is not None:
                ev_rc = self.planner.replan_active_path(
                    tel.rover_x, tel.rover_z, tel.rover_yaw_deg, reason="post_avoidance_reconnect"
                )
                if ev_rc == "MISSION_COMPLETE":
                    return self._handle_mission_complete(det, trace, frame_id, timestamp)
            # Fall through into Pure-Pursuit A* path tracking for this tick!

        # =====================================================================
        # REACTIVE OBSTACLE CHECK (prioritized over waypoint steering for safety)
        # =====================================================================
        if c_blocked:
            return self._handle_obstacle_and_evaluate(det, tel, c_critical, l_safe, r_safe, trace, frame_id, timestamp)

        # Proactive reconstructed-terrain boundary avoidance (committed hysteresis turn -> ZERO ping-pong!)
        if (
            self.planner is not None
            and tel.rover_x is not None
            and tel.rover_z is not None
            and tel.rover_yaw_deg is not None
            and self.planner.is_approaching_boundary(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
        ):
            # Prefer steering toward the active waypoint (which is guaranteed on reconstructed terrain),
            # otherwise commit to one inward direction until clear of the boundary!
            if self._boundary_turn_dir is None:
                wp_err_b, _ = self._waypoint_heading_error(tel)
                if wp_err_b is not None and abs(wp_err_b) > 10.0:
                    self._boundary_turn_dir = "LEFT" if wp_err_b < 0 else "RIGHT"
                else:
                    self._boundary_turn_dir = self.planner.best_inward_turn_direction(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            inward = self._boundary_turn_dir
            self.state = "NAVIGATE_TO_WAYPOINT"
            if trace[-1] != "NAVIGATE_TO_WAYPOINT":
                trace.append("NAVIGATE_TO_WAYPOINT")
            return self._finalize(
                det, inward,
                f"Approaching reconstructed terrain boundary -> committed pivot {inward} back onto LuSNAR surface.",
                False, False, "BOUNDARY GUARD", trace, frame_id, timestamp, pivot=True, tel=tel,
            )
        self._boundary_turn_dir = None

        # Narrow traversable passage: BOTH left & right have nearby hazards, but CENTER is cleanly open
        narrow_passage = (
            (l_dist < cfg.side_proactive_distance_m)
            and (r_dist < cfg.side_proactive_distance_m)
            and (c_dist >= cfg.narrow_passage_center_m)
            and (det.center_obstacle_ratio <= 0.05)
        )
        if narrow_passage:
            self.state = "ASSESS_TERRAIN"
            trace.append("ASSESS_TERRAIN")
            self.recovery_attempts = 0
            return self._finalize(
                det, "FORWARD",
                f"ASSESS_TERRAIN (Narrow Passage): Center clear to {c_dist:.2f} m between L={l_dist:.2f} m and R={r_dist:.2f} m; advancing carefully.",
                False, False, "IDLE", trace, frame_id, timestamp, tel=tel,
            )

        # Proactive side-obstacle avoidance
        left_encroaching = (l_dist < cfg.side_proactive_distance_m or det.left_obstacle_ratio > cfg.max_side_obstacle_ratio)
        right_encroaching = (r_dist < cfg.side_proactive_distance_m or det.right_obstacle_ratio > cfg.max_side_obstacle_ratio)

        if left_encroaching and (not right_encroaching) and r_safe and (det.right_safety_score > det.left_safety_score + 0.12):
            trace.extend(["OBSTACLE_DETECTED", "EVALUATE_ALTERNATIVE_PATHS", "AVOID_RIGHT"])
            self.state = "AVOID_RIGHT"
            self.active_turn = "RIGHT"
            self.turn_elapsed_frames = 1
            self.avoidance_maneuvers += 1
            self.last_turn_preference = "RIGHT"
            return self._finalize(
                det, "RIGHT",
                f"Proactive avoidance: {det.left_hazard_type} on LEFT ({l_dist:.2f} m) -> AVOID_RIGHT (clear to {r_dist:.2f} m).",
                False, False, "AVOIDING", trace, frame_id, timestamp, turn_hold=cfg.min_turn_frames, tel=tel,
            )

        if right_encroaching and (not left_encroaching) and l_safe and (det.left_safety_score > det.right_safety_score + 0.12):
            trace.extend(["OBSTACLE_DETECTED", "EVALUATE_ALTERNATIVE_PATHS", "AVOID_LEFT"])
            self.state = "AVOID_LEFT"
            self.active_turn = "LEFT"
            self.turn_elapsed_frames = 1
            self.avoidance_maneuvers += 1
            self.last_turn_preference = "LEFT"
            return self._finalize(
                det, "LEFT",
                f"Proactive avoidance: {det.right_hazard_type} on RIGHT ({r_dist:.2f} m) -> AVOID_LEFT (clear to {l_dist:.2f} m).",
                False, False, "AVOIDING", trace, frame_id, timestamp, turn_hold=cfg.min_turn_frames, tel=tel,
            )

        # =====================================================================
        # SYSTEMATIC TERRAIN-AWARE A* PATH TRACKING (Pure-Pursuit Lookahead)
        # =====================================================================
        track_tgt = (
            self.planner.get_path_tracking_target(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            if (
                self.planner is not None
                and tel.rover_x is not None
                and tel.rover_z is not None
                and tel.rover_yaw_deg is not None
            )
            else None
        )
        if track_tgt is not None and self.planner is not None:
            wp = self.planner.get_active_waypoint()
            wp_err = track_tgt["heading_error_deg"]
            wp_dist = track_tgt["waypoint_distance_m"]
            cte_m = track_tgt["cross_track_error_m"]
            lx, lz = track_tgt["lookahead_x"], track_tgt["lookahead_z"]

            # Hysteresis deadband prevents zigzagging on large turns
            if self._aligning_direction is not None:
                if abs(wp_err) <= cfg.waypoint_align_exit_deg:
                    self._aligning_direction = None
            elif abs(wp_err) > cfg.waypoint_align_enter_deg:
                self._aligning_direction = "LEFT" if wp_err < 0 else "RIGHT"

            if self._aligning_direction in ("LEFT", "RIGHT"):
                want_dir = self._aligning_direction
                side_ok = l_safe if want_dir == "LEFT" else r_safe
                near_edge = self.planner.get_surface_info(tel.rover_x, tel.rover_z)["edge_margin_m"] < 1.5
                pivot = (abs(wp_err) >= cfg.pivot_turn_angle_deg) or (near_edge and abs(wp_err) >= cfg.waypoint_align_enter_deg)
                if side_ok or pivot:
                    self.state = "NAVIGATE_TO_WAYPOINT"
                    if trace[-1] != "NAVIGATE_TO_WAYPOINT":
                        trace.append("NAVIGATE_TO_WAYPOINT")
                    turn_steer = -1.0 if want_dir == "LEFT" else 1.0
                    return self._finalize(
                        det, want_dir,
                        f"NAVIGATE_TO_WAYPOINT WP#{wp.cell_id} ({wp.waypoint_x:.1f}, {wp.waypoint_z:.1f} m, d={wp_dist:.1f} m, CTE={cte_m:.2f} m): {'pivoting' if pivot else 'arc-turning'} {want_dir} (err={wp_err:+.1f} deg).",
                        False, False, "IDLE", trace, frame_id, timestamp, pivot=pivot, steer_ratio=turn_steer,
                        lookahead=(lx, lz), hdg_err=wp_err, cte_m=cte_m, tel=tel,
                    )

            # Pure-Pursuit proportional arc steering while driving FORWARD
            arc_steer = 0.0
            if abs(wp_err) > 2.5:
                arc_steer = max(-0.92, min(0.92, wp_err / max(cfg.waypoint_align_enter_deg, 10.0)))

            # Check distant obstacle band -> ASSESS_TERRAIN (slow down BEFORE avoidance distance!)
            if c_dist < dyn_approach:
                self.state = "ASSESS_TERRAIN"
                trace.append("ASSESS_TERRAIN")
                return self._finalize(
                    det, "FORWARD",
                    f"ASSESS_TERRAIN: Slowing for {obs_type} at {c_dist:.2f} m (stop_dist={stop_info.total_m:.2f} m) en route to WP#{wp.cell_id} ({wp_dist:.1f} m).",
                    False, False, "IDLE", trace, frame_id, timestamp, steer_ratio=arc_steer * 0.65,
                    lookahead=(lx, lz), hdg_err=wp_err, cte_m=cte_m, tel=tel,
                )

            self.state = "NAVIGATE_TO_WAYPOINT"
            if trace[-1] != "NAVIGATE_TO_WAYPOINT":
                trace.append("NAVIGATE_TO_WAYPOINT")
            self.explore_streak += 1
            if self.explore_streak >= 3:
                self.recovery_attempts = 0
            return self._finalize(
                det, "FORWARD",
                f"NAVIGATE_TO_WAYPOINT WP#{wp.cell_id} [{wp.chunk_name}|{wp.traversability_class}] ({wp.waypoint_x:.1f}, {wp.waypoint_z:.1f} m, d={wp_dist:.1f} m, CTE={cte_m:.2f} m, err={wp_err:+.1f} deg).",
                False, False, "IDLE", trace, frame_id, timestamp, steer_ratio=arc_steer,
                lookahead=(lx, lz), hdg_err=wp_err, cte_m=cte_m, tel=tel,
            )

        # Distant obstacle ahead without active waypoint -> ASSESS_TERRAIN (slow down early!)
        if c_dist < dyn_approach:
            self.state = "ASSESS_TERRAIN"
            trace.append("ASSESS_TERRAIN")
            return self._finalize(
                det, "FORWARD",
                f"ASSESS_TERRAIN: Slowing for {obs_type} ahead at {c_dist:.2f} m (stop_dist={stop_info.total_m:.2f} m, L={l_dist:.2f} m, R={r_dist:.2f} m).",
                False, False, "IDLE", trace, frame_id, timestamp, tel=tel,
            )

        # Open clear terrain exploration -> EXPLORE
        self.state = "EXPLORE"
        if trace[-1] != "EXPLORE":
            trace.append("EXPLORE")
        self.explore_streak += 1
        if self.explore_streak >= 3:
            self.recovery_attempts = 0
        return self._finalize(
            det, "FORWARD",
            f"EXPLORE: Lunar terrain clear ahead to {c_dist:.2f} m (safety L:{det.left_safety_score:.2f} C:{det.center_safety_score:.2f} R:{det.right_safety_score:.2f}).",
            False, False, "IDLE", trace, frame_id, timestamp, tel=tel,
        )

    def _handle_obstacle_and_evaluate(
        self,
        det: ObstacleDetectionResult,
        tel: RoverTelemetry,
        c_critical: bool,
        l_safe: bool,
        r_safe: bool,
        trace: list[str],
        frame_id: int,
        timestamp: str | None,
    ) -> NavigationDecision:
        cfg = self.cfg
        c_dist = det.center_distance_m
        if tel.bumper_distance_m is not None and 0.0 <= tel.bumper_distance_m < 1.35:
            c_dist = min(c_dist, round(tel.bumper_distance_m + 0.96, 2))
        l_dist = det.left_distance_m
        r_dist = det.right_distance_m
        obs_type = det.dominant_obstacle_type
        stop_m = self._last_stop_breakdown.total_m
        dyn_critical = max(cfg.critical_distance_m, stop_m)
        bumper_phys_blocked = bool(tel.bumper_blocked or tel.is_colliding)
        self.explore_streak = 0
        self._aligning_direction = None

        trace.append("OBSTACLE_DETECTED")
        trace.append("EVALUATE_ALTERNATIVE_PATHS")

        needs_reverse = (
            bumper_phys_blocked
            or (det.has_large_center_obstacle and c_dist <= max(3.6, dyn_critical))
            or (c_critical and (not l_safe) and (not r_safe))
            or ((not l_safe) and (not r_safe))
        )

        if needs_reverse:
            if self.recovery_attempts >= cfg.max_recovery_cycles and (not l_safe) and (not r_safe):
                self.state = "SAFE_STOP"
                trace.append("SAFE_STOP")
                self.stop_reassess_remaining = cfg.stop_reassess_frames
                return self._finalize(
                    det, "STOP",
                    f"SAFE_STOP (No Safe Path): All corridors blocked (L={l_dist:.2f}, C={c_dist:.2f}, R={r_dist:.2f} m, stop={stop_m:.2f} m) after {self.recovery_attempts} recovery attempts.",
                    True, True, f"NO SAFE PATH - SAFE STOP ({self.recovery_attempts}/{cfg.max_recovery_cycles})",
                    trace, frame_id, timestamp, tel=tel,
                )
            why = (
                f"Physical collision/bumper contact ({tel.collision_object or obs_type})"
                if bumper_phys_blocked
                else (
                    f"Large {obs_type} within stopping envelope ({c_dist:.2f} m <= {max(3.6, dyn_critical):.2f} m)"
                    if det.has_large_center_obstacle
                    else f"Dead end / no immediate side clearance (L={l_dist:.2f}, C={c_dist:.2f}, R={r_dist:.2f} m)"
                )
            )
            cmd, reason, rec_status = self._start_reverse(why, trace, tel)
            return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

        chosen, l_adj, r_adj = self._select_best_turn_direction(det, tel, l_safe, r_safe)
        if chosen in ("LEFT", "RIGHT"):
            self.state = "AVOID_LEFT" if chosen == "LEFT" else "AVOID_RIGHT"
            trace.append(self.state)
            self.active_turn = chosen
            self.turn_elapsed_frames = 1
            self.avoidance_maneuvers += 1
            self.last_turn_preference = chosen
            # Slow down / pivot-in-place when rock is close to the dynamic stopping envelope
            tight_pivot = (c_dist <= dyn_critical + 0.35) or det.has_large_center_obstacle
            return self._finalize(
                det, chosen,
                f"Detected {obs_type} ahead ({c_dist:.2f} m, stop={stop_m:.2f} m); {self.state} (adj L={l_adj:.2f} [{l_dist:.1f}m], R={r_adj:.2f} [{r_dist:.1f}m]).",
                True, False, "AVOIDING", trace, frame_id, timestamp, turn_hold=cfg.max_turn_frames - 1, pivot=tight_pivot, tel=tel,
            )

        cmd, reason, rec_status = self._start_reverse(
            f"Obstacle {obs_type} at {c_dist:.2f} m with no safe direct turn", trace, tel
        )
        return self._finalize(det, cmd, reason, True, False, rec_status, trace, frame_id, timestamp, tel=tel)

    def _compute_adaptive_speed(
        self,
        det: ObstacleDetectionResult,
        cmd: str,
        pivot: bool,
        steer_ratio: float,
        tel: RoverTelemetry | None,
    ) -> tuple[float, str]:
        """Compute physically safe, terrain-adaptive target rover speed (m/s) & speed mode."""
        cfg = self.cfg
        if cmd == "STOP" or self.state in ("SAFE_STOP", "MISSION_COMPLETE"):
            return 0.0, "STOP"
        if cmd == "REVERSE":
            return cfg.speed_reverse_mps, "REVERSE"
        if pivot:
            return 0.0, "PIVOT"
        if self.state in ("AVOID_LEFT", "AVOID_RIGHT", "RECOVER"):
            # Slowed avoidance turn speed so rover never sweeps forward into an obstacle
            return round(min(cfg.speed_avoid_mps, 0.95), 2), "AVOIDANCE"
        if cmd in ("LEFT", "RIGHT"):
            return cfg.speed_turn_arc_mps, "ARC_TURN"
        if self.state == "ASSESS_TERRAIN":
            # Progressively slow down as rover approaches a detected rock before initiating avoidance
            stop_m = self._last_stop_breakdown.total_m
            if det.center_distance_m < max(6.2, stop_m + 2.2) and det.center_hazard_type != "none":
                return round(min(cfg.speed_caution_mps, 0.95), 2), "CAUTION"
            return cfg.speed_caution_mps, "CAUTION"
        if self.state == "RESUME_EXPLORATION":
            return round(min(cfg.speed_normal_mps, 1.65), 2), "NORMAL"

        # Forward exploration / waypoint travel: scale safely with terrain flatness, clearance & curvature
        c_dist = det.center_distance_m
        stop_m = self._last_stop_breakdown.total_m
        hard_perception = (
            det.steep_terrain_ratio > 0.12
            or det.pothole_detected
            or det.center_hazard_type in ("uneven_terrain", "steep_terrain", "pothole_or_crater")
            or c_dist < max(6.0, stop_m + 2.5)
        )
        if hard_perception:
            return cfg.speed_caution_mps, "CAUTION"

        flat_safe = c_dist >= max(8.0, stop_m + 4.2) and det.steep_terrain_ratio < 0.05 and det.center_safety_score >= 0.72
        terrain_slope = 0.0
        if (
            self.planner is not None
            and tel is not None
            and tel.rover_x is not None
            and tel.rover_z is not None
            and tel.rover_yaw_deg is not None
        ):
            td = self.planner.get_local_terrain_difficulty(tel.rover_x, tel.rover_z, tel.rover_yaw_deg)
            terrain_slope = td["max_slope_deg"]
            cur_cell = self.planner.get_cell_at(tel.rover_x, tel.rover_z)
            if (
                terrain_slope > 14.0
                or td["min_edge_margin_m"] < 1.35
                or (cur_cell is not None and cur_cell.traversability_class == "CAUTION")
            ):
                return cfg.speed_caution_mps, "CAUTION"
            flat_safe = flat_safe and td["is_flat_safe"]

        # Gently trim speed proportionally while curving through an arc
        curve_trim = 1.0 - 0.28 * min(abs(steer_ratio), 1.0)
        if flat_safe and abs(steer_ratio) <= 0.45:
            return round(cfg.speed_flat_fast_mps * curve_trim, 2), "FLAT_FAST"
        if terrain_slope <= 12.0 and c_dist >= 7.0:
            return round(cfg.speed_normal_mps * curve_trim, 2), "NORMAL"
        return round(cfg.speed_caution_mps, 2), "CAUTION"

    def _finalize(
        self,
        det: ObstacleDetectionResult,
        cmd: str,
        reason: str,
        center_blocked: bool,
        emergency_stop: bool,
        recovery_status: str,
        trace: list[str],
        frame_id: int,
        timestamp: str | None,
        turn_hold: int = 0,
        pivot: bool = False,
        steer_ratio: float | None = None,
        lookahead: tuple[float, float] | None = None,
        hdg_err: float = 0.0,
        cte_m: float = 0.0,
        tel: RoverTelemetry | None = None,
    ) -> NavigationDecision:
        self.last_command = cmd
        self._recent_cmds.append(cmd)
        if cmd in ("LEFT", "RIGHT", "REVERSE", "STOP"):
            self.last_turn_or_stop_reason = reason[:110]

        if steer_ratio is None:
            if cmd == "LEFT":
                steer_ratio = -1.0
            elif cmd == "RIGHT":
                steer_ratio = 1.0
            else:
                steer_ratio = 0.0
        steer_ratio = round(max(-1.0, min(1.0, float(steer_ratio))), 3)
        rec_speed_mps, speed_mode = self._compute_adaptive_speed(det, cmd, pivot, steer_ratio, tel)
        self._last_recommended_speed_mps = rec_speed_mps

        # Update persistent world-frame hazard tracker & fuse detections into terrain traversability grid!
        if self.hazard_tracker is not None and tel is not None:
            touched = self.hazard_tracker.update(
                det.boxes,
                tel.rover_x,
                tel.rover_y,
                tel.rover_z,
                tel.rover_yaw_deg,
                nav_state=self.state,
                command=cmd,
                timestamp=timestamp,
            )
            if self.planner is not None:
                path_affected = False
                for hz in touched:
                    affected = self.planner.note_detected_hazard_at(
                        hz.estimated_world_xyz[0],
                        hz.estimated_world_xyz[2],
                        hz.severity,
                        hz.hazard_type,
                        confidence=hz.confidence,
                    )
                    path_affected = path_affected or affected
                if path_affected and tel.rover_x is not None and tel.rover_z is not None:
                    self.planner.replan_active_path(
                        tel.rover_x, tel.rover_z, tel.rover_yaw_deg, reason="dynamic_hazard_replan"
                    )

        # Compute estimated nearest obstacle coordinates in both Rover Native & Unity World frames
        obs_rover_xyz = det.nearest_obstacle_rover_xyz
        obs_world_xyz: list[float] | None = None
        obs_frame = COORDINATE_FRAME_LABEL
        if obs_rover_xyz is not None:
            if tel is not None and tel.rover_x is not None and tel.rover_z is not None:
                wx, wy, wz = rover_local_to_unity_world(
                    obs_rover_xyz[0],
                    obs_rover_xyz[1],
                    obs_rover_xyz[2],
                    tel.rover_x,
                    0.44 if tel.rover_y is None else tel.rover_y,
                    tel.rover_z,
                    0.0 if tel.rover_yaw_deg is None else tel.rover_yaw_deg,
                )
                obs_world_xyz = [wx, wy, wz]
                obs_frame = COORDINATE_FRAME_LABEL
            else:
                obs_frame = "Rover Native Frame (+X fwd, +Y right, +Z down, m)"

        if self.state == "AVOID_LEFT" or (self.state == "RECOVER" and cmd == "LEFT"):
            sel_avoid = "LEFT"
        elif self.state == "AVOID_RIGHT" or (self.state == "RECOVER" and cmd == "RIGHT"):
            sel_avoid = "RIGHT"
        elif self.state == "REVERSE" or cmd == "REVERSE":
            sel_avoid = "REVERSE"
        elif self.state == "SAFE_STOP":
            sel_avoid = "SAFE_STOP"
        else:
            sel_avoid = "NONE"

        plan_state = self.planner.path_planning_state if self.planner is not None else "REACTIVE_ONLY"
        decision = NavigationDecision(
            command=cmd,
            navigation_state=self.state,
            reason=reason,
            center_blocked=center_blocked,
            emergency_stop=emergency_stop,
            pivot_in_place=pivot,
            turn_hold_remaining=turn_hold,
            dominant_obstacle_type=det.dominant_obstacle_type,
            recovery_status=recovery_status,
            recovery_attempts=self.recovery_attempts,
            avoidance_maneuvers=self.avoidance_maneuvers,
            sector_scores={
                "LEFT": det.left_safety_score,
                "CENTER": det.center_safety_score,
                "RIGHT": det.right_safety_score,
            },
            sector_distances_m={
                "LEFT": det.left_distance_m,
                "CENTER": det.center_distance_m,
                "RIGHT": det.right_distance_m,
            },
            recommended_speed_mps=rec_speed_mps,
            steer_ratio=steer_ratio,
            speed_mode=speed_mode,
            lookahead_x=lookahead[0] if lookahead is not None else None,
            lookahead_z=lookahead[1] if lookahead is not None else None,
            heading_error_deg=round(float(hdg_err), 2),
            cross_track_error_m=round(float(cte_m), 3),
            path_planning_state=plan_state,
            time_since_last_progress_s=round(self.time_since_last_progress_s, 2),
            last_turn_or_stop_reason=self.last_turn_or_stop_reason,
            spin_break_count=self.spin_break_count,
            safe_stopping_distance_m=self._last_stop_breakdown.total_m,
            selected_avoidance_direction=sel_avoid,
            nearest_obstacle_rover_xyz=obs_rover_xyz,
            nearest_obstacle_world_xyz=obs_world_xyz,
            obstacle_coordinate_frame=obs_frame,
            state_trace=trace,
        )

        if self.log_path is not None:
            wp_id = None
            wp_dist = None
            if self.planner is not None:
                wp = self.planner.get_active_waypoint()
                if wp is not None:
                    wp_id = wp.cell_id
                    if tel is not None and tel.rover_x is not None and tel.rover_z is not None:
                        wp_dist = round(math.hypot(wp.waypoint_x - tel.rover_x, wp.waypoint_z - tel.rover_z), 2)
            entry = {
                "logged_at": datetime.now().isoformat(timespec="milliseconds"),
                "frame_id": frame_id,
                "timestamp": timestamp or "",
                "telemetry": {
                    "rover_x": round(tel.rover_x, 3) if (tel and tel.rover_x is not None) else None,
                    "rover_y": round(tel.rover_y, 3) if (tel and tel.rover_y is not None) else None,
                    "rover_z": round(tel.rover_z, 3) if (tel and tel.rover_z is not None) else None,
                    "rover_yaw_deg": round(tel.rover_yaw_deg, 2) if (tel and tel.rover_yaw_deg is not None) else None,
                    "rover_speed_mps": round(tel.rover_speed_mps, 3) if (tel and tel.rover_speed_mps is not None) else None,
                    "bumper_blocked": bool(tel.bumper_blocked) if tel else False,
                    "bumper_distance_m": round(tel.bumper_distance_m, 2) if (tel and tel.bumper_distance_m is not None) else None,
                    "is_colliding": bool(tel.is_colliding) if tel else False,
                    "boundary_blocked": bool(tel.boundary_blocked) if tel else False,
                    "active_waypoint_id": wp_id,
                    "distance_to_waypoint_m": wp_dist,
                },
                "decision": asdict(decision),
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        return decision

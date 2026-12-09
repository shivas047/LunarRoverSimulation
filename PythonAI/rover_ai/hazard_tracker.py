"""
rover_ai/hazard_tracker.py
==========================
Validated Rover-to-World Hazard Coordinate Estimator and Persistent Hazard Registry.

Transforms detected obstacles/hazards from the validated LuSNAR Rover Native Frame
(+X Forward, +Y Right, +Z Down) into estimated Unity World Coordinates (+X Right,
+Y Up, +Z Forward, LH) using the rover's current world pose (x, y, z, yaw_deg).

NOTE: All world coordinates are local Unity simulation estimates derived from
monocular depth + rover odometry, NOT geographic lunar latitude/longitude (GPS).

Hazard Lifecycle:
    DETECTED -> AVOIDING -> AVOIDED
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime

COORDINATE_FRAME_LABEL = "Unity World Estimate (m, Rover-to-World, Non-GPS)"


def rover_local_to_unity_world(
    x_fwd_m: float,
    y_right_m: float,
    z_down_m: float,
    rover_x: float,
    rover_y: float,
    rover_z: float,
    rover_yaw_deg: float,
) -> tuple[float, float, float]:
    """Convert a point in LuSNAR Rover Native Frame (+X fwd, +Y right, +Z down)
    to Unity World Frame (+X right, +Y up, +Z fwd, LH) given rover pose.

    Verified mapping (matching CoordinateUtils.RoverToUnityPoint):
      local_unity = (y_right, -z_down, x_fwd)
      Unity yaw +theta rotates clockwise about +Y:
        forward_world = (sin(theta), 0, cos(theta))
        right_world   = (cos(theta), 0, -sin(theta))
    """
    local_x = float(y_right_m)
    local_y = float(-z_down_m)
    local_z = float(x_fwd_m)

    rad = math.radians(float(rover_yaw_deg))
    c = math.cos(rad)
    s = math.sin(rad)

    world_x = float(rover_x) + local_x * c + local_z * s
    world_y = float(rover_y) + local_y
    world_z = float(rover_z) - local_x * s + local_z * c
    return round(world_x, 2), round(world_y, 2), round(world_z, 2)


@dataclass
class HazardRecord:
    hazard_id: str
    hazard_type: str
    coordinate_frame: str
    estimated_world_xyz: list[float]
    estimated_rover_xyz: list[float]
    distance_m: float
    severity: str
    confidence: float
    first_detected_at: str
    last_seen_at: str
    avoidance_action: str
    status: str  # DETECTED | AVOIDING | AVOIDED
    sightings: int = 1


class HazardTracker:
    """Clusters, tracks, and manages lifecycle states for lunar terrain hazards."""

    def __init__(self, cluster_radius_m: float = 2.0, max_records: int = 250) -> None:
        self.cluster_radius_m = float(cluster_radius_m)
        self.max_records = int(max_records)
        self.reset()

    def reset(self) -> None:
        self.records: list[HazardRecord] = []
        self._next_id: int = 1
        self.latest_hazard_id: str | None = None

    @staticmethod
    def _type_family(kind: str) -> str:
        if kind in ("small_rock", "large_rock_or_boulder"):
            return "rock"
        return kind

    def update(
        self,
        boxes: list[dict],
        rover_x: float | None,
        rover_y: float | None,
        rover_z: float | None,
        rover_yaw_deg: float | None,
        nav_state: str,
        command: str,
        timestamp: str | None = None,
    ) -> list[HazardRecord]:
        """Ingest newly detected obstacle boxes, update persistent hazards & lifecycle."""
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        rx = 0.0 if rover_x is None else float(rover_x)
        ry = 0.44 if rover_y is None else float(rover_y)
        rz = 0.0 if rover_z is None else float(rover_z)
        ryaw = 0.0 if rover_yaw_deg is None else float(rover_yaw_deg)

        is_avoiding_now = nav_state in (
            "OBSTACLE_DETECTED",
            "EVALUATE_ALTERNATIVE_PATHS",
            "AVOID_LEFT",
            "AVOID_RIGHT",
            "REVERSE",
            "RECOVER",
        )
        action_label = f"{nav_state} ({command})" if is_avoiding_now else "MONITORING"

        newly_touched: list[HazardRecord] = []

        for bx in boxes:
            dist_m = float(bx.get("distance_m", 99.0))
            if dist_m > 16.0 or dist_m < 0.8:
                continue
            lat_y = float(bx.get("lateral_y_m", 0.0))
            est_h = float(bx.get("est_height_m", 0.0))
            kind = str(bx.get("kind", "small_rock"))
            severity = str(bx.get("severity", "MEDIUM"))
            confidence = float(bx.get("confidence", 0.65))

            # Rover Native Frame: +X forward, +Y right, +Z down (ground at ~+0.42 below chassis center)
            z_down = 0.42 - est_h
            wx, wy, wz = rover_local_to_unity_world(dist_m, lat_y, z_down, rx, ry, rz, ryaw)

            # Match against existing tracked hazards within cluster_radius_m
            matched: HazardRecord | None = None
            best_d = self.cluster_radius_m
            fam = self._type_family(kind)
            for rec in self.records:
                if self._type_family(rec.hazard_type) != fam:
                    continue
                d_xz = math.hypot(rec.estimated_world_xyz[0] - wx, rec.estimated_world_xyz[2] - wz)
                if d_xz < best_d:
                    best_d = d_xz
                    matched = rec

            if matched is not None:
                # Smooth world estimate gently toward new sighting
                w_old = min(matched.sightings, 8)
                matched.estimated_world_xyz = [
                    round((matched.estimated_world_xyz[0] * w_old + wx) / (w_old + 1), 2),
                    round((matched.estimated_world_xyz[1] * w_old + wy) / (w_old + 1), 2),
                    round((matched.estimated_world_xyz[2] * w_old + wz) / (w_old + 1), 2),
                ]
                matched.estimated_rover_xyz = [round(dist_m, 2), round(lat_y, 2), round(z_down, 2)]
                matched.distance_m = round(dist_m, 2)
                matched.confidence = round(max(matched.confidence, confidence), 2)
                if severity in ("CRITICAL", "HIGH") and matched.severity in ("LOW", "MEDIUM"):
                    matched.severity = severity
                matched.last_seen_at = ts
                matched.sightings += 1
                if is_avoiding_now and dist_m < 7.0:
                    matched.status = "AVOIDING"
                    matched.avoidance_action = action_label
                newly_touched.append(matched)
                self.latest_hazard_id = matched.hazard_id
            else:
                if len(self.records) >= self.max_records:
                    continue
                hid = f"HAZ-{self._next_id:04d}"
                self._next_id += 1
                rec = HazardRecord(
                    hazard_id=hid,
                    hazard_type=kind,
                    coordinate_frame=COORDINATE_FRAME_LABEL,
                    estimated_world_xyz=[wx, wy, wz],
                    estimated_rover_xyz=[round(dist_m, 2), round(lat_y, 2), round(z_down, 2)],
                    distance_m=round(dist_m, 2),
                    severity=severity,
                    confidence=round(confidence, 2),
                    first_detected_at=ts,
                    last_seen_at=ts,
                    avoidance_action=action_label if (is_avoiding_now and dist_m < 7.0) else "DETECTED_ON_SCAN",
                    status="AVOIDING" if (is_avoiding_now and dist_m < 7.0) else "DETECTED",
                    sightings=1,
                )
                self.records.append(rec)
                newly_touched.append(rec)
                self.latest_hazard_id = hid

        # Lifecycle transitions: mark hazards AVOIDED once rover clears or passes them safely
        rad = math.radians(ryaw)
        fwd_x, fwd_z = math.sin(rad), math.cos(rad)
        for rec in self.records:
            dx = rec.estimated_world_xyz[0] - rx
            dz = rec.estimated_world_xyz[2] - rz
            along_fwd = dx * fwd_x + dz * fwd_z
            dist_now = math.hypot(dx, dz)

            if rec.status == "AVOIDING":
                if nav_state in ("RESUME_EXPLORATION", "EXPLORE", "NAVIGATE_TO_WAYPOINT", "NEXT_WAYPOINT", "REGION_COMPLETE", "MISSION_COMPLETE"):
                    if along_fwd < 1.5 or dist_now > 5.5 or rec not in newly_touched:
                        rec.status = "AVOIDED"
            elif rec.status == "DETECTED":
                if along_fwd < -1.2 and dist_now > 2.0:
                    rec.status = "AVOIDED"
                    if rec.avoidance_action == "DETECTED_ON_SCAN":
                        rec.avoidance_action = "PASSED_SAFELY"

        return newly_touched

    def get_latest(self) -> HazardRecord | None:
        if not self.records:
            return None
        if self.latest_hazard_id:
            for r in reversed(self.records):
                if r.hazard_id == self.latest_hazard_id:
                    return r
        return self.records[-1]

    def summary(self) -> dict:
        latest = self.get_latest()
        avoided = sum(1 for r in self.records if r.status == "AVOIDED")
        avoiding = sum(1 for r in self.records if r.status == "AVOIDING")
        detected = sum(1 for r in self.records if r.status == "DETECTED")
        return {
            "coordinate_frame": COORDINATE_FRAME_LABEL,
            "total_detected": len(self.records),
            "status_counts": {
                "DETECTED": detected,
                "AVOIDING": avoiding,
                "AVOIDED": avoided,
            },
            "latest_hazard": asdict(latest) if latest is not None else None,
            "recent_hazards": [asdict(r) for r in self.records[-8:]],
        }

    def all_dicts(self) -> list[dict]:
        return [asdict(r) for r in self.records]

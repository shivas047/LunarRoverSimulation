"""
rover_ai/coverage_planner.py
============================
Full Lunar Surface Autonomous Exploration & Coverage Planner built directly from
the 16 validated reconstructed LuSNAR terrain chunks (.lmesh collider meshes +
terrain_manifest.json).

Capabilities:
  - Loads all 16 reconstructed chunk colliders once and caches a fast 0.5 m exact
    barycentric surface height, slope, and chunk-ID map (O(1) runtime lookups).
  - Computes true world-space boundaries & non-rectangular frustum-wedge footprint
    strictly on the actual reconstructed LuSNAR surface (never an artificial plane).
  - Partitions the surface into configurable exploration cells (default 4.0 m,
    adapted to rover dimensions ~1.5x1.6 m and turning radius) with cell states:
        OUTSIDE | UNEXPLORED | IN_PROGRESS | EXPLORED | BLOCKED
  - Runs BFS reachability from spawn so disconnected islands & steep LuSNAR boulder
    cliffs are honestly marked BLOCKED rather than falsely claimed reachable.
  - Generates a systematic serpentine (boustrophedon/lawnmower) exploration route
    grouped into named terrain regions across all accessible chunks.
  - Supports dynamic replanning when a waypoint becomes blocked or unreachable.
  - Renders a fast (< 2 ms) top-down exploration map image for the Unity dashboard.
  - Exports mission summary JSON, exploration path CSV, and hazard history CSV.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import struct
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Exploration visitation states
CELL_OUTSIDE = "OUTSIDE"
CELL_UNEXPLORED = "UNEXPLORED"
CELL_IN_PROGRESS = "IN_PROGRESS"
CELL_EXPLORED = "EXPLORED"
CELL_BLOCKED = "BLOCKED"

# Terrain-aware occupancy & traversability classes (UNKNOWN is never treated as confirmed SAFE)
TRAV_SAFE = "SAFE"
TRAV_CAUTION = "CAUTION"
TRAV_BLOCKED = "BLOCKED"
TRAV_UNKNOWN = "UNKNOWN"

_PYTHON_AI_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_export_dir() -> Path:
    env_dir = os.environ.get("LUNAR_TERRAIN_EXPORT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        _PYTHON_AI_ROOT / "data" / "LunarTerrain",
        _PYTHON_AI_ROOT.parent / "Assets" / "Data" / "LunarTerrain",
        Path(r"C:\LunarData\UnityExport\LunarTerrain"),
    ):
        if (cand / "terrain_manifest.json").exists():
            return cand
    return _PYTHON_AI_ROOT / "data" / "LunarTerrain"


DEFAULT_EXPORT_DIR = _resolve_default_export_dir()
DEFAULT_REPORTS_DIR = _PYTHON_AI_ROOT / "logs" / "mission_reports"


@dataclass
class CoverageConfig:
    cell_size_m: float = 4.0               # adapted to 1.5m rover width & ~2.0m arc turning radius
    surface_res_m: float = 0.5             # cached raster resolution for exact triangle surface queries
    min_cell_surface_ratio: float = 0.22   # below this -> UNKNOWN (never treated as confirmed safe)
    safe_cell_surface_ratio: float = 0.45  # >= 45% confirmed mesh scan required for SAFE (0.22..0.45 -> CAUTION)
    boundary_margin_m: float = 0.90        # minimum safe inset from mesh edge for waypoints
    caution_slope_deg: float = 11.0        # slope threshold transitioning SAFE -> CAUTION
    max_cell_slope_deg: float = 24.0       # p90 slope above which cell is marked BLOCKED
    caution_roughness_m: float = 0.13      # elevation std-dev transitioning SAFE -> CAUTION
    caution_relief_m: float = 0.36         # height relief transitioning SAFE -> CAUTION
    max_cell_relief_m: float = 0.72        # local height relief above which cell is marked BLOCKED (boulders/cliffs)
    max_traversable_y_m: float = 1.45      # high boulder peaks (>1.45m above datum) are non-traversable
    waypoint_reach_radius_m: float = 2.05  # strictly gated by physical 4m x 4m cell-bounds entry -> 0% outside sweeps, zero edge-nose collisions!
    coverage_sweep_radius_m: float = 1.85  # fallback reach inside edge-inset cells (primary check is exact 4x4m cell bounds)
    flat_strip_max_spacing_m: float = 8.2  # adaptive spacing ONLY across confirmed SAFE flat rows (rover physically passes through intermediate cell)
    flat_strip_max_slope_deg: float = 10.5 # slope limit to coalesce flat SAFE waypoints
    flat_strip_max_relief_m: float = 0.34  # height relief limit to coalesce flat SAFE waypoints
    lookahead_dist_m: float = 3.1          # Pure-Pursuit path tracking lookahead distance (m)
    # Cost-based A* path planning weights
    astar_weight_slope: float = 0.55
    astar_weight_roughness: float = 0.45
    astar_weight_obstacle: float = 2.40
    astar_weight_pothole: float = 3.00
    astar_weight_turn: float = 1.25
    astar_unexplored_factor: float = 0.85  # <= 1.0 discount favoring unexplored SAFE cells (admissible heuristic = 0.85 * eucl)
    max_waypoint_fail_attempts: int = 4    # recovery/avoidance failures near waypoint before marking BLOCKED
    max_waypoint_stall_ticks: int = 65     # ticks without progress before replanning


@dataclass
class ExplorationCell:
    cell_id: int
    row: int
    col: int
    center_x: float
    center_z: float
    waypoint_x: float
    waypoint_z: float
    surface_y: float
    max_slope_deg: float
    relief_m: float
    surface_ratio: float
    chunk_name: str
    region_id: int
    region_name: str
    # Terrain-aware occupancy & traversability properties
    roughness_m: float = 0.0
    obstacle_presence: float = 0.0
    pothole_risk: float = 0.0
    edge_margin_m: float = 0.0
    traversability_cost: float = 999.0
    traversability_class: str = TRAV_UNKNOWN
    initial_traversability_class: str = TRAV_UNKNOWN
    initial_obstacle_presence: float = 0.0
    initial_pothole_risk: float = 0.0
    initial_traversability_cost: float = 999.0
    # Exploration status
    state: str = CELL_OUTSIDE
    initial_state: str = CELL_OUTSIDE
    block_reason: str = ""
    visits: int = 0


def _read_lmesh_vertices_tris(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"LMES":
        raise ValueError(f"Invalid .lmesh file: {path}")
    n_verts, n_tris, flags = struct.unpack_from("<III", data, 8)
    off = 20
    verts = np.frombuffer(data, dtype=np.float32, count=n_verts * 3, offset=off).reshape(n_verts, 3).copy()
    off += n_verts * 12
    if flags & 1:
        off += n_verts * 12  # skip normals
    if flags & 2:
        off += n_verts * 4   # skip RGBA32 colors
    tris = np.frombuffer(data, dtype=np.uint32, count=n_tris * 3, offset=off).reshape(n_tris, 3).copy()
    return verts, tris


def _region_for_z(z: float) -> tuple[int, str]:
    if z < 10.0:
        return 1, "Region 1: Near-Field Regolith"
    if z < 24.0:
        return 2, "Region 2: Mid-Field Plain"
    if z < 38.0:
        return 3, "Region 3: Far-Field Basin"
    return 4, "Region 4: Boulder Field Rim"


class TerrainCoveragePlanner:
    """Systematic full-surface lunar coverage planner grounded on reconstructed LuSNAR chunks."""

    def __init__(
        self,
        export_dir: Path | str = DEFAULT_EXPORT_DIR,
        config: CoverageConfig = CoverageConfig(),
        spawn_xz: tuple[float, float] = (0.0, 3.0),
    ) -> None:
        self.export_dir = Path(export_dir)
        self.cfg = config
        self.spawn_xz = (float(spawn_xz[0]), float(spawn_xz[1]))

        self.manifest: dict = {}
        self.chunk_names: list[str] = []
        self.bounds_min = np.zeros(3, dtype=np.float32)
        self.bounds_max = np.zeros(3, dtype=np.float32)

        # Cached 0.5 m rasterized reconstructed surface
        self._res = float(config.surface_res_m)
        self._ox = 0.0
        self._oz = 0.0
        self._sw = 0
        self._sh = 0
        self._surf_mask = np.zeros((1, 1), dtype=bool)
        self._macro_surf_mask = np.zeros((1, 1), dtype=bool)
        self._surf_y = np.zeros((1, 1), dtype=np.float32)
        self._surf_slope = np.zeros((1, 1), dtype=np.float32)
        self._surf_chunk = np.full((1, 1), -1, dtype=np.int16)
        self._dist_to_edge_m = np.zeros((1, 1), dtype=np.float32)

        # Grid & serpentine route
        self.n_rows = 0
        self.n_cols = 0
        self.grid_origin_x = 0.0
        self.grid_origin_z = 0.0
        self.cells: list[ExplorationCell] = []
        self._grid: dict[tuple[int, int], ExplorationCell] = {}
        self._neighbors: dict[int, list[int]] = {}
        self._initial_route_ids: list[int] = []
        self.route_ids: list[int] = []
        self.current_route_idx: int = 0
        self.active_cell_id: int | None = None
        self._transit_queue: deque[int] = deque()
        # Active A* planned route & path-tracking diagnostics
        self.active_astar_path: list[int] = []
        self.active_path_points: list[tuple[float, float]] = []
        self.path_planning_state: str = "ASTAR_READY"
        self.astar_plans_count: int = 0
        self.last_astar_cost: float = 0.0
        self.last_lookahead_xz: tuple[float, float] | None = None
        self.last_cross_track_error_m: float = 0.0
        self.last_heading_error_deg: float = 0.0
        self._last_visited_cell_id: int | None = None
        self.repeated_cell_visits: int = 0
        self._planned_route_length_m: float = 0.0

        # Mission runtime telemetry
        self.mission_status: str = "ACTIVE"
        self.mission_started_at: str = ""
        self.mission_completed_at: str | None = None
        self.distance_travelled_m: float = 0.0
        self.last_pose_xz: tuple[float, float] | None = None
        self.path_history: list[dict] = []
        self.visited_chunks: set[str] = set()
        self.completed_regions: set[int] = set()
        self.waypoints_completed: int = 0
        self.replans_count: int = 0
        self._wp_best_dist: float = 1e9
        self._wp_stall_ticks: int = 0
        self._wp_fail_attempts: int = 0
        self._exported_files: dict[str, str] = {}

        # Region timing & transition telemetry
        self._clock_s: float = 0.0
        self._last_wall_mono: float | None = None
        self._active_region_id: int = 1
        self._region_started_s: dict[int, float] = {}
        self._region_completed_s: dict[int, float] = {}
        self._region_durations_s: dict[int, float] = {}
        self._transition_active: bool = False
        self._transition_from_region: int | None = None
        self._transition_to_region: int | None = None
        self._transition_started_s: float = 0.0
        self._last_transition_duration_s: float = 0.0
        self._transition_history: list[dict] = []

        # Cached base top-down map canvas (320x320 RGB) + dirty-cached cell/route layer
        self._map_size = 320
        self._map_base_rgb = np.zeros((self._map_size, self._map_size, 3), dtype=np.uint8)
        self._map_cells_rgb = np.zeros((self._map_size, self._map_size, 3), dtype=np.uint8)
        self._map_dirty: bool = True
        self._map_pad = 16
        self._map_scale = 1.0
        self._map_x0 = 0.0
        self._map_z0 = 0.0

        self._load_and_build_surface_cache()
        self._build_exploration_grid()
        self._prerender_base_map()
        self.reset_mission()

    # -------------------------------------------------------------------------
    # 1. Load 16 reconstructed .lmesh colliders once & build 0.5 m exact surface
    # -------------------------------------------------------------------------
    def _load_and_build_surface_cache(self) -> None:
        manifest_path = self.export_dir / "terrain_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Terrain manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = self.manifest.get("chunks", [])
        if not chunks:
            raise ValueError("Terrain manifest contains no chunks.")

        self.chunk_names = [c["name"] for c in chunks]

        # Fast disk cache of the rasterized 0.5 m exact triangle surface (invalidated if manifest changes)
        cache_path = self.export_dir / f"surface_cache_{int(round(self._res * 100))}cm.npz"
        manifest_sig = f"{self.manifest.get('generated', '')}|{len(chunks)}|{self._res:.3f}"
        if cache_path.exists():
            try:
                z = np.load(cache_path, allow_pickle=False)
                if str(z["sig"].item()) == manifest_sig:
                    self.bounds_min = z["bounds_min"].astype(np.float32)
                    self.bounds_max = z["bounds_max"].astype(np.float32)
                    self._ox = float(z["ox"].item())
                    self._oz = float(z["oz"].item())
                    self._sw = int(z["sw"].item())
                    self._sh = int(z["sh"].item())
                    self._surf_mask = z["surf_mask"].astype(bool)
                    self._macro_surf_mask = z["macro_surf_mask"].astype(bool)
                    self._surf_y = z["surf_y"].astype(np.float32)
                    self._surf_slope = z["surf_slope"].astype(np.float32)
                    self._surf_chunk = z["surf_chunk"].astype(np.int16)
                    self._dist_to_edge_m = z["dist_to_edge_m"].astype(np.float32)
                    return
            except Exception:
                pass

        all_chunks_data = []
        vmin = np.array([1e9, 1e9, 1e9], dtype=np.float32)
        vmax = np.array([-1e9, -1e9, -1e9], dtype=np.float32)

        for cid, entry in enumerate(chunks):
            col_path = self.export_dir / entry["collider_lmesh"]
            verts, tris = _read_lmesh_vertices_tris(col_path)
            vmin = np.minimum(vmin, verts.min(axis=0))
            vmax = np.maximum(vmax, verts.max(axis=0))
            all_chunks_data.append((cid, verts, tris))

        self.bounds_min = vmin
        self.bounds_max = vmax

        # Build 0.5 m raster covering [vmin.x - 1, vmax.x + 1] x [vmin.z - 1, vmax.z + 1]
        self._ox = float(math.floor(vmin[0] - 1.0))
        self._oz = float(math.floor(vmin[2] - 1.0))
        self._sw = int(math.ceil((vmax[0] + 1.0 - self._ox) / self._res)) + 1
        self._sh = int(math.ceil((vmax[2] + 1.0 - self._oz) / self._res)) + 1

        surf_mask = np.zeros((self._sh, self._sw), dtype=bool)
        surf_y = np.full((self._sh, self._sw), -1e6, dtype=np.float32)
        surf_slope = np.zeros((self._sh, self._sw), dtype=np.float32)
        surf_chunk = np.full((self._sh, self._sw), -1, dtype=np.int16)

        inv_res = 1.0 / self._res

        for cid, verts, tris in all_chunks_data:
            p0 = verts[tris[:, 0]]
            p1 = verts[tris[:, 1]]
            p2 = verts[tris[:, 2]]

            # Face normals & slope angle relative to Unity +Y up
            e1 = p1 - p0
            e2 = p2 - p0
            normals = np.cross(e1, e2)
            n_len = np.linalg.norm(normals, axis=1)
            valid_n = n_len > 1e-8
            ny = np.zeros(len(tris), dtype=np.float32)
            ny[valid_n] = np.clip(np.abs(normals[valid_n, 1] / n_len[valid_n]), 0.0, 1.0)
            tri_slope = np.rad2deg(np.arccos(ny)).astype(np.float32)

            # 2D X-Z triangle bounding boxes in raster pixel indices
            x0, z0 = p0[:, 0], p0[:, 2]
            x1, z1 = p1[:, 0], p1[:, 2]
            x2, z2 = p2[:, 0], p2[:, 2]
            y0, y1, y2 = p0[:, 1], p1[:, 1], p2[:, 1]

            min_ix = np.clip(np.floor((np.minimum(np.minimum(x0, x1), x2) - self._ox) * inv_res).astype(np.int32), 0, self._sw - 1)
            max_ix = np.clip(np.ceil((np.maximum(np.maximum(x0, x1), x2) - self._ox) * inv_res).astype(np.int32), 0, self._sw - 1)
            min_iz = np.clip(np.floor((np.minimum(np.minimum(z0, z1), z2) - self._oz) * inv_res).astype(np.int32), 0, self._sh - 1)
            max_iz = np.clip(np.ceil((np.maximum(np.maximum(z0, z1), z2) - self._oz) * inv_res).astype(np.int32), 0, self._sh - 1)

            denom = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2)

            for t in range(len(tris)):
                den = float(denom[t])
                if abs(den) < 1e-7:
                    continue
                ix0, ix1 = int(min_ix[t]), int(max_ix[t])
                iz0, iz1 = int(min_iz[t]), int(max_iz[t])
                xs = self._ox + (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5) * self._res
                zs = self._oz + (np.arange(iz0, iz1 + 1, dtype=np.float32) + 0.5) * self._res
                gx, gz = np.meshgrid(xs, zs)

                w0 = ((z1[t] - z2[t]) * (gx - x2[t]) + (x2[t] - x1[t]) * (gz - z2[t])) / den
                w1 = ((z2[t] - z0[t]) * (gx - x2[t]) + (x0[t] - x2[t]) * (gz - z2[t])) / den
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                if not np.any(inside):
                    continue

                yy = w0 * y0[t] + w1 * y1[t] + w2 * y2[t]
                sub_mask = surf_mask[iz0:iz1 + 1, ix0:ix1 + 1]
                sub_y = surf_y[iz0:iz1 + 1, ix0:ix1 + 1]
                sub_s = surf_slope[iz0:iz1 + 1, ix0:ix1 + 1]
                sub_c = surf_chunk[iz0:iz1 + 1, ix0:ix1 + 1]

                # Take highest surface triangle at (x, z) so boulders/surface tops are captured
                upd = inside & ((~sub_mask) | (yy > sub_y))
                if np.any(upd):
                    sub_mask[upd] = True
                    sub_y[upd] = yy[upd]
                    sub_s[upd] = tri_slope[t]
                    sub_c[upd] = cid

        self._surf_mask = surf_mask
        self._surf_y = np.where(surf_mask, surf_y, 0.0).astype(np.float32)
        self._surf_slope = surf_slope
        self._surf_chunk = surf_chunk

        # Close tiny (< 1.5m) single-camera occlusion pinholes when computing the macro outer-boundary
        # distance transform so the rover doesn't treat a 0.5m micro-slit as an off-terrain cliff!
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        macro_surf = cv2.morphologyEx(surf_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
        dist_px = cv2.distanceTransform(macro_surf, cv2.DIST_L2, 5)
        self._dist_to_edge_m = (dist_px * self._res).astype(np.float32)
        self._macro_surf_mask = macro_surf > 0

        try:
            np.savez_compressed(
                cache_path,
                sig=np.array(manifest_sig),
                bounds_min=self.bounds_min,
                bounds_max=self.bounds_max,
                ox=np.array(self._ox),
                oz=np.array(self._oz),
                sw=np.array(self._sw),
                sh=np.array(self._sh),
                surf_mask=self._surf_mask,
                macro_surf_mask=self._macro_surf_mask,
                surf_y=self._surf_y,
                surf_slope=self._surf_slope,
                surf_chunk=self._surf_chunk,
                dist_to_edge_m=self._dist_to_edge_m,
            )
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # 2. Fast O(1) Surface & Boundary Queries
    # -------------------------------------------------------------------------
    def _world_to_surf_idx(self, x: float, z: float) -> tuple[int, int] | None:
        ix = int(math.floor((x - self._ox) / self._res))
        iz = int(math.floor((z - self._oz) / self._res))
        if 0 <= ix < self._sw and 0 <= iz < self._sh:
            return iz, ix
        return None

    def is_on_terrain(self, x: float, z: float, min_edge_margin_m: float = 0.0) -> bool:
        idx = self._world_to_surf_idx(x, z)
        if idx is None:
            return False
        iz, ix = idx
        if not self._macro_surf_mask[iz, ix]:
            return False
        return float(self._dist_to_edge_m[iz, ix]) >= min_edge_margin_m

    def is_segment_on_terrain(
        self,
        x0: float,
        z0: float,
        x1: float,
        z1: float,
        min_edge_margin_m: float = 0.45,
        max_slope_deg: float = 28.0,
    ) -> bool:
        """Verify every 0.5 m sample along straight segment (x0,z0)->(x1,z1) stays on safe reconstructed terrain."""
        dist = math.hypot(x1 - x0, z1 - z0)
        steps = max(2, int(math.ceil(dist / 0.5)))
        for k in range(steps + 1):
            t = k / float(steps)
            px = x0 + (x1 - x0) * t
            pz = z0 + (z1 - z0) * t
            info = self.get_surface_info(px, pz)
            if (not info["on_terrain"]) or info["edge_margin_m"] < min_edge_margin_m or info["slope_deg"] > max_slope_deg:
                return False
        return True

    def get_surface_info(self, x: float, z: float) -> dict:
        idx = self._world_to_surf_idx(x, z)
        if idx is None:
            return {"on_terrain": False, "surface_y": 0.0, "slope_deg": 90.0, "edge_margin_m": 0.0, "chunk_name": "OUTSIDE"}
        iz, ix = idx
        on_t = bool(self._macro_surf_mask[iz, ix])
        cid = int(self._surf_chunk[iz, ix])
        if on_t and cid < 0:
            y0, y1 = max(0, iz - 1), min(self._sh, iz + 2)
            x0, x1 = max(0, ix - 1), min(self._sw, ix + 2)
            sub_m = self._surf_mask[y0:y1, x0:x1]
            if np.any(sub_m):
                sy = float(np.median(self._surf_y[y0:y1, x0:x1][sub_m]))
                ss = float(np.median(self._surf_slope[y0:y1, x0:x1][sub_m]))
                cs = self._surf_chunk[y0:y1, x0:x1][sub_m]
                cid = int(cs[0]) if len(cs) else 0
                return {
                    "on_terrain": True,
                    "surface_y": round(sy, 3),
                    "slope_deg": round(ss, 1),
                    "edge_margin_m": round(float(self._dist_to_edge_m[iz, ix]), 2),
                    "chunk_name": self.chunk_names[cid] if 0 <= cid < len(self.chunk_names) else "lunar_chunk_00",
                }
        cname = self.chunk_names[cid] if (on_t and 0 <= cid < len(self.chunk_names)) else "OUTSIDE"
        return {
            "on_terrain": on_t,
            "surface_y": round(float(self._surf_y[iz, ix]), 3) if on_t else 0.0,
            "slope_deg": round(float(self._surf_slope[iz, ix]), 1) if on_t else 90.0,
            "edge_margin_m": round(float(self._dist_to_edge_m[iz, ix]), 2),
            "chunk_name": cname,
        }

    def is_approaching_boundary(
        self,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float,
        lookahead_m: float = 1.9,
        min_margin_m: float = 0.55,
    ) -> bool:
        rad = math.radians(rover_yaw_deg)
        for d in (0.9, lookahead_m):
            px = rover_x + math.sin(rad) * d
            pz = rover_z + math.cos(rad) * d
            if not self.is_on_terrain(px, pz, min_edge_margin_m=min_margin_m):
                return True
        return False

    def best_inward_turn_direction(self, rover_x: float, rover_z: float, rover_yaw_deg: float) -> str:
        """Choose LEFT or RIGHT turn that leads deeper onto reconstructed terrain."""
        best_dir = "LEFT"
        best_score = -1e9
        for direction, delta in (("LEFT", -45.0), ("RIGHT", 45.0)):
            rad = math.radians(rover_yaw_deg + delta)
            score = 0.0
            for d in (1.5, 3.0, 5.0):
                px = rover_x + math.sin(rad) * d
                pz = rover_z + math.cos(rad) * d
                info = self.get_surface_info(px, pz)
                if info["on_terrain"]:
                    score += 2.0 + min(info["edge_margin_m"], 4.0)
                else:
                    score -= 4.0
            if score > best_score:
                best_score = score
                best_dir = direction
        return best_dir

    def get_local_terrain_difficulty(
        self,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float,
    ) -> dict:
        """Fast O(1) assessment of local + 3m lookahead terrain slope, edge margin & flatness."""
        rad = math.radians(rover_yaw_deg)
        fx, fz = math.sin(rad), math.cos(rad)
        max_slope = 0.0
        min_edge = 99.0
        ys = []
        for d in (0.0, 1.5, 3.0):
            info = self.get_surface_info(rover_x + fx * d, rover_z + fz * d)
            if not info["on_terrain"]:
                min_edge = 0.0
                max_slope = max(max_slope, 30.0)
            else:
                max_slope = max(max_slope, info["slope_deg"])
                min_edge = min(min_edge, info["edge_margin_m"])
                ys.append(info["surface_y"])
        relief = (max(ys) - min(ys)) if len(ys) >= 2 else 0.0
        flat_safe = (max_slope <= 9.0) and (relief <= 0.25) and (min_edge >= 2.0)
        return {
            "max_slope_deg": round(max_slope, 1),
            "lookahead_relief_m": round(relief, 3),
            "min_edge_margin_m": round(min_edge, 2),
            "is_flat_safe": flat_safe,
        }

    def _recompute_cell_traversability(self, cell: ExplorationCell) -> None:
        """Compute cell traversability class (SAFE | CAUTION | BLOCKED | UNKNOWN) and scalar cost."""
        cfg = self.cfg
        if cell.state == CELL_OUTSIDE or cell.surface_ratio < cfg.min_cell_surface_ratio:
            cell.traversability_class = TRAV_UNKNOWN
            cell.traversability_cost = 999.0
            return
        if (
            cell.state == CELL_BLOCKED
            or cell.max_slope_deg > cfg.max_cell_slope_deg
            or cell.relief_m > cfg.max_cell_relief_m
            or cell.surface_y > cfg.max_traversable_y_m
            or cell.obstacle_presence >= 0.85
            or cell.pothole_risk >= 0.78
        ):
            cell.traversability_class = TRAV_BLOCKED
            cell.traversability_cost = 999.0
            return

        is_caution = (
            cell.surface_ratio < cfg.safe_cell_surface_ratio
            or cell.max_slope_deg > cfg.caution_slope_deg
            or cell.roughness_m > cfg.caution_roughness_m
            or cell.relief_m > cfg.caution_relief_m
            or cell.edge_margin_m < 1.15
            or cell.obstacle_presence >= 0.20
            or cell.pothole_risk >= 0.22
        )
        slope_term = cfg.astar_weight_slope * ((cell.max_slope_deg / 12.0) ** 2)
        rough_term = cfg.astar_weight_roughness * (cell.roughness_m / max(cfg.caution_roughness_m, 0.05))
        obs_term = cfg.astar_weight_obstacle * cell.obstacle_presence
        pot_term = cfg.astar_weight_pothole * cell.pothole_risk
        edge_term = 0.45 if cell.edge_margin_m < 1.15 else 0.0
        sparse_term = 0.55 if cell.surface_ratio < cfg.safe_cell_surface_ratio else 0.0
        cell.traversability_class = TRAV_CAUTION if is_caution else TRAV_SAFE
        cell.traversability_cost = round(1.0 + slope_term + rough_term + obs_term + pot_term + edge_term + sparse_term, 3)

    # -------------------------------------------------------------------------
    # 3. Terrain-Aware Occupancy/Traversability Grid, Reachability & Route
    # -------------------------------------------------------------------------
    def _build_exploration_grid(self) -> None:
        cs = float(self.cfg.cell_size_m)
        self.grid_origin_x = float(math.floor(self.bounds_min[0] / cs) * cs)
        self.grid_origin_z = float(math.floor(self.bounds_min[2] / cs) * cs)
        self.n_cols = int(math.ceil((self.bounds_max[0] - self.grid_origin_x) / cs))
        self.n_rows = int(math.ceil((self.bounds_max[2] - self.grid_origin_z) / cs))

        self.cells = []
        self._grid = {}
        cid_counter = 0

        for r in range(self.n_rows):
            z0 = self.grid_origin_z + r * cs
            z1 = z0 + cs
            cz = 0.5 * (z0 + z1)
            iz0 = max(0, int(math.floor((z0 - self._oz) / self._res)))
            iz1 = min(self._sh, int(math.ceil((z1 - self._oz) / self._res)))

            for c in range(self.n_cols):
                x0 = self.grid_origin_x + c * cs
                x1 = x0 + cs
                cx = 0.5 * (x0 + x1)
                ix0 = max(0, int(math.floor((x0 - self._ox) / self._res)))
                ix1 = min(self._sw, int(math.ceil((x1 - self._ox) / self._res)))

                sub_m = self._surf_mask[iz0:iz1, ix0:ix1]
                total_px = max(sub_m.size, 1)
                n_valid = int(np.count_nonzero(sub_m))
                surf_ratio = n_valid / float(total_px)

                reg_id, reg_name = _region_for_z(cz)
                cell = ExplorationCell(
                    cell_id=cid_counter,
                    row=r,
                    col=c,
                    center_x=round(cx, 2),
                    center_z=round(cz, 2),
                    waypoint_x=round(cx, 2),
                    waypoint_z=round(cz, 2),
                    surface_y=0.0,
                    max_slope_deg=0.0,
                    relief_m=0.0,
                    surface_ratio=round(surf_ratio, 3),
                    chunk_name="OUTSIDE",
                    region_id=reg_id,
                    region_name=reg_name,
                    traversability_class=TRAV_UNKNOWN,
                    initial_traversability_class=TRAV_UNKNOWN,
                    state=CELL_OUTSIDE,
                    initial_state=CELL_OUTSIDE,
                )

                if surf_ratio >= self.cfg.min_cell_surface_ratio and n_valid > 0:
                    sub_y = self._surf_y[iz0:iz1, ix0:ix1]
                    sub_s = self._surf_slope[iz0:iz1, ix0:ix1]
                    sub_d = self._dist_to_edge_m[iz0:iz1, ix0:ix1]
                    sub_ch = self._surf_chunk[iz0:iz1, ix0:ix1]

                    ys = sub_y[sub_m]
                    ss = sub_s[sub_m]
                    chs = sub_ch[sub_m]

                    y_med = float(np.median(ys))
                    y_p05 = float(np.percentile(ys, 5))
                    y_p95 = float(np.percentile(ys, 95))
                    relief = y_p95 - y_p05
                    roughness = float(np.std(ys))
                    slope_p90 = float(np.percentile(ss, 90))
                    # Depression / pothole concavity risk directly from reconstructed surface relief below median
                    dep_depth = max(0.0, y_med - y_p05)
                    pothole_risk = float(np.clip((dep_depth - 0.14) / 0.35, 0.0, 1.0))
                    # Static boulder / protrusion presence above local cell median
                    protrusion = max(0.0, y_p95 - y_med)
                    obs_pres = float(np.clip((protrusion - 0.22) / 0.48, 0.0, 1.0))

                    vals, cnts = np.unique(chs[chs >= 0], return_counts=True)
                    dom_chunk = self.chunk_names[int(vals[int(np.argmax(cnts))])] if len(vals) > 0 else "lunar_chunk_00"

                    cell.surface_y = round(y_med, 3)
                    cell.max_slope_deg = round(slope_p90, 1)
                    cell.relief_m = round(relief, 3)
                    cell.roughness_m = round(roughness, 3)
                    cell.obstacle_presence = round(obs_pres, 3)
                    cell.pothole_risk = round(pothole_risk, 3)
                    cell.chunk_name = dom_chunk

                    # Find safe interior waypoint pixel strictly ON reconstructed surface
                    safe_px = sub_m & (sub_d >= self.cfg.boundary_margin_m) & (sub_s <= self.cfg.max_cell_slope_deg) & (sub_y <= self.cfg.max_traversable_y_m)
                    if not np.any(safe_px):
                        safe_px = sub_m & (sub_d >= 0.45)

                    if np.any(safe_px):
                        pzs, pxs = np.where(safe_px)
                        wxs = self._ox + (ix0 + pxs + 0.5) * self._res
                        wzs = self._oz + (iz0 + pzs + 0.5) * self._res
                        d2 = (wxs - cx) ** 2 + (wzs - cz) ** 2
                        best_k = int(np.argmin(d2))
                        wx, wz = float(wxs[best_k]), float(wzs[best_k])
                        wy = float(sub_y[pzs[best_k], pxs[best_k]])
                        cell.waypoint_x = round(wx, 2)
                        cell.waypoint_z = round(wz, 2)
                        cell.surface_y = round(wy, 3)
                        cell.edge_margin_m = round(float(sub_d[pzs[best_k], pxs[best_k]]), 2)

                        if slope_p90 > self.cfg.max_cell_slope_deg or relief > self.cfg.max_cell_relief_m or y_med > self.cfg.max_traversable_y_m:
                            cell.state = CELL_BLOCKED
                            cell.initial_state = CELL_BLOCKED
                            cell.obstacle_presence = 1.0
                            cell.block_reason = (
                                f"steep_or_boulder (slope={slope_p90:.1f}deg, relief={relief:.2f}m, y={y_med:.2f}m)"
                            )
                        else:
                            cell.state = CELL_UNEXPLORED
                            cell.initial_state = CELL_UNEXPLORED
                    else:
                        cell.state = CELL_BLOCKED
                        cell.initial_state = CELL_BLOCKED
                        cell.obstacle_presence = 1.0
                        cell.block_reason = "narrow_edge_margin"

                self._recompute_cell_traversability(cell)
                self.cells.append(cell)
                self._grid[(r, c)] = cell
                cid_counter += 1

        # Add static obstacle clearance buffer around BLOCKED boulders/cliffs & UNKNOWN voids
        # so A* keeps comfortable lateral clearance unless no wider corridor exists.
        for cell in self.cells:
            if cell.state != CELL_UNEXPLORED:
                continue
            adj_blocked = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb = self._grid.get((cell.row + dr, cell.col + dc))
                    if nb is not None and nb.state == CELL_BLOCKED:
                        adj_blocked += 1
            if adj_blocked > 0:
                cell.obstacle_presence = round(min(0.55, max(cell.obstacle_presence, 0.16 * adj_blocked)), 3)
                self._recompute_cell_traversability(cell)

        # Build traversable 8-neighbor adjacency graph verified strictly on reconstructed terrain
        self._neighbors = {c.cell_id: [] for c in self.cells}
        for cell in self.cells:
            if cell.state != CELL_UNEXPLORED:
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb = self._grid.get((cell.row + dr, cell.col + dc))
                    if nb is None or nb.state != CELL_UNEXPLORED:
                        continue
                    if self.is_segment_on_terrain(
                        cell.waypoint_x, cell.waypoint_z,
                        nb.waypoint_x, nb.waypoint_z,
                        min_edge_margin_m=0.40,
                        max_slope_deg=self.cfg.max_cell_slope_deg + 4.0,
                    ):
                        self._neighbors[cell.cell_id].append(nb.cell_id)

        # Reachability flood-fill from spawn cell so disconnected islands are honestly BLOCKED
        spawn_cell = self._find_nearest_traversable_cell(self.spawn_xz[0], self.spawn_xz[1])
        reachable_ids: set[int] = set()
        if spawn_cell is not None:
            q = deque([spawn_cell.cell_id])
            reachable_ids.add(spawn_cell.cell_id)
            while q:
                cur_id = q.popleft()
                for nid in self._neighbors[cur_id]:
                    if nid not in reachable_ids:
                        reachable_ids.add(nid)
                        q.append(nid)

        for cell in self.cells:
            if cell.state == CELL_UNEXPLORED and cell.cell_id not in reachable_ids:
                cell.state = CELL_BLOCKED
                cell.initial_state = CELL_BLOCKED
                cell.block_reason = "disconnected_unreachable_region"
                self._neighbors[cell.cell_id] = []
            self._recompute_cell_traversability(cell)
            cell.initial_traversability_class = cell.traversability_class
            cell.initial_obstacle_presence = cell.obstacle_presence
            cell.initial_pothole_risk = cell.pothole_risk
            cell.initial_traversability_cost = cell.traversability_cost

        # Build region-first boustrophedon route with adaptive flat-terrain waypoint spacing:
        # 1. Partition each row into contiguous on-terrain strips (split at boulders/voids).
        # 2. Complete all strips in the active region before selecting the nearest reachable
        #    unexplored region directly (no cross-region wandering).
        # 3. Coalesce collinear flat safe strips into smooth wider-spaced waypoints (up to
        #    flat_strip_max_spacing_m) while keeping all underlying 4m cells honestly UNEXPLORED
        #    until physically swept by the rover.
        strips_by_region: dict[int, list[list[int]]] = {}
        row_orig_strip_count: dict[int, int] = {}
        for r in range(self.n_rows):
            row_ids = [
                self._grid[(r, c)].cell_id
                for c in range(self.n_cols)
                if self._grid[(r, c)].state == CELL_UNEXPLORED
            ]
            if not row_ids:
                continue
            row_strips: list[list[int]] = []
            cur_strip = [row_ids[0]]
            for cid in row_ids[1:]:
                prev_id = cur_strip[-1]
                if cid in self._neighbors[prev_id]:
                    cur_strip.append(cid)
                else:
                    row_strips.append(cur_strip)
                    cur_strip = [cid]
            row_strips.append(cur_strip)
            row_orig_strip_count[r] = len(row_strips)
            for st in row_strips:
                reg_id = self.cells[st[0]].region_id
                strips_by_region.setdefault(reg_id, []).append(st)

        route: list[int] = []
        cur_id = spawn_cell.cell_id if spawn_cell is not None else None
        cur_reg = self.cells[cur_id].region_id if cur_id is not None else 1

        while any(strips_by_region.values()) and cur_id is not None:
            # If current region has remaining strips, finish it first; otherwise pick nearest unexplored region
            if not strips_by_region.get(cur_reg):
                cur_c = self.cells[cur_id]
                best_reg = None
                best_reg_cost = (10**9, 1e9)
                for rid, r_strips in strips_by_region.items():
                    if not r_strips:
                        continue
                    for st in r_strips:
                        for entry_id in (st[0], st[-1]):
                            ec = self.cells[entry_id]
                            direct = self.is_segment_on_terrain(
                                cur_c.waypoint_x, cur_c.waypoint_z,
                                ec.waypoint_x, ec.waypoint_z,
                                min_edge_margin_m=0.45,
                            )
                            hop_cost = 0 if direct else (len(self._bfs_path_to_nearest(cur_id, {entry_id})) or 9999)
                            dist_eucl = math.hypot(ec.waypoint_x - cur_c.waypoint_x, ec.waypoint_z - cur_c.waypoint_z)
                            cost = (0 if hop_cost <= 2 else hop_cost, dist_eucl)
                            if cost < best_reg_cost:
                                best_reg_cost = cost
                                best_reg = rid
                if best_reg is None:
                    break
                cur_reg = best_reg

            rem_in_reg = strips_by_region[cur_reg]
            min_r = min(self.cells[st[0]].row for st in rem_in_reg)
            min_r_strips = [st for st in rem_in_reg if self.cells[st[0]].row == min_r]
            # Strictly enforce row-by-row order ONLY on single-strip rows; on boulder-split rows
            # (row_orig_strip_count > 1), finish the entire connected prong cleanly before crossing voids!
            strict_single_row = (row_orig_strip_count.get(min_r, 1) == 1) and (len(min_r_strips) == 1)
            candidates = min_r_strips if strict_single_row else rem_in_reg

            best_st = None
            best_orient = False
            best_cost = (10**9, 10**9, 10**9, 1e9)
            cur_c = self.cells[cur_id]

            for st in candidates:
                row_idx = self.cells[st[0]].row
                row_step = abs(row_idx - cur_c.row)
                for rev in (False, True):
                    entry_id = st[-1] if rev else st[0]
                    ec = self.cells[entry_id]
                    direct = self.is_segment_on_terrain(
                        cur_c.waypoint_x, cur_c.waypoint_z,
                        ec.waypoint_x, ec.waypoint_z,
                        min_edge_margin_m=0.40,
                    )
                    if direct:
                        hop_cost = 0
                    else:
                        p = self._bfs_path_to_nearest(cur_id, {entry_id})
                        hop_cost = len(p) if p else 9999
                    dist_eucl = math.hypot(ec.waypoint_x - cur_c.waypoint_x, ec.waypoint_z - cur_c.waypoint_z)
                    same_prong_bonus = 0 if (direct and row_step <= 1 and dist_eucl <= 9.5) else 1
                    cost = (
                        same_prong_bonus,
                        0 if hop_cost <= 2 else hop_cost,
                        row_idx if strict_single_row else row_step,
                        dist_eucl,
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_st = st
                        best_orient = rev

            if best_st is None:
                break
            rem_in_reg.remove(best_st)
            ordered = list(reversed(best_st)) if best_orient else list(best_st)
            coalesced = self._coalesce_flat_strip(ordered)
            route.extend(coalesced)
            cur_id = coalesced[-1]

        self._initial_route_ids = route
        self._build_cached_route_polylines()

    def _coalesce_flat_strip(self, strip_ids: list[int]) -> list[int]:
        """Adaptive waypoint spacing: keep denser waypoints on sloped/rough/caution terrain and wider
        (up to flat_strip_max_spacing_m) smooth waypoints ONLY on confirmed SAFE flat regolith strips
        where the straight line physically passes through the interior of every intermediate cell."""
        if len(strip_ids) <= 2:
            return list(strip_ids)
        out = [strip_ids[0]]
        anchor_idx = 0
        n = len(strip_ids)
        while anchor_idx < n - 1:
            a_cell = self.cells[strip_ids[anchor_idx]]
            best_j = anchor_idx + 1
            for j in range(anchor_idx + 2, n):
                cand = self.cells[strip_ids[j]]
                dist = math.hypot(cand.waypoint_x - a_cell.waypoint_x, cand.waypoint_z - a_cell.waypoint_z)
                if dist > self.cfg.flat_strip_max_spacing_m:
                    break
                # Require ALL intermediate & endpoint cells along chord to be confirmed SAFE & flat
                span_cells = [self.cells[strip_ids[k]] for k in range(anchor_idx, j + 1)]
                flat_ok = all(
                    c.traversability_class == TRAV_SAFE
                    and c.max_slope_deg <= self.cfg.flat_strip_max_slope_deg
                    and c.relief_m <= self.cfg.flat_strip_max_relief_m
                    and c.obstacle_presence < 0.15
                    and c.pothole_risk < 0.15
                    for c in span_cells
                )
                if not flat_ok:
                    break
                if not self.is_segment_on_terrain(
                    a_cell.waypoint_x, a_cell.waypoint_z,
                    cand.waypoint_x, cand.waypoint_z,
                    min_edge_margin_m=0.65,
                    max_slope_deg=self.cfg.flat_strip_max_slope_deg + 2.5,
                ):
                    break
                # Strict collinearity (<= 0.55 m) ensures the rover physically enters every intermediate cell!
                seg_dx = cand.waypoint_x - a_cell.waypoint_x
                seg_dz = cand.waypoint_z - a_cell.waypoint_z
                seg_len = max(math.hypot(seg_dx, seg_dz), 1e-6)
                dev_ok = True
                for mid in span_cells[1:-1]:
                    cross = abs((mid.waypoint_x - a_cell.waypoint_x) * seg_dz - (mid.waypoint_z - a_cell.waypoint_z) * seg_dx) / seg_len
                    if cross > 0.55:
                        dev_ok = False
                        break
                if not dev_ok:
                    break
                best_j = j
            out.append(strip_ids[best_j])
            anchor_idx = best_j
        return out

    def _is_segment_traversable_safe(
        self,
        x0: float,
        z0: float,
        x1: float,
        z1: float,
        min_edge_margin_m: float = 0.55,
        avoid_caution_hazards: bool = True,
    ) -> bool:
        """Verify segment stays on confirmed terrain AND avoids BLOCKED/UNKNOWN cells and fused dynamic hazards."""
        if not self.is_segment_on_terrain(x0, z0, x1, z1, min_edge_margin_m=min_edge_margin_m, max_slope_deg=self.cfg.max_cell_slope_deg):
            return False
        dist = math.hypot(x1 - x0, z1 - z0)
        steps = max(2, int(math.ceil(dist / 0.8)))
        for k in range(1, steps):
            t = k / float(steps)
            px = x0 + (x1 - x0) * t
            pz = z0 + (z1 - z0) * t
            cell = self.get_cell_at(px, pz)
            if cell is None or cell.traversability_class in (TRAV_BLOCKED, TRAV_UNKNOWN):
                return False
            if avoid_caution_hazards and (cell.obstacle_presence >= 0.40 or cell.pothole_risk >= 0.35 or cell.max_slope_deg > 16.0):
                return False
        return True

    def _simplify_transit_path(self, rover_x: float, rover_z: float, path: list[int]) -> list[int]:
        """Terrain-aware line-of-sight pruning: collapses unnecessary staircase hops while NEVER
        cutting across BLOCKED, UNKNOWN, steep, or dynamically-detected hazard cells."""
        if len(path) <= 2:
            return list(path[1:])
        simplified: list[int] = []
        cur_x, cur_z = rover_x, rover_z
        idx = 0
        last_idx = len(path) - 1
        while idx < last_idx:
            furthest = idx + 1
            for j in range(last_idx, idx + 1, -1):
                c = self.cells[path[j]]
                if self._is_segment_traversable_safe(
                    cur_x, cur_z, c.waypoint_x, c.waypoint_z,
                    min_edge_margin_m=0.55,
                    avoid_caution_hazards=True,
                ):
                    furthest = j
                    break
            chosen = self.cells[path[furthest]]
            simplified.append(chosen.cell_id)
            cur_x, cur_z = chosen.waypoint_x, chosen.waypoint_z
            idx = furthest
        return simplified

    def plan_astar_path(
        self,
        start_id: int,
        goal_id: int,
        start_yaw_deg: float | None = None,
        prefer_unexplored: bool = True,
        allow_states: tuple[str, ...] = (CELL_UNEXPLORED, CELL_IN_PROGRESS, CELL_EXPLORED),
    ) -> tuple[list[int], float]:
        """Heading-aware cost-based A* path planner over the terrain traversability grid.

        Edge cost combines:
          1. Travel distance (Euclidean meters)
          2. Terrain slope cost (quadratic penalty)
          3. Surface roughness cost
          4. Obstacle clearance & pothole/depression risk
          5. Turning effort (heading change penalty between consecutive moves)
          6. Unexplored SAFE terrain preference (admissible multiplier = 0.85)
        Never traverses TRAV_BLOCKED or TRAV_UNKNOWN cells.
        """
        if start_id == goal_id:
            return [start_id], 0.0
        goal_c = self.cells[goal_id]
        if goal_c.traversability_class in (TRAV_BLOCKED, TRAV_UNKNOWN) or goal_c.state not in allow_states:
            return [], float("inf")

        cfg = self.cfg
        min_mult = cfg.astar_unexplored_factor  # 0.85 -> guarantees admissible heuristic!

        def _heur(cid: int) -> float:
            c = self.cells[cid]
            return min_mult * math.hypot(goal_c.waypoint_x - c.waypoint_x, goal_c.waypoint_z - c.waypoint_z)

        def _dir_bucket(dx: float, dz: float) -> int:
            ang = math.degrees(math.atan2(dx, dz)) % 360.0
            return int(round(ang / 45.0)) % 8

        init_dir = -1 if start_yaw_deg is None else int(round((start_yaw_deg % 360.0) / 45.0)) % 8
        start_key = (start_id, init_dir)

        open_heap: list[tuple[float, float, int, int]] = [(_heur(start_id), 0.0, start_id, init_dir)]
        g_score: dict[tuple[int, int], float] = {start_key: 0.0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start_key: None}
        best_goal_key: tuple[int, int] | None = None
        best_goal_g = float("inf")

        while open_heap:
            f_u, g_u, u_id, u_dir = heapq.heappop(open_heap)
            u_key = (u_id, u_dir)
            if g_u > g_score.get(u_key, float("inf")) + 1e-6:
                continue
            if u_id == goal_id:
                best_goal_key = u_key
                best_goal_g = g_u
                break

            uc = self.cells[u_id]
            u_yaw = (u_dir * 45.0) if u_dir >= 0 else start_yaw_deg

            for v_id in self._neighbors.get(u_id, ()):
                vc = self.cells[v_id]
                if vc.state not in allow_states or vc.traversability_class in (TRAV_BLOCKED, TRAV_UNKNOWN):
                    continue
                dx = vc.waypoint_x - uc.waypoint_x
                dz = vc.waypoint_z - uc.waypoint_z
                step_d = math.hypot(dx, dz)
                if step_d < 1e-5:
                    continue

                seg_yaw = math.degrees(math.atan2(dx, dz))
                v_dir = _dir_bucket(dx, dz)

                # Turn effort cost between previous heading and candidate segment heading
                turn_pen = 0.0
                if u_yaw is not None:
                    d_ang = abs((seg_yaw - u_yaw + 180.0) % 360.0 - 180.0)
                    if d_ang > 12.0:
                        turn_pen = cfg.astar_weight_turn * ((d_ang / 90.0) ** 1.25)

                # Unexplored SAFE cells receive a bounded discount so transits explore fresh terrain
                base_mult = (
                    cfg.astar_unexplored_factor
                    if (prefer_unexplored and vc.state == CELL_UNEXPLORED and vc.traversability_class == TRAV_SAFE)
                    else 1.0
                )
                terrain_mult = max(0.0, vc.traversability_cost - 1.0)
                step_cost = step_d * (base_mult + terrain_mult) + turn_pen
                cand_g = g_u + step_cost

                v_key = (v_id, v_dir)
                if cand_g + 1e-6 < g_score.get(v_key, float("inf")):
                    g_score[v_key] = cand_g
                    parent[v_key] = u_key
                    heapq.heappush(open_heap, (cand_g + _heur(v_id), cand_g, v_id, v_dir))

        if best_goal_key is None:
            return [], float("inf")

        path: list[int] = []
        node: tuple[int, int] | None = best_goal_key
        while node is not None:
            path.append(node[0])
            node = parent[node]
        path.reverse()
        self.astar_plans_count += 1
        self.last_astar_cost = round(best_goal_g, 2)
        return path, best_goal_g

    def _build_cached_route_polylines(self) -> None:
        """Precompute terrain-aware A* polyline hops & planned mission route length."""
        self._route_edge_hops: dict[tuple[int, int], list[int]] = {}
        ids = self._initial_route_ids
        total_len = 0.0
        for k in range(len(ids) - 1):
            a, b = ids[k], ids[k + 1]
            ca, cb = self.cells[a], self.cells[b]
            if self._is_segment_traversable_safe(ca.waypoint_x, ca.waypoint_z, cb.waypoint_x, cb.waypoint_z, min_edge_margin_m=0.45):
                hops = [a, b]
            else:
                path, _ = self.plan_astar_path(a, b, prefer_unexplored=True)
                hops = path if len(path) >= 2 else [a, b]
            self._route_edge_hops[(a, b)] = hops
            for h0, h1 in zip(hops, hops[1:]):
                c0, c1 = self.cells[h0], self.cells[h1]
                total_len += math.hypot(c1.waypoint_x - c0.waypoint_x, c1.waypoint_z - c0.waypoint_z)
        self._planned_route_length_m = round(total_len, 2)

    def _bfs_path_to_nearest(self, start_id: int, targets: set[int], allow_states: tuple[str, ...] | None = None) -> list[int]:
        """Return shortest on-terrain cell path [start_id, ..., target_id] avoiding BLOCKED/OUTSIDE."""
        if start_id in targets:
            return [start_id]
        q = deque([start_id])
        parent: dict[int, int | None] = {start_id: None}
        found_candidates: list[tuple[int, int, int]] = []  # (steps, row, cell_id)
        dist_map: dict[int, int] = {start_id: 0}
        min_found_steps: int | None = None

        while q:
            u = q.popleft()
            du = dist_map[u]
            if min_found_steps is not None and du > min_found_steps:
                break
            for v in self._neighbors.get(u, ()):
                if v in parent:
                    continue
                if allow_states is not None and self.cells[v].state not in allow_states:
                    continue
                parent[v] = u
                dist_map[v] = du + 1
                if v in targets:
                    if min_found_steps is None:
                        min_found_steps = du + 1
                    found_candidates.append((du + 1, self.cells[v].row, v))
                else:
                    q.append(v)

        if not found_candidates:
            return []
        found_candidates.sort()
        goal = found_candidates[0][2]
        path = []
        node: int | None = goal
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
        return path

    def _find_nearest_traversable_cell(self, x: float, z: float) -> ExplorationCell | None:
        best = None
        best_d = 1e9
        for cell in self.cells:
            if cell.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS, CELL_EXPLORED):
                d = math.hypot(cell.waypoint_x - x, cell.waypoint_z - z)
                if d < best_d:
                    best_d = d
                    best = cell
        return best

    def get_cell_at(self, x: float, z: float) -> ExplorationCell | None:
        cs = float(self.cfg.cell_size_m)
        c = int(math.floor((x - self.grid_origin_x) / cs))
        r = int(math.floor((z - self.grid_origin_z) / cs))
        return self._grid.get((r, c))

    # -------------------------------------------------------------------------
    # 4. Mission Lifecycle, Dynamic Cell Updates & Replanning
    # -------------------------------------------------------------------------
    def reset_mission(self) -> None:
        for cell in self.cells:
            cell.state = cell.initial_state
            cell.traversability_class = cell.initial_traversability_class
            cell.obstacle_presence = cell.initial_obstacle_presence
            cell.pothole_risk = cell.initial_pothole_risk
            cell.traversability_cost = cell.initial_traversability_cost
            cell.visits = 0
            if cell.initial_state == CELL_UNEXPLORED:
                cell.block_reason = ""

        self.route_ids = list(self._initial_route_ids)
        self.current_route_idx = 0
        self._transit_queue.clear()
        self.active_astar_path = []
        self.active_path_points = []
        self.path_planning_state = "ASTAR_READY"
        self.last_lookahead_xz = None
        self.last_cross_track_error_m = 0.0
        self.last_heading_error_deg = 0.0
        self._last_visited_cell_id = None
        self.repeated_cell_visits = 0
        self.active_cell_id = self.route_ids[0] if self.route_ids else None
        if self.active_cell_id is not None:
            self.cells[self.active_cell_id].state = CELL_IN_PROGRESS
            c0 = self.cells[self.active_cell_id]
            self.active_astar_path = [self.active_cell_id]
            self.active_path_points = [(c0.waypoint_x, c0.waypoint_z)]

        self.mission_status = "ACTIVE" if self.active_cell_id is not None else "MISSION_COMPLETE"
        self.mission_started_at = datetime.now().isoformat(timespec="seconds")
        self.mission_completed_at = None
        self.distance_travelled_m = 0.0
        self.last_pose_xz = None
        self.path_history = []
        self.visited_chunks = set()
        self.completed_regions = set()
        self.waypoints_completed = 0
        self.replans_count = 0
        self._wp_best_dist = 1e9
        self._wp_stall_ticks = 0
        self._wp_fail_attempts = 0
        self._exported_files = {}

        # Region timing & transition telemetry
        self._clock_s = 0.0
        self._last_wall_mono = None
        self._active_region_id = self.cells[self.active_cell_id].region_id if self.active_cell_id is not None else 1
        self._region_started_s = {self._active_region_id: 0.0}
        self._region_completed_s = {}
        self._region_durations_s = {}
        self._transition_active = False
        self._transition_from_region = None
        self._transition_to_region = None
        self._transition_started_s = 0.0
        self._last_transition_duration_s = 0.0
        self._transition_history = []
        self._map_dirty = True

    def get_active_waypoint(self) -> ExplorationCell | None:
        if self._transit_queue:
            return self.cells[self._transit_queue[0]]
        if self.active_cell_id is None:
            return None
        return self.cells[self.active_cell_id]

    def _rebuild_active_path_points(self, rover_x: float, rover_z: float) -> None:
        """Build smooth active world-space polyline [rover -> transit_hops -> active_target]."""
        pts: list[tuple[float, float]] = [(rover_x, rover_z)]
        for hid in self._transit_queue:
            hc = self.cells[hid]
            pts.append((hc.waypoint_x, hc.waypoint_z))
        if self.active_cell_id is not None:
            ac = self.cells[self.active_cell_id]
            pts.append((ac.waypoint_x, ac.waypoint_z))
        self.active_path_points = pts

    def get_path_tracking_target(
        self,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float,
        lookahead_m: float | None = None,
    ) -> dict | None:
        """Pure-Pursuit path tracking along the active A* route segments.

        Returns exact lookahead target (x, z), cross-track error (m), signed heading error (deg),
        and distance to immediate waypoint / active goal cell.
        """
        wp = self.get_active_waypoint()
        if wp is None:
            self.last_lookahead_xz = None
            return None

        ld = float(lookahead_m if lookahead_m is not None else self.cfg.lookahead_dist_m)
        # Build remaining path sequence from current position through transit hops to active goal
        seq: list[tuple[float, float]] = []
        for hid in self._transit_queue:
            hc = self.cells[hid]
            seq.append((hc.waypoint_x, hc.waypoint_z))
        if self.active_cell_id is not None:
            ac = self.cells[self.active_cell_id]
            if not seq or seq[-1] != (ac.waypoint_x, ac.waypoint_z):
                seq.append((ac.waypoint_x, ac.waypoint_z))
        if not seq:
            seq = [(wp.waypoint_x, wp.waypoint_z)]

        # Also peek 1 cell ahead along straight SAFE serpentine row for smoother Pure-Pursuit tracking
        # ONLY when the rover is within 2.5 m of the active cell and next cell is collinear & SAFE
        if len(seq) == 1 and self.active_cell_id is not None and self.route_ids:
            d_goal = math.hypot(seq[0][0] - rover_x, seq[0][1] - rover_z)
            if d_goal < ld and d_goal > self.cfg.waypoint_reach_radius_m:
                n = len(self.route_ids)
                for off in range(1, min(4, n)):
                    nxt_cid = self.route_ids[(self.current_route_idx + off) % n]
                    nc = self.cells[nxt_cid]
                    if nc.state == CELL_UNEXPLORED and nc.traversability_class == TRAV_SAFE:
                        # Only blend lookahead if next segment is nearly straight (<= 22 deg bend)
                        dx1, dz1 = seq[0][0] - rover_x, seq[0][1] - rover_z
                        dx2, dz2 = nc.waypoint_x - seq[0][0], nc.waypoint_z - seq[0][1]
                        if math.hypot(dx1, dz1) > 0.3 and math.hypot(dx2, dz2) > 0.5:
                            a1 = math.degrees(math.atan2(dx1, dz1))
                            a2 = math.degrees(math.atan2(dx2, dz2))
                            if abs((a2 - a1 + 180.0) % 360.0 - 180.0) <= 22.0 and self._is_segment_traversable_safe(seq[0][0], seq[0][1], nc.waypoint_x, nc.waypoint_z):
                                seq.append((nc.waypoint_x, nc.waypoint_z))
                        break

        # Compute Cross-Track Error relative to current planned segment (if 2+ points exist in active_path_points)
        cte_m = 0.0
        if len(self.active_path_points) >= 2:
            ax, az = self.active_path_points[0]
            bx, bz = self.active_path_points[1]
            dx, dz = bx - ax, bz - az
            l2 = dx * dx + dz * dz
            if l2 > 1e-6:
                t_proj = max(0.0, min(1.0, ((rover_x - ax) * dx + (rover_z - az) * dz) / l2))
                cte_m = math.hypot(rover_x - (ax + t_proj * dx), rover_z - (az + t_proj * dz))

        # Walk along polyline starting from (rover_x, rover_z) -> seq[0] -> seq[1] ... to place lookahead at distance ld
        lx, lz = seq[0]
        prev_x, prev_z = rover_x, rover_z
        rem_ld = ld
        for tx, tz in seq:
            seg_len = math.hypot(tx - prev_x, tz - prev_z)
            if seg_len >= rem_ld and seg_len > 1e-5:
                ratio = rem_ld / seg_len
                lx = prev_x + (tx - prev_x) * ratio
                lz = prev_z + (tz - prev_z) * ratio
                break
            rem_ld -= seg_len
            lx, lz = tx, tz
            prev_x, prev_z = tx, tz

        # Safety check: if blended lookahead leaves confirmed terrain, snap back strictly to active waypoint
        if not self.is_on_terrain(lx, lz, min_edge_margin_m=0.45):
            lx, lz = wp.waypoint_x, wp.waypoint_z

        target_yaw = math.degrees(math.atan2(lx - rover_x, lz - rover_z))
        hdg_err = (target_yaw - rover_yaw_deg + 180.0) % 360.0 - 180.0
        dist_wp = math.hypot(wp.waypoint_x - rover_x, wp.waypoint_z - rover_z)

        self.last_lookahead_xz = (round(lx, 2), round(lz, 2))
        self.last_cross_track_error_m = round(cte_m, 3)
        self.last_heading_error_deg = round(hdg_err, 2)
        return {
            "lookahead_x": round(lx, 3),
            "lookahead_z": round(lz, 3),
            "target_yaw_deg": round(target_yaw % 360.0, 2),
            "heading_error_deg": round(hdg_err, 2),
            "cross_track_error_m": round(cte_m, 3),
            "waypoint_distance_m": round(dist_wp, 2),
            "waypoint_cell_id": wp.cell_id,
            "waypoint_traversability": wp.traversability_class,
        }

    def update_rover_pose(
        self,
        rover_x: float,
        rover_y: float,
        rover_z: float,
        rover_yaw_deg: float,
        frame_id: int = 0,
        nav_state: str = "EXPLORE",
        command: str = "FORWARD",
        timestamp: str | None = None,
        dt_s: float | None = None,
    ) -> dict:
        """Update distance travelled, region/transition timers, STRICT physical position-based
        cell exploration coverage, and A* waypoint progression."""
        if dt_s is not None and dt_s > 0.0:
            self._clock_s += float(dt_s)
        else:
            now = time.monotonic()
            if self._last_wall_mono is not None:
                self._clock_s += min(max(now - self._last_wall_mono, 0.05), 2.0)
            self._last_wall_mono = now

        rx, rz = float(rover_x), float(rover_z)
        if self.last_pose_xz is not None:
            step_m = math.hypot(rx - self.last_pose_xz[0], rz - self.last_pose_xz[1])
            if step_m < 6.0:  # ignore teleport/reset jumps
                self.distance_travelled_m += step_m
        self.last_pose_xz = (rx, rz)

        surf = self.get_surface_info(rx, rz)
        if surf["on_terrain"] and surf["chunk_name"] != "OUTSIDE":
            self.visited_chunks.add(surf["chunk_name"])

        # Track actual physical cell entries & repeated visits
        grid_cell_now = self.get_cell_at(rx, rz)
        if grid_cell_now is not None and grid_cell_now.state != CELL_OUTSIDE:
            cur_reg_id = grid_cell_now.region_id
            if grid_cell_now.cell_id != self._last_visited_cell_id:
                if grid_cell_now.state == CELL_EXPLORED and grid_cell_now.visits >= 1:
                    self.repeated_cell_visits += 1
                    grid_cell_now.visits += 1
                self._last_visited_cell_id = grid_cell_now.cell_id
        else:
            cur_reg_id, _ = _region_for_z(rz)

        if cur_reg_id not in self._region_started_s and cur_reg_id not in self.completed_regions:
            self._region_started_s[cur_reg_id] = self._clock_s

        # Complete active region transition as soon as rover physically enters target unexplored region
        if self._transition_active and self._transition_to_region is not None:
            if cur_reg_id == self._transition_to_region:
                dur = round(max(0.0, self._clock_s - self._transition_started_s), 2)
                self._last_transition_duration_s = dur
                self._transition_history.append({
                    "from_region": self._transition_from_region,
                    "to_region": self._transition_to_region,
                    "transition_sec": dur,
                })
                self._transition_active = False
                self._active_region_id = cur_reg_id
                self._region_started_s.setdefault(cur_reg_id, self._clock_s)
                if self.path_planning_state == "REGION_TRANSITION":
                    self.path_planning_state = "ASTAR_FOLLOWING"

        # STRICT PHYSICAL POSITION-BASED COVERAGE:
        # Mark a cell EXPLORED ONLY when the rover's actual world position (rx, rz) physically
        # enters the cell's 4m x 4m bounds (never merely because a waypoint was assigned or passed outside!).
        half_c = 0.5 * self.cfg.cell_size_m
        newly_explored = 0
        if grid_cell_now is not None and grid_cell_now.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS):
            if abs(rx - grid_cell_now.center_x) <= half_c + 1e-4 and abs(rz - grid_cell_now.center_z) <= half_c + 1e-4:
                grid_cell_now.state = CELL_EXPLORED
                grid_cell_now.visits = max(1, grid_cell_now.visits + 1)
                newly_explored += 1
                self._map_dirty = True

        # Also check if rover's 1.6m chassis physically reached an edge-inset waypoint inside its cell
        active_target_pre = self.cells[self.active_cell_id] if self.active_cell_id is not None else None
        if active_target_pre is not None and active_target_pre.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS):
            in_bounds = (
                abs(rx - active_target_pre.center_x) <= half_c + 0.05
                and abs(rz - active_target_pre.center_z) <= half_c + 0.05
            )
            at_inset_wp = math.hypot(active_target_pre.waypoint_x - rx, active_target_pre.waypoint_z - rz) <= self.cfg.waypoint_reach_radius_m
            if in_bounds and at_inset_wp:
                active_target_pre.state = CELL_EXPLORED
                active_target_pre.visits = max(1, active_target_pre.visits + 1)
                newly_explored += 1
                self._map_dirty = True

        event = "NONE"
        completed_region_name = ""

        # Advance intermediate A* transit waypoints when physically reached or safely cleared along path
        while self._transit_queue:
            t_cell = self.cells[self._transit_queue[0]]
            d_hop = math.hypot(t_cell.waypoint_x - rx, t_cell.waypoint_z - rz)
            next_id = self._transit_queue[1] if len(self._transit_queue) >= 2 else self.active_cell_id
            can_skip_direct = False
            if next_id is not None and d_hop <= self.cfg.waypoint_reach_radius_m + 0.9:
                nc = self.cells[next_id]
                if self._is_segment_traversable_safe(rx, rz, nc.waypoint_x, nc.waypoint_z, min_edge_margin_m=0.55):
                    can_skip_direct = True
            if d_hop <= self.cfg.waypoint_reach_radius_m or can_skip_direct:
                self._transit_queue.popleft()
                self._wp_stall_ticks = 0
                self._rebuild_active_path_points(rx, rz)
                self._map_dirty = True
            else:
                break

        # Check active waypoint progress / physical arrival completion
        wp = self.get_active_waypoint()
        if wp is not None:
            dist_wp = math.hypot(wp.waypoint_x - rx, wp.waypoint_z - rz)
            if dist_wp + 0.12 < self._wp_best_dist:
                self._wp_best_dist = dist_wp
                self._wp_stall_ticks = 0
            else:
                self._wp_stall_ticks += 1

            active_target = self.cells[self.active_cell_id] if self.active_cell_id is not None else None
            in_target_bounds = (
                active_target is not None
                and abs(rx - active_target.center_x) <= half_c + 0.05
                and abs(rz - active_target.center_z) <= half_c + 0.05
            )
            reached_target = (
                active_target is not None
                and (
                    active_target.state == CELL_EXPLORED
                    or (in_target_bounds and math.hypot(active_target.waypoint_x - rx, active_target.waypoint_z - rz) <= self.cfg.waypoint_reach_radius_m)
                )
            )
            if reached_target and active_target is not None:
                if active_target.state != CELL_EXPLORED:
                    active_target.state = CELL_EXPLORED
                    active_target.visits = max(1, active_target.visits + 1)
                    self._map_dirty = True
                self.waypoints_completed += 1
                prev_region = active_target.region_id
                event = self._advance_to_next_waypoint(rx, rz, preferred_region_id=prev_region, rover_yaw_deg=rover_yaw_deg)
                if self._is_region_complete(prev_region):
                    if prev_region not in self.completed_regions:
                        self.completed_regions.add(prev_region)
                        self._region_completed_s[prev_region] = self._clock_s
                        t_start = self._region_started_s.get(prev_region, 0.0)
                        self._region_durations_s[prev_region] = round(max(0.0, self._clock_s - t_start), 2)
                        if event != "MISSION_COMPLETE":
                            event = "REGION_COMPLETE"
                            completed_region_name = active_target.region_name
                            nxt_wp = self.cells[self.active_cell_id] if self.active_cell_id is not None else None
                            if nxt_wp is not None and nxt_wp.region_id != prev_region:
                                self._transition_active = True
                                self._transition_from_region = prev_region
                                self._transition_to_region = nxt_wp.region_id
                                self._transition_started_s = self._clock_s
                                self.path_planning_state = "REGION_TRANSITION"
                if event == "MISSION_COMPLETE":
                    self._transition_active = False
                    self.path_planning_state = "MISSION_COMPLETE"

        # Record compact trajectory point when moved >= 0.40 m or every 10th frame
        if not self.path_history or math.hypot(rx - self.path_history[-1]["unity_x"], rz - self.path_history[-1]["unity_z"]) >= 0.40 or (frame_id % 10 == 0):
            stats = self.get_coverage_stats()
            self.path_history.append({
                "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
                "frame_id": frame_id,
                "unity_x": round(rx, 3),
                "unity_y": round(float(rover_y), 3),
                "unity_z": round(rz, 3),
                "yaw_deg": round(float(rover_yaw_deg), 2),
                "nav_state": nav_state,
                "command": command,
                "chunk_name": surf["chunk_name"],
                "active_waypoint_id": self.active_cell_id if self.active_cell_id is not None else -1,
                "accessible_coverage_pct": stats["accessible_coverage_pct"],
                "total_terrain_coverage_pct": stats["total_terrain_coverage_pct"],
            })

        return {
            "event": event,
            "completed_region_name": completed_region_name,
            "newly_explored_cells": newly_explored,
            "surface_info": surf,
        }

    def _is_region_complete(self, region_id: int) -> bool:
        has_any = False
        for cell in self.cells:
            if cell.region_id == region_id and cell.state != CELL_OUTSIDE:
                has_any = True
                if cell.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS):
                    return False
        return has_any

    def _setup_transit_to(
        self,
        target_id: int,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float | None = None,
    ) -> bool:
        """Compute cost-based terrain-aware A* path to target_id, avoiding BLOCKED/UNKNOWN/hazards."""
        self._transit_queue.clear()
        self.active_astar_path = []
        tgt = self.cells[target_id]
        if tgt.traversability_class in (TRAV_BLOCKED, TRAV_UNKNOWN):
            return False

        # Direct segment ONLY if confirmed SAFE and short (<= 9.5 m) with zero hazard cells crossed
        dist_direct = math.hypot(tgt.waypoint_x - rover_x, tgt.waypoint_z - rover_z)
        if dist_direct <= 9.5 and self._is_segment_traversable_safe(
            rover_x, rover_z, tgt.waypoint_x, tgt.waypoint_z, min_edge_margin_m=0.55, avoid_caution_hazards=True
        ):
            self.active_astar_path = [target_id]
            self.active_path_points = [(rover_x, rover_z), (tgt.waypoint_x, tgt.waypoint_z)]
            if not self._transition_active:
                self.path_planning_state = "ASTAR_FOLLOWING"
            return True

        start_cell = self._find_nearest_traversable_cell(rover_x, rover_z)
        if start_cell is None:
            return False

        path, _ = self.plan_astar_path(
            start_cell.cell_id,
            target_id,
            start_yaw_deg=rover_yaw_deg,
            prefer_unexplored=True,
            allow_states=(CELL_UNEXPLORED, CELL_IN_PROGRESS, CELL_EXPLORED),
        )
        if not path:
            return False

        self.active_astar_path = list(path)
        simplified = self._simplify_transit_path(rover_x, rover_z, path)
        for hop_id in simplified[:-1]:
            self._transit_queue.append(hop_id)
        self._rebuild_active_path_points(rover_x, rover_z)
        if not self._transition_active:
            self.path_planning_state = "ASTAR_FOLLOWING"
        return True

    def replan_active_path(
        self,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float | None = None,
        reason: str = "avoidance_reconnect",
    ) -> str:
        """Re-run A* from the rover's current pose/heading to reconnect smoothly with the active
        exploration target around any newly detected obstacle or pothole."""
        if self.active_cell_id is None:
            return "MISSION_COMPLETE"
        self.path_planning_state = "AVOIDANCE_RECONNECT" if "avoid" in reason else "ASTAR_REPLANNING"
        if self._setup_transit_to(self.active_cell_id, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
            self._wp_stall_ticks = 0
            wp = self.get_active_waypoint()
            self._wp_best_dist = math.hypot(wp.waypoint_x - rover_x, wp.waypoint_z - rover_z) if wp else 0.0
            self._map_dirty = True
            return "REPLANNED"
        return self.mark_waypoint_blocked_and_replan(self.active_cell_id, rover_x, rover_z, reason, rover_yaw_deg=rover_yaw_deg)

    def _activate_target_cell(self, cid: int, rover_x: float, rover_z: float, route_idx: int | None = None) -> str:
        if route_idx is not None:
            self.current_route_idx = route_idx
        self.active_cell_id = cid
        self.cells[cid].state = CELL_IN_PROGRESS
        self._active_region_id = self.cells[cid].region_id
        self._rebuild_active_path_points(rover_x, rover_z)
        wp = self.get_active_waypoint()
        self._wp_best_dist = math.hypot(wp.waypoint_x - rover_x, wp.waypoint_z - rover_z) if wp else 0.0
        self._wp_stall_ticks = 0
        self._wp_fail_attempts = 0
        self._map_dirty = True
        return "NEXT_WAYPOINT"

    def _advance_to_next_waypoint(
        self,
        rover_x: float,
        rover_z: float,
        preferred_region_id: int | None = None,
        rover_yaw_deg: float | None = None,
    ) -> str:
        """Select next reachable UNEXPLORED cell: finish current region cleanly first,
        then transition directly to the nearest reachable unexplored region via A*."""
        self._transit_queue.clear()
        for c in self.cells:
            if c.state == CELL_IN_PROGRESS:
                c.state = CELL_UNEXPLORED

        n = len(self.route_ids)
        cur_reg = preferred_region_id if preferred_region_id is not None else self._active_region_id

        # 1. Stay in current region along planned serpentine macro-route first
        for offset in range(1, n + 1):
            idx = (self.current_route_idx + offset) % n
            cid = self.route_ids[idx]
            c = self.cells[cid]
            if c.state != CELL_UNEXPLORED or c.region_id != cur_reg:
                continue
            if self._setup_transit_to(cid, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                return self._activate_target_cell(cid, rover_x, rover_z, route_idx=idx)
            c.state = CELL_BLOCKED
            c.block_reason = "cut_off_no_astar_path"
            self._recompute_cell_traversability(c)
            self._map_dirty = True

        # 2. Catch any remaining unexplored cell in current region (e.g., skipped during rock detour)
        rem_reg = [c for c in self.cells if c.state == CELL_UNEXPLORED and c.region_id == cur_reg]
        rem_reg.sort(key=lambda c: math.hypot(c.waypoint_x - rover_x, c.waypoint_z - rover_z))
        for nxt in rem_reg:
            if self._setup_transit_to(nxt.cell_id, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                return self._activate_target_cell(nxt.cell_id, rover_x, rover_z)
            nxt.state = CELL_BLOCKED
            nxt.block_reason = "cut_off_no_astar_path"
            self._recompute_cell_traversability(nxt)
            self._map_dirty = True

        # 3. Current region is COMPLETE! Pick NEAREST reachable unexplored region via A*
        rem_other = [c for c in self.cells if c.state == CELL_UNEXPLORED]
        if rem_other:
            rem_other.sort(key=lambda c: math.hypot(c.waypoint_x - rover_x, c.waypoint_z - rover_z))
            nearest_reg = None
            for cand in rem_other:
                if self._setup_transit_to(cand.cell_id, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                    nearest_reg = cand.region_id
                    break
                cand.state = CELL_BLOCKED
                cand.block_reason = "cut_off_no_astar_path"
                self._recompute_cell_traversability(cand)
                self._map_dirty = True

            if nearest_reg is not None:
                reg_route_cands = [
                    (idx, self.route_ids[idx])
                    for idx in range(n)
                    if self.cells[self.route_ids[idx]].region_id == nearest_reg
                    and self.cells[self.route_ids[idx]].state == CELL_UNEXPLORED
                ]
                if reg_route_cands:
                    reg_route_cands.sort(
                        key=lambda pair: math.hypot(
                            self.cells[pair[1]].waypoint_x - rover_x,
                            self.cells[pair[1]].waypoint_z - rover_z,
                        )
                    )
                    for idx, cid in reg_route_cands:
                        if self._setup_transit_to(cid, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                            return self._activate_target_cell(cid, rover_x, rover_z, route_idx=idx)
                        self.cells[cid].state = CELL_BLOCKED
                        self.cells[cid].block_reason = "cut_off_no_astar_path"
                        self._recompute_cell_traversability(self.cells[cid])
                        self._map_dirty = True

                rem_nearest = [c for c in self.cells if c.state == CELL_UNEXPLORED and c.region_id == nearest_reg]
                rem_nearest.sort(key=lambda c: math.hypot(c.waypoint_x - rover_x, c.waypoint_z - rover_z))
                for nxt in rem_nearest:
                    if self._setup_transit_to(nxt.cell_id, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                        return self._activate_target_cell(nxt.cell_id, rover_x, rover_z)
                    nxt.state = CELL_BLOCKED
                    nxt.block_reason = "cut_off_no_astar_path"
                    self._recompute_cell_traversability(nxt)
                    self._map_dirty = True

        # 4. Final sweep of any residual unexplored cells anywhere on terrain
        rem = [c for c in self.cells if c.state == CELL_UNEXPLORED]
        rem.sort(key=lambda c: math.hypot(c.waypoint_x - rover_x, c.waypoint_z - rover_z))
        for nxt in rem:
            if self._setup_transit_to(nxt.cell_id, rover_x, rover_z, rover_yaw_deg=rover_yaw_deg):
                return self._activate_target_cell(nxt.cell_id, rover_x, rover_z)
            nxt.state = CELL_BLOCKED
            nxt.block_reason = "cut_off_no_astar_path"
            self._recompute_cell_traversability(nxt)
            self._map_dirty = True

        # All safely accessible cells have been physically visited (or confirmed blocked) -> MISSION_COMPLETE!
        self.active_cell_id = None
        self.active_astar_path = []
        self.active_path_points = []
        self.mission_status = "MISSION_COMPLETE"
        self.path_planning_state = "MISSION_COMPLETE"
        self._map_dirty = True
        if self.mission_completed_at is None:
            self.mission_completed_at = datetime.now().isoformat(timespec="seconds")
        return "MISSION_COMPLETE"

    def register_waypoint_obstacle_failure(self, rover_x: float, rover_z: float, reason: str) -> str:
        """Record obstacle/recovery failure toward active goal cell; only mark BLOCKED & replan
        when the rover is actually near the blocked waypoint or truly exhausted stall budget."""
        if self.active_cell_id is None:
            return "MISSION_COMPLETE"
        goal = self.cells[self.active_cell_id]
        dist_goal = math.hypot(goal.waypoint_x - rover_x, goal.waypoint_z - rover_z)
        self._wp_fail_attempts += 1
        # Only declare the target cell itself BLOCKED if we are close enough that the obstacle blocks it
        # OR we have completely stalled past max_waypoint_stall_ticks.
        if (dist_goal <= self.cfg.cell_size_m * 1.9 and self._wp_fail_attempts >= self.cfg.max_waypoint_fail_attempts) or (
            self._wp_stall_ticks >= self.cfg.max_waypoint_stall_ticks
        ):
            return self.mark_waypoint_blocked_and_replan(self.active_cell_id, rover_x, rover_z, reason)
        return "CONTINUE_CURRENT"

    def check_waypoint_stall_and_replan(self, rover_x: float, rover_z: float) -> str:
        if self.active_cell_id is None:
            return "MISSION_COMPLETE"
        if self._wp_stall_ticks >= self.cfg.max_waypoint_stall_ticks:
            # First try recomputing an on-terrain BFS transit route around any mid-field obstacle
            if self._wp_fail_attempts < 2:
                self._wp_fail_attempts += 1
                self._wp_stall_ticks = 0
                self._setup_transit_to(self.active_cell_id, rover_x, rover_z)
                return "CONTINUE_CURRENT"
            return self.mark_waypoint_blocked_and_replan(
                self.active_cell_id, rover_x, rover_z, f"waypoint_unreachable_stall ({self._wp_stall_ticks} ticks)"
            )
        return "CONTINUE_CURRENT"

    def mark_waypoint_blocked_and_replan(
        self,
        cell_id: int,
        rover_x: float,
        rover_z: float,
        reason: str,
        rover_yaw_deg: float | None = None,
    ) -> str:
        cell = self.cells[cell_id]
        if cell.state != CELL_EXPLORED:
            cell.state = CELL_BLOCKED
            cell.block_reason = reason
            self._recompute_cell_traversability(cell)
            self._map_dirty = True
        self.replans_count += 1
        self.path_planning_state = "ASTAR_REPLANNING"
        return self._advance_to_next_waypoint(rover_x, rover_z, preferred_region_id=cell.region_id, rover_yaw_deg=rover_yaw_deg)

    def note_detected_hazard_at(
        self,
        world_x: float,
        world_z: float,
        severity: str,
        hazard_type: str,
        confidence: float = 0.75,
    ) -> bool:
        """Fuse a live camera-detected hazard (rock, boulder, pothole, steep/uneven terrain)
        into the terrain traversability & occupancy grid. Returns True if the active A* path
        intersects the newly penalized cell (triggering A* replanning)."""
        cell = self.get_cell_at(world_x, world_z)
        if cell is None or cell.state == CELL_OUTSIDE:
            return False

        changed = False
        sev_w = 0.72 if severity == "CRITICAL" else (0.48 if severity == "HIGH" else 0.28)
        eff_w = min(0.82, sev_w * max(0.5, min(1.0, float(confidence))))

        if hazard_type == "pothole_or_crater":
            new_p = round(max(cell.pothole_risk, min(0.80, eff_w + 0.12)), 3)
            if new_p > cell.pothole_risk + 0.02:
                cell.pothole_risk = new_p
                changed = True
        else:
            new_o = round(max(cell.obstacle_presence, eff_w), 3)
            if new_o > cell.obstacle_presence + 0.02:
                cell.obstacle_presence = new_o
                changed = True

        # Shift interior waypoint slightly away from rock/pothole if directly on top of it
        if severity in ("CRITICAL", "HIGH") and cell.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS):
            if math.hypot(cell.waypoint_x - world_x, cell.waypoint_z - world_z) < 1.15:
                half_c = 0.5 * self.cfg.cell_size_m - 0.35
                for dx, dz in ((1.15, 0.0), (-1.15, 0.0), (0.0, 1.15), (0.0, -1.15), (0.95, 0.95), (-0.95, 0.95)):
                    cand_x = cell.waypoint_x + dx
                    cand_z = cell.waypoint_z + dz
                    if abs(cand_x - cell.center_x) > half_c or abs(cand_z - cell.center_z) > half_c:
                        continue
                    info = self.get_surface_info(cand_x, cand_z)
                    if info["on_terrain"] and info["edge_margin_m"] >= 0.65 and info["slope_deg"] <= self.cfg.max_cell_slope_deg:
                        cell.waypoint_x = round(cand_x, 2)
                        cell.waypoint_z = round(cand_z, 2)
                        cell.surface_y = info["surface_y"]
                        changed = True
                        break

        if changed:
            self._recompute_cell_traversability(cell)
            # Soft clearance buffer on immediate cardinal neighbors so A* steers comfortably wide
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = self._grid.get((cell.row + dr, cell.col + dc))
                if nb is not None and nb.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS, CELL_EXPLORED):
                    buf = round(min(0.42, max(nb.obstacle_presence, eff_w * 0.35)), 3)
                    if buf > nb.obstacle_presence + 0.02:
                        nb.obstacle_presence = buf
                        self._recompute_cell_traversability(nb)
            self._map_dirty = True

        on_active_path = (
            cell.cell_id in self._transit_queue
            or cell.cell_id in self.active_astar_path
        )
        return changed and on_active_path

    # -------------------------------------------------------------------------
    # 5. Coverage Statistics & Telemetry Snapshot
    # -------------------------------------------------------------------------
    def get_coverage_stats(self) -> dict:
        explored = sum(1 for c in self.cells if c.state == CELL_EXPLORED)
        in_prog = sum(1 for c in self.cells if c.state == CELL_IN_PROGRESS)
        unexplored = sum(1 for c in self.cells if c.state == CELL_UNEXPLORED)
        blocked = sum(1 for c in self.cells if c.state == CELL_BLOCKED)
        outside = sum(1 for c in self.cells if c.state == CELL_OUTSIDE)
        safe_trav = sum(1 for c in self.cells if c.traversability_class == TRAV_SAFE)
        caution_trav = sum(1 for c in self.cells if c.traversability_class == TRAV_CAUTION)
        unknown_trav = sum(1 for c in self.cells if c.traversability_class == TRAV_UNKNOWN)

        remaining_accessible = unexplored + in_prog
        accessible_total = explored + remaining_accessible
        terrain_total = accessible_total + blocked
        cell_area = self.cfg.cell_size_m ** 2

        # Honest dual coverage metrics:
        # 1) accessible_coverage_pct = % of safely accessible cells explored (reaches 100% on MISSION_COMPLETE)
        # 2) total_terrain_coverage_pct = % of ALL reconstructed terrain cells including blocked boulder cliffs (never 100% if blocked > 0!)
        acc_pct = round(100.0 * explored / max(accessible_total, 1), 2)
        tot_pct = round(100.0 * explored / max(terrain_total, 1), 2)

        wp = self.get_active_waypoint()
        wp_dict = None
        if wp is not None:
            dist_wp = (
                round(math.hypot(wp.waypoint_x - self.last_pose_xz[0], wp.waypoint_z - self.last_pose_xz[1]), 2)
                if self.last_pose_xz is not None
                else 0.0
            )
            wp_dict = {
                "cell_id": wp.cell_id,
                "row": wp.row,
                "col": wp.col,
                "x": wp.waypoint_x,
                "y": wp.surface_y,
                "z": wp.waypoint_z,
                "distance_m": dist_wp,
                "chunk_name": wp.chunk_name,
                "region_id": wp.region_id,
                "region_name": wp.region_name,
            }

        cur_chunk = "lunar_chunk_04"
        cur_region = "Region 1: Near-Field Regolith"
        cur_region_id = self._active_region_id
        if self.last_pose_xz is not None:
            info = self.get_surface_info(self.last_pose_xz[0], self.last_pose_xz[1])
            cur_chunk = info["chunk_name"]
            gc = self.get_cell_at(self.last_pose_xz[0], self.last_pose_xz[1])
            if gc is not None and gc.state != CELL_OUTSIDE:
                cur_region_id, cur_region = gc.region_id, gc.region_name
            else:
                cur_region_id, cur_region = _region_for_z(self.last_pose_xz[1])
        elif wp is not None:
            cur_region_id = wp.region_id
            cur_region = wp.region_name

        # Per-region honest completion % and elapsed time in current region
        reg_exp = sum(1 for c in self.cells if c.region_id == cur_region_id and c.state == CELL_EXPLORED)
        reg_rem = sum(1 for c in self.cells if c.region_id == cur_region_id and c.state in (CELL_UNEXPLORED, CELL_IN_PROGRESS))
        reg_acc_total = reg_exp + reg_rem
        reg_pct = round(100.0 * reg_exp / max(reg_acc_total, 1), 1)
        if cur_region_id in self._region_durations_s:
            cur_reg_time_s = self._region_durations_s[cur_region_id]
        else:
            t_reg0 = self._region_started_s.get(cur_region_id, self._clock_s)
            cur_reg_time_s = round(max(0.0, self._clock_s - t_reg0), 1)
        cur_trans_s = (
            round(max(0.0, self._clock_s - self._transition_started_s), 1)
            if self._transition_active
            else 0.0
        )
        all_region_ids = {c.region_id for c in self.cells if c.state != CELL_OUTSIDE}

        return {
            "mission_status": self.mission_status,
            "cell_size_m": self.cfg.cell_size_m,
            "grid_dimensions": [self.n_rows, self.n_cols],
            "terrain_bounds_unity_min": [round(float(v), 2) for v in self.bounds_min],
            "terrain_bounds_unity_max": [round(float(v), 2) for v in self.bounds_max],
            "explored_cells": explored,
            "in_progress_cells": in_prog,
            "unexplored_cells": remaining_accessible,
            "blocked_cells": blocked,
            "outside_cells": outside,
            "safe_cells": safe_trav,
            "caution_cells": caution_trav,
            "unknown_cells": unknown_trav,
            "accessible_cells_total": accessible_total,
            "terrain_cells_total": terrain_total,
            "accessible_coverage_pct": acc_pct,
            "total_terrain_coverage_pct": tot_pct,
            "explored_area_m2": round(explored * cell_area, 1),
            "blocked_area_m2": round(blocked * cell_area, 1),
            "total_terrain_area_m2": round(terrain_total * cell_area, 1),
            "distance_travelled_m": round(self.distance_travelled_m, 2),
            "planned_route_length_m": self._planned_route_length_m,
            "waypoints_completed": self.waypoints_completed,
            "replans_count": self.replans_count,
            "astar_plans_count": self.astar_plans_count,
            "path_planning_state": self.path_planning_state,
            "cross_track_error_m": self.last_cross_track_error_m,
            "heading_error_deg": self.last_heading_error_deg,
            "repeated_cell_visits": self.repeated_cell_visits,
            "chunks_visited_count": len(self.visited_chunks),
            "chunks_visited": sorted(self.visited_chunks),
            "current_chunk": cur_chunk,
            "current_region": cur_region,
            "current_region_id": cur_region_id,
            "current_region_completion_pct": reg_pct,
            "current_region_time_s": cur_reg_time_s,
            "is_transitioning_region": self._transition_active,
            "current_transition_time_s": cur_trans_s,
            "last_region_transition_s": self._last_transition_duration_s,
            "completed_regions_count": len(self.completed_regions),
            "total_regions_count": len(all_region_ids),
            "mission_elapsed_s": round(self._clock_s, 1),
            "active_waypoint": wp_dict,
            "exported_files": self._exported_files,
        }

    # -------------------------------------------------------------------------
    # 6. Top-Down Exploration Map Renderer (< 2 ms per frame)
    # -------------------------------------------------------------------------
    def _prerender_base_map(self) -> None:
        sz = self._map_size
        pad = self._map_pad
        span_x = max(float(self.bounds_max[0] - self.bounds_min[0]), 1.0)
        span_z = max(float(self.bounds_max[2] - self.bounds_min[2]), 1.0)
        usable = float(sz - 2 * pad - 24)  # leave bottom 24px for legend/scale
        self._map_scale = usable / max(span_x, span_z)
        self._map_x0 = float(self.bounds_min[0]) - 0.5 * (max(span_x, span_z) - span_x)
        self._map_z0 = float(self.bounds_min[2]) - 0.5 * (max(span_x, span_z) - span_z)

        base = np.full((sz, sz, 3), (12, 16, 24), dtype=np.uint8)

        # Draw exact reconstructed terrain silhouette from 0.5 m cached surface mask
        ys_idx, xs_idx = np.where(self._surf_mask)
        if len(xs_idx) > 0:
            wx = self._ox + (xs_idx + 0.5) * self._res
            wz = self._oz + (ys_idx + 0.5) * self._res
            px, py = self._world_to_map_arr(wx, wz)
            # Subtle elevation shading for actual lunar topography
            elev_norm = np.clip(self._surf_y[ys_idx, xs_idx] / 5.5, 0.0, 1.0)
            col_r = (36 + elev_norm * 55).astype(np.uint8)
            col_g = (42 + elev_norm * 55).astype(np.uint8)
            col_b = (52 + elev_norm * 50).astype(np.uint8)
            valid = (px >= 0) & (px < sz) & (py >= 0) & (py < sz - 24)
            base[py[valid], px[valid], 0] = col_r[valid]
            base[py[valid], px[valid], 1] = col_g[valid]
            base[py[valid], px[valid], 2] = col_b[valid]

            # Crisp terrain boundary outline
            sil = np.zeros((sz, sz), dtype=np.uint8)
            sil[py[valid], px[valid]] = 255
            sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(base, contours, -1, (140, 175, 210), 1, cv2.LINE_AA)

        self._map_base_rgb = base

    def _world_to_map_arr(self, wx: np.ndarray, wz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sz = self._map_size
        pad = self._map_pad
        px = np.round(pad + (wx - self._map_x0) * self._map_scale).astype(np.int32)
        # +Z (Forward) points UP on the top-down map, +X (Right) points RIGHT
        py = np.round((sz - 24 - pad) - (wz - self._map_z0) * self._map_scale).astype(np.int32)
        return px, py

    def _world_to_map(self, wx: float, wz: float) -> tuple[int, int]:
        sz = self._map_size
        pad = self._map_pad
        px = int(round(pad + (wx - self._map_x0) * self._map_scale))
        py = int(round((sz - 24 - pad) - (wz - self._map_z0) * self._map_scale))
        return px, py

    def _rebuild_cached_map_cells(self) -> None:
        """Rebuild cached grid-cell + planned-route layer only when cell states change."""
        img = self._map_base_rgb.copy()
        half_px = max(2, int(round(0.45 * self.cfg.cell_size_m * self._map_scale)))

        # 1. Draw exploration & traversability grid cells (including sparse UNKNOWN perimeter markers)
        for cell in self.cells:
            if cell.state == CELL_OUTSIDE:
                # Render sparse unconfirmed perimeter cells distinctly as UNKNOWN (never SAFE!)
                if cell.surface_ratio >= 0.05:
                    cx, cy = self._world_to_map(cell.center_x, cell.center_z)
                    cv2.rectangle(img, (cx - half_px + 1, cy - half_px + 1), (cx + half_px - 1, cy + half_px - 1), (42, 34, 58), 1)
                continue
            cx, cy = self._world_to_map(cell.waypoint_x, cell.waypoint_z)
            p1 = (cx - half_px, cy - half_px)
            p2 = (cx + half_px, cy + half_px)
            if cell.state == CELL_EXPLORED:
                cv2.rectangle(img, p1, p2, (24, 155, 92), -1)
                cv2.rectangle(img, p1, p2, (48, 195, 125), 1)
            elif cell.state == CELL_IN_PROGRESS:
                cv2.rectangle(img, p1, p2, (230, 175, 25), -1)
                cv2.rectangle(img, p1, p2, (255, 225, 90), 1)
            elif cell.state == CELL_BLOCKED or cell.traversability_class == TRAV_BLOCKED:
                cv2.rectangle(img, p1, p2, (140, 38, 46), -1)
                cv2.rectangle(img, p1, p2, (215, 70, 75), 1)
            elif cell.traversability_class == TRAV_CAUTION:
                cv2.rectangle(img, p1, p2, (108, 86, 44), -1)
                cv2.rectangle(img, p1, p2, (175, 142, 68), 1)
            else:  # SAFE UNEXPLORED
                cv2.rectangle(img, p1, p2, (46, 62, 84), -1)
                cv2.rectangle(img, p1, p2, (72, 95, 124), 1)

        # 2. Draw planned remaining serpentine route using precomputed on-terrain hops
        rem_ids = []
        if self.route_ids:
            n = len(self.route_ids)
            for off in range(n):
                cid = self.route_ids[(self.current_route_idx + off) % n]
                c = self.cells[cid]
                if c.state in (CELL_IN_PROGRESS, CELL_UNEXPLORED):
                    rem_ids.append(cid)
        for k in range(len(rem_ids) - 1):
            a, b = rem_ids[k], rem_ids[k + 1]
            hops = self._route_edge_hops.get((a, b))
            if hops is None:
                hops = [a, b]
            col_line = (70, 185, 240) if len(hops) == 2 else (110, 145, 210)
            for h_i in range(len(hops) - 1):
                ha = self.cells[hops[h_i]]
                hb = self.cells[hops[h_i + 1]]
                cv2.line(
                    img,
                    self._world_to_map(ha.waypoint_x, ha.waypoint_z),
                    self._world_to_map(hb.waypoint_x, hb.waypoint_z),
                    col_line,
                    1,
                    cv2.LINE_AA,
                )

        self._map_cells_rgb = img
        self._map_dirty = False

    def render_exploration_map(
        self,
        rover_x: float,
        rover_z: float,
        rover_yaw_deg: float,
        hazards: list[dict] | None = None,
    ) -> np.ndarray:
        """Render 320x320 RGB top-down exploration coverage map (dirty-cached cell layer)."""
        if self._map_dirty:
            self._rebuild_cached_map_cells()
        img = self._map_cells_rgb.copy()

        # 2b. Draw active terrain-aware A* planned path (bright cyan-yellow) + lookahead dot
        if len(self.active_path_points) >= 2:
            apts = [self._world_to_map(px, pz) for px, pz in self.active_path_points]
            cv2.polylines(img, [np.array(apts, dtype=np.int32).reshape(-1, 1, 2)], False, (255, 240, 90), 2, cv2.LINE_AA)
        if self.last_lookahead_xz is not None:
            lx_px, ly_px = self._world_to_map(self.last_lookahead_xz[0], self.last_lookahead_xz[1])
            cv2.circle(img, (lx_px, ly_px), 3, (90, 245, 255), -1, cv2.LINE_AA)

        # 3. Draw completed actual rover trajectory (bright emerald green)
        if len(self.path_history) >= 2:
            traj = [self._world_to_map(pt["unity_x"], pt["unity_z"]) for pt in self.path_history]
            arr_t = np.array(traj, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [arr_t], isClosed=False, color=(120, 255, 140), thickness=2, lineType=cv2.LINE_AA)

        # 4. Draw detected hazards on map
        if hazards:
            for hz in hazards:
                wxyz = hz.get("estimated_world_xyz")
                if not wxyz or len(wxyz) < 3:
                    continue
                hx, hy = self._world_to_map(float(wxyz[0]), float(wxyz[2]))
                htype = hz.get("hazard_type", "small_rock")
                col = {
                    "large_rock_or_boulder": (255, 60, 60),
                    "pothole_or_crater": (30, 220, 255),
                    "steep_terrain": (225, 75, 255),
                    "uneven_terrain": (255, 150, 40),
                }.get(htype, (255, 205, 45))
                if hz.get("status") == "AVOIDED":
                    cv2.circle(img, (hx, hy), 3, col, 1, cv2.LINE_AA)
                else:
                    cv2.circle(img, (hx, hy), 3, col, -1, cv2.LINE_AA)

        # 5. Highlight active target waypoint
        wp = self.get_active_waypoint()
        if wp is not None:
            wx, wy = self._world_to_map(wp.waypoint_x, wp.waypoint_z)
            cv2.circle(img, (wx, wy), 6, (255, 230, 70), 2, cv2.LINE_AA)

        # 6. Draw rover position & directional heading triangle
        rx_px, ry_px = self._world_to_map(rover_x, rover_z)
        rad = math.radians(rover_yaw_deg)
        # Forward vector on map: (+sin(rad), -cos(rad)) since +Z is UP (-y in image)
        fx, fy = math.sin(rad), -math.cos(rad)
        lx, ly = -math.cos(rad), -math.sin(rad)
        tip = (int(round(rx_px + fx * 8)), int(round(ry_px + fy * 8)))
        left_pt = (int(round(rx_px - fx * 5 + lx * 5)), int(round(ry_px - fy * 5 + ly * 5)))
        right_pt = (int(round(rx_px - fx * 5 - lx * 5)), int(round(ry_px - fy * 5 - ly * 5)))
        tri = np.array([tip, left_pt, right_pt], dtype=np.int32)
        cv2.fillConvexPoly(img, tri, (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(img, [tri], True, (20, 20, 30), 1, cv2.LINE_AA)

        # 7. Top-right compass & bottom legend bar
        stats = self.get_coverage_stats()
        cv2.putText(img, "+Z FWD", (self._map_size - 56, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 205, 235), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"ACC:{stats['accessible_coverage_pct']:.1f}% TOT:{stats['total_terrain_coverage_pct']:.1f}%",
            (6, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (130, 250, 175),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(img, (0, self._map_size - 22), (self._map_size, self._map_size), (10, 14, 22), -1)
        cv2.putText(
            img,
            "EXP:Grn UNEXP:Blu BLK:Red ROUTE:Cyn (Est. Unity m)",
            (6, self._map_size - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (195, 210, 228),
            1,
            cv2.LINE_AA,
        )
        return img

    # -------------------------------------------------------------------------
    # 7. Export Mission Path & Hazard History (JSON + CSV)
    # -------------------------------------------------------------------------
    def export_mission_reports(
        self,
        hazard_records: list[dict],
        out_dir: Path | str = DEFAULT_REPORTS_DIR,
        extra_summary: dict | None = None,
    ) -> dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        summary_path = out / f"mission_summary_{stamp}.json"
        path_csv = out / f"exploration_path_{stamp}.csv"
        hazard_csv = out / f"hazard_history_{stamp}.csv"

        stats = self.get_coverage_stats()
        payload = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "mission_started_at": self.mission_started_at,
            "mission_completed_at": self.mission_completed_at,
            "coordinate_note": "All coordinates are Unity World estimates (m) mapped from validated LuSNAR Rover Native Frame; NOT geographic lunar GPS.",
            "coverage": stats,
            "extra": extra_summary or {},
            "hazards_total": len(hazard_records),
            "hazards": hazard_records,
            "cells": [asdict(c) for c in self.cells if c.state != CELL_OUTSIDE],
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        with open(path_csv, "w", newline="", encoding="utf-8") as f:
            cols = [
                "timestamp", "frame_id", "unity_x", "unity_y", "unity_z", "yaw_deg",
                "nav_state", "command", "chunk_name", "active_waypoint_id",
                "accessible_coverage_pct", "total_terrain_coverage_pct",
            ]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in self.path_history:
                w.writerow({k: row.get(k, "") for k in cols})

        with open(hazard_csv, "w", newline="", encoding="utf-8") as f:
            cols = [
                "hazard_id", "hazard_type", "coordinate_frame",
                "est_unity_x", "est_unity_y", "est_unity_z",
                "distance_m", "severity", "confidence",
                "first_detected_at", "last_seen_at", "avoidance_action", "status", "sightings",
            ]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for hz in hazard_records:
                wxyz = hz.get("estimated_world_xyz", [0.0, 0.0, 0.0])
                w.writerow({
                    "hazard_id": hz.get("hazard_id", ""),
                    "hazard_type": hz.get("hazard_type", ""),
                    "coordinate_frame": hz.get("coordinate_frame", ""),
                    "est_unity_x": wxyz[0],
                    "est_unity_y": wxyz[1],
                    "est_unity_z": wxyz[2],
                    "distance_m": hz.get("distance_m", 0.0),
                    "severity": hz.get("severity", ""),
                    "confidence": hz.get("confidence", 0.0),
                    "first_detected_at": hz.get("first_detected_at", ""),
                    "last_seen_at": hz.get("last_seen_at", ""),
                    "avoidance_action": hz.get("avoidance_action", ""),
                    "status": hz.get("status", ""),
                    "sightings": hz.get("sightings", 1),
                })

        self._exported_files = {
            "summary_json": str(summary_path),
            "path_csv": str(path_csv),
            "hazard_csv": str(hazard_csv),
        }
        return dict(self._exported_files)

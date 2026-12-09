"""
rover_ai/obstacle_detector.py
=============================
Upgraded lunar obstacle, pothole/crater, and traversability detector combining:
  - Back-projected Rover Native Frame 3D elevation above local ground (protruding rocks/boulders).
  - Negative-elevation depression & depth-discontinuity detection (potholes, craters, drop-offs).
  - Trained obstacle-protrusion probability map (masked against image-border & flat-plane artifacts).
  - Macro-scale terrain slope estimation (steep crater walls / ridges at wheel-footprint scale).
  - Bidirectional compact rock/shadow contrast cue (detects BOTH sunlit bright rocks AND
    darker-than-ground Unity simulated rocks while rejecting thin linear mast shadows).

Hazard Classes:
  0 = Safe / Traversable
  1 = Small Rock
  2 = Large Rock / Boulder
  3 = Steep Slope
  4 = Sky / Out-of-Range
  5 = Pothole / Crater Depression
"""

from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np

from rover_ai.depth_model import DepthEstimate
from rover_ai.features import backproject_depth_to_rover

# Hazard class IDs
HAZARD_SAFE = 0
HAZARD_SMALL_ROCK = 1
HAZARD_LARGE_ROCK = 2
HAZARD_STEEP_SLOPE = 3
HAZARD_SKY = 4
HAZARD_POTHOLE = 5
HAZARD_UNEVEN = 6

HAZARD_NAMES = {
    HAZARD_SAFE: "none",
    HAZARD_SMALL_ROCK: "small_rock",
    HAZARD_LARGE_ROCK: "large_rock_or_boulder",
    HAZARD_STEEP_SLOPE: "steep_terrain",
    HAZARD_SKY: "sky",
    HAZARD_POTHOLE: "pothole_or_crater",
    HAZARD_UNEVEN: "uneven_terrain",
}


@dataclass
class DetectorConfig:
    small_rock_height_m: float = 0.18
    large_rock_height_m: float = 0.36
    pothole_depth_m: float = 0.18         # negative elevation depression below local ground (m)
    pothole_depth_jump_m: float = 0.42    # sudden local positive depth discontinuity (pit/drop-off)
    uneven_roughness_m: float = 0.14      # local 3D elevation std indicating rough/uneven regolith
    obs_prob_threshold: float = 0.56
    max_traversable_slope_deg: float = 28.0
    corridor_min_x_m: float = 1.25        # catch close rocks right in front of the 0.96 m front bumper
    corridor_max_x_m: float = 16.0        # look-ahead planning horizon
    center_half_width_m: float = 1.05     # rover width (~1.50 m) + safety margin
    side_outer_width_m: float = 3.6       # left/right turn evaluation wings
    min_obstacle_area_px: int = 20        # reject tiny noise flecks / micro-pebbles
    min_sector_obstacle_px: int = 16      # require genuine obstacle footprint before dropping sector clearance
    border_ignore_px: int = 5             # ignore 5 px border where blur/Sobel padding can create edge artifacts
    flat_plane_std_floor: float = 0.015   # smooth uniform surfaces (e.g. skirt) are not protruding rocks


@dataclass
class ObstacleDetectionResult:
    hazard_mask: np.ndarray               # (H, W) uint8 class IDs 0..6
    slope_deg: np.ndarray                 # (H, W) float32 estimated terrain slope
    elevation_m: np.ndarray               # (H, W) float32 estimated height above rover ground
    nearest_distance_m: float
    left_distance_m: float
    center_distance_m: float
    right_distance_m: float
    left_obstacle_ratio: float
    center_obstacle_ratio: float
    right_obstacle_ratio: float
    left_safety_score: float              # [0, 1] higher = safer
    center_safety_score: float
    right_safety_score: float
    steep_terrain_ratio: float
    obstacle_count: int
    boxes: list[dict] = field(default_factory=list)
    # Upgraded hazard & pothole telemetry
    pothole_detected: bool = False
    pothole_ratio: float = 0.0
    has_large_center_obstacle: bool = False
    dominant_obstacle_type: str = "none"
    left_hazard_type: str = "none"
    center_hazard_type: str = "none"
    right_hazard_type: str = "none"
    valid_ground_ratio: float = 1.0
    nearest_obstacle_rover_xyz: list[float] | None = None


# Pre-allocated constant morphological kernels (zero per-frame kernel allocation)
_K_ELLIPSE_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_ELLIPSE_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K_ELLIPSE_7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K_ELLIPSE_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_K_RECT_3 = np.ones((3, 3), dtype=np.uint8)
_K_RECT_5 = np.ones((5, 5), dtype=np.uint8)
_K_SKY_17x11 = np.ones((17, 11), dtype=np.uint8)
_K_SHAD_9x9 = np.ones((9, 9), dtype=np.uint8)


def detect_obstacles(est: DepthEstimate, cfg: DetectorConfig = DetectorConfig()) -> ObstacleDetectionResult:
    """Analyze a DepthEstimate in Rover Native Frame (+X fwd, +Y right, +Z down)."""
    H, W = est.depth_m.shape
    pts_r = backproject_depth_to_rover(est.depth_m, est.d_rov, est.cam_pos_rover)
    x_fwd = pts_r[:, :, 0]
    y_right = pts_r[:, :, 1]
    elev_m = -pts_r[:, :, 2]  # elevation UP (+ is above rover origin ground plane)

    # Exclude outer border pixels where convolution/gradient edge padding causes false stripes
    interior = np.zeros((H, W), dtype=bool)
    b = cfg.border_ignore_px
    interior[b:H - b, b:W - b] = True

    valid = (~est.sky_mask) & np.isfinite(est.depth_m) & (est.depth_m < 55.0)
    valid_int = valid & interior

    # Vectorized row-wise local ground baseline elevation (clamped to [-0.05, 0.45] m so a large dark
    # rock cannot drag row_med deeply negative and flag flat sunlit ground beside it as a rock).
    row_med = np.full((H, 1), 0.03, dtype=np.float32)
    any_row = np.any(valid_int, axis=1)
    if np.any(any_row):
        masked_rows = np.where(valid_int[any_row], elev_m[any_row], np.nan)
        row_med[any_row, 0] = np.clip(np.nanmedian(masked_rows, axis=1), -0.05, 0.45).astype(np.float32)
    protrusion_m = np.where(valid_int, elev_m - row_med, 0.0)

    # Local 3D surface baseline removes gentle camera-roll / flat-plane tilt drift while keeping true rocks & pits
    elev_f32 = elev_m.astype(np.float32, copy=False)
    elev_smooth = cv2.GaussianBlur(elev_f32, (31, 31), 9.0)
    local_protrusion_m = np.where(valid_int, elev_f32 - elev_smooth, 0.0)

    # Local depth discontinuity maps:
    #   depth_drop_m > 0  -> sudden further depth (pothole / crater / drop-off)
    #   depth_front_jump > 0 -> object protruding closer than local terrain (rocks & partially hidden crest rocks)
    depth_smooth = cv2.GaussianBlur(est.depth_m.astype(np.float32, copy=False), (15, 15), 4.0)
    depth_drop_m = np.where(valid_int, est.depth_m - depth_smooth, 0.0)
    depth_front_jump = np.where(valid_int, depth_smooth - est.depth_m, 0.0)

    # Single native 3-channel SIMD GaussianBlur for macro-scale terrain slope estimation
    pts_smooth = cv2.GaussianBlur(pts_r.astype(np.float32, copy=False), (15, 15), 4.5)
    dx_u = np.gradient(pts_smooth, axis=1)
    dx_v = np.gradient(pts_smooth, axis=0)
    normals = np.cross(dx_v, dx_u)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    n_hat = np.divide(normals, n_len, out=np.zeros_like(normals), where=n_len > 1e-6)
    cos_up = np.clip(np.abs(n_hat[:, :, 2]), 0.0, 1.0)
    slope_deg = np.rad2deg(np.arccos(cos_up)).astype(np.float32)
    slope_deg = np.where(valid_int, slope_deg, 0.0)

    # Visual texture & bidirectional contrast cues (supports both LuSNAR & Unity lighting)
    gray = cv2.cvtColor(est.rgb_resized, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    local_bg = cv2.GaussianBlur(gray, (25, 25), 7.5)
    wide_bg = cv2.GaussianBlur(gray, (41, 41), 12.0)
    sq_bg = cv2.GaussianBlur(gray * gray, (11, 11), 3.0)
    mean_11 = cv2.GaussianBlur(gray, (11, 11), 3.0)
    local_std = np.sqrt(np.maximum(sq_bg - mean_11 * mean_11, 0.0))
    has_texture = local_std >= cfg.flat_plane_std_floor

    # Exclude band directly beneath black lunar sky / slanted terrain edges where bright-regolith-to-black-space
    # contrast mimics a boulder+shadow edge in monocular features (real distant boulders remain detected at >= 11m
    # or when genuinely elevated > 0.34m above ground).
    sky_near = cv2.dilate(est.sky_mask.astype(np.uint8), _K_SKY_17x11) > 0
    sky_edge_suppress = sky_near & (x_fwd < 11.5) & (elev_m < 0.34)

    # Cast shadow proximity (exclude sky pixels so black space never acts as a rock cast shadow!)
    dark_shadow = (gray < 0.16) & valid_int & (~sky_near)
    shadow_dil = cv2.dilate(dark_shadow.astype(np.uint8), _K_SHAD_9x9) > 0

    # On smooth uniform planes (e.g. flat surrounding skirt) rely on local 3D jumps so linear tilt/border drift
    # cannot create phantom stripes; on textured terrain retain full row-baseline protrusion for large boulders.
    eff_protrusion_m = np.where(has_texture, protrusion_m, local_protrusion_m)

    # 1) Sunlit rock brighter than surrounding regolith (LuSNAR boulders / bright rocks)
    bright_rock = ((gray - local_bg) > 0.22) & (gray > 0.45) & shadow_dil & valid_int & (~sky_edge_suppress) & (x_fwd < 16.0)
    # 2) Darker-than-ground compact rock body (Unity SimulatedLunarRock on bright sunlit regolith;
    #    requiring x_fwd >= 3.1 m + 5x5 elliptical opening rejects the rover's near-field mast shadow;
    #    also catch very close large dark boulders < 3.1 m when compactly wide >= 9x9 ellipse)
    dark_rock_mid = (
        ((wide_bg - gray) > 0.22)
        & (gray > 0.15)
        & (gray < 0.68)
        & valid_int
        & (~sky_near)
        & (x_fwd >= 3.1)
        & (x_fwd < 12.0)
    )
    dark_rock_close = (
        ((wide_bg - gray) > 0.20)
        & (gray > 0.10)
        & (gray < 0.66)
        & valid_int
        & (~sky_near)
        & (x_fwd >= cfg.corridor_min_x_m)
        & (x_fwd < 3.5)
    )
    dark_rock = (
        (cv2.morphologyEx(dark_rock_mid.astype(np.uint8), cv2.MORPH_OPEN, _K_ELLIPSE_5) > 0)
        | (cv2.morphologyEx(dark_rock_close.astype(np.uint8), cv2.MORPH_OPEN, _K_ELLIPSE_9) > 0)
    )

    # 2b) Structurally validated smooth/shaded discrete rock detector (catches close & mid-range gray rocks
    #     that are wider than wide_bg's 41 px blur or have smooth shaded interiors while rejecting mottled
    #     granular regolith via silhouette-to-interior gradient ratio + interior coherence + compactness).
    shaded_rock_small = np.zeros((H, W), dtype=bool)
    shaded_rock_large = np.zeros((H, W), dtype=bool)
    row_g75 = np.full((H, 1), 0.75, dtype=np.float32)
    any_g_row = np.any(valid, axis=1)
    if np.any(any_g_row):
        masked_g = np.where(valid[any_g_row], gray[any_g_row], np.nan)
        row_g75[any_g_row, 0] = np.nanpercentile(masked_g, 75, axis=1).astype(np.float32)

    shaded_cand_raw = (
        ((row_g75 - gray) > 0.15)
        & (gray > 0.15)
        & (gray < 0.70)
        & valid
        & (~sky_near)
        & (x_fwd >= cfg.corridor_min_x_m)
        & (x_fwd < 13.5)
    )
    shaded_open = cv2.morphologyEx(shaded_cand_raw.astype(np.uint8), cv2.MORPH_OPEN, _K_ELLIPSE_5)
    if np.any(shaded_open):
        mean5 = cv2.GaussianBlur(gray, (5, 5), 1.5)
        sq5 = cv2.GaussianBlur(gray * gray, (5, 5), 1.5)
        std5 = np.sqrt(np.maximum(sq5 - mean5 * mean5, 0.0))
        gx_s = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_s = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx_s, gy_s)

        s_num, s_lbl, s_stats, _ = cv2.connectedComponentsWithStats(shaded_open, connectivity=8)
        for sid in range(1, s_num):
            s_area = int(s_stats[sid, cv2.CC_STAT_AREA])
            if s_area < 45:
                continue
            sbx = int(s_stats[sid, cv2.CC_STAT_LEFT])
            sby = int(s_stats[sid, cv2.CC_STAT_TOP])
            sbw = int(s_stats[sid, cv2.CC_STAT_WIDTH])
            sbh = int(s_stats[sid, cv2.CC_STAT_HEIGHT])
            fill_ratio = s_area / float(max(sbw * sbh, 1))
            if fill_ratio < 0.62:
                continue

            sub_m = s_lbl[sby:sby + sbh, sbx:sbx + sbw] == sid
            sub_x = x_fwd[sby:sby + sbh, sbx:sbx + sbw][sub_m]
            if len(sub_x) == 0:
                continue
            d15 = float(np.percentile(sub_x, 15))

            ero = cv2.erode(sub_m.astype(np.uint8), _K_RECT_3) > 0
            # Pad ROI by 2 px so border silhouette ring is measured strictly on valid non-edge neighbors
            y0, y1 = max(0, sby - 2), min(H, sby + sbh + 2)
            x0, x1 = max(0, sbx - 2), min(W, sbx + sbw + 2)
            roi_m = (s_lbl[y0:y1, x0:x1] == sid).astype(np.uint8)
            roi_ring = (cv2.dilate(roi_m, _K_RECT_5) > 0) & (cv2.erode(roi_m, _K_RECT_3) == 0) & valid[y0:y1, x0:x1]
            # Exclude 2 px image edge where Sobel padding drops to zero
            if y0 == 0:
                roi_ring[:2, :] = False
            if y1 == H:
                roi_ring[-2:, :] = False
            if x0 == 0:
                roi_ring[:, :2] = False
            if x1 == W:
                roi_ring[:, -2:] = False

            ring_g = float(np.mean(gmag[y0:y1, x0:x1][roi_ring])) if np.any(roi_ring) else 0.0
            in_g_vals = gmag[sby:sby + sbh, sbx:sbx + sbw][ero] if np.any(ero) else gmag[sby:sby + sbh, sbx:sbx + sbw][sub_m]
            in_std_vals = std5[sby:sby + sbh, sbx:sbx + sbw][ero] if np.any(ero) else std5[sby:sby + sbh, sbx:sbx + sbw][sub_m]
            in_g = float(np.median(in_g_vals))
            in_std = float(np.median(in_std_vals))
            sil_ratio = ring_g / max(in_g, 0.05)
            has_shad = bool(np.any(shadow_dil[sby:sby + sbh, sbx:sbx + sbw][sub_m]))

            # Large close/mid smooth rock dome (sharp outer silhouette enclosing coherent low-noise face)
            is_large_shaded = (s_area >= 220) and (in_std <= 0.045) and (sil_ratio >= 2.20) and (fill_ratio >= 0.64)
            # Medium mid-range rock (distinct compact dome with strong silhouette or cast shadow)
            is_mid_shaded = (
                (s_area >= 50)
                and (d15 >= 2.3)
                and (fill_ratio >= 0.66)
                and (ring_g >= 0.60)
                and (
                    (sil_ratio >= 2.90 and in_std <= 0.060)
                    or (has_shad and sil_ratio >= 2.10 and in_std <= 0.068)
                )
            )
            if is_large_shaded:
                shaded_rock_large[sby:sby + sbh, sbx:sbx + sbw] |= sub_m
            elif is_mid_shaded:
                shaded_rock_small[sby:sby + sbh, sbx:sbx + sbw] |= sub_m

    # 2c) Foreground depth-discontinuity rock cue (catches partially hidden rocks peeking over terrain ridges)
    geo_protrusion_rock = (
        valid_int
        & (~sky_edge_suppress)
        & (x_fwd >= cfg.corridor_min_x_m)
        & (x_fwd < 13.0)
        & (depth_front_jump > np.maximum(0.32, 0.08 * est.depth_m))
        & ((local_protrusion_m > 0.09) | (elev_m > 0.14))
    )

    visual_rock_cue = bright_rock | dark_rock | shaded_rock_small | shaded_rock_large | geo_protrusion_rock

    # 3) Pothole / crater depression detection (inside 11 m planning band, clear of asymptotic horizon)
    dark_pit_raw = (gray < 0.13) & ((local_bg - gray) > 0.26) & valid_int & (~sky_near) & (x_fwd >= cfg.corridor_min_x_m) & (x_fwd < 11.0)
    dark_pit_compact = cv2.morphologyEx(dark_pit_raw.astype(np.uint8), cv2.MORPH_OPEN, _K_ELLIPSE_5) > 0
    pothole_mask = valid_int & (~sky_near) & (x_fwd < 11.0) & (
        ((eff_protrusion_m < -cfg.pothole_depth_m) & (local_protrusion_m < -0.10))
        | (depth_drop_m > np.maximum(cfg.pothole_depth_jump_m, 0.12 * est.depth_m))
        | (dark_pit_compact & (eff_protrusion_m <= 0.04))
    )

    # Suppress false obs_prob triggers on uniform low-texture flat surfaces and slanted sky-edge halos,
    # while preserving valid obstacle probabilities on structurally verified smooth-shaded rock domes.
    reliable_obs_prob = np.where(
        (has_texture | shaded_rock_small | shaded_rock_large) & valid_int & (~sky_edge_suppress),
        est.obstacle_prob,
        0.0,
    )

    # 4) Uneven / rough terrain detection from local 3D elevation standard deviation
    elev_mean_11 = cv2.GaussianBlur(elev_f32, (11, 11), 3.0)
    elev_sq_11 = cv2.GaussianBlur(elev_f32 * elev_f32, (11, 11), 3.0)
    elev_std_11 = np.sqrt(np.maximum(elev_sq_11 - elev_mean_11 * elev_mean_11, 0.0))
    uneven_mask = (
        valid_int
        & has_texture
        & (~sky_near)
        & (x_fwd >= cfg.corridor_min_x_m)
        & (x_fwd < 11.0)
        & (elev_std_11 > cfg.uneven_roughness_m)
        & (slope_deg > 16.0)
    )

    # Classify hazard mask (priority: uneven < steep < pothole < small_rock < large_rock < sky)
    hazard = np.full((H, W), HAZARD_SAFE, dtype=np.uint8)
    steep_mask = valid_int & (~sky_edge_suppress) & (slope_deg > cfg.max_traversable_slope_deg) & (np.abs(eff_protrusion_m) > 0.15) & (x_fwd < 22.0)
    # Require genuine elevation or local protrusion above ground plane so shifted row medians never flag flat regolith
    elev_rock_ok = (eff_protrusion_m > cfg.small_rock_height_m) & ((elev_m > 0.14) | (local_protrusion_m > 0.14)) & (~sky_edge_suppress)
    small_rock_mask = valid_int & (
        elev_rock_ok
        | (reliable_obs_prob > cfg.obs_prob_threshold)
        | visual_rock_cue
    )
    large_rock_mask = valid_int & (~sky_edge_suppress) & (
        ((eff_protrusion_m > cfg.large_rock_height_m) & ((elev_m > 0.28) | (local_protrusion_m > 0.22)))
        | ((reliable_obs_prob > 0.74) & (eff_protrusion_m > 0.12) & (elev_m > 0.14))
        | shaded_rock_large
    )

    hazard[uneven_mask] = HAZARD_UNEVEN
    hazard[steep_mask] = HAZARD_STEEP_SLOPE
    hazard[pothole_mask] = HAZARD_POTHOLE
    hazard[small_rock_mask] = HAZARD_SMALL_ROCK
    hazard[large_rock_mask] = HAZARD_LARGE_ROCK
    hazard[est.sky_mask] = HAZARD_SKY

    # Morphological cleanup of isolated speckle noise on obstacle binary mask
    obs_bin = (
        (hazard == HAZARD_SMALL_ROCK)
        | (hazard == HAZARD_LARGE_ROCK)
        | (hazard == HAZARD_STEEP_SLOPE)
        | (hazard == HAZARD_POTHOLE)
        | (hazard == HAZARD_UNEVEN)
    ).astype(np.uint8)
    obs_clean = cv2.morphologyEx(obs_bin, cv2.MORPH_OPEN, _K_ELLIPSE_3)

    # Extract connected obstacle regions with ROI slicing (skips full-frame mask scans)
    boxes: list[dict] = []
    filtered_obs = np.zeros_like(obs_clean, dtype=bool)
    if np.any(obs_clean):
        num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(obs_clean, connectivity=8)
    else:
        num_lbl = 1
        lbl_img = None
        stats = None
    for cid in range(1, num_lbl):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        if area_px < cfg.min_obstacle_area_px:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_mask = lbl_img[by:by + bh, bx:bx + bw] == cid
        x_vals = x_fwd[by:by + bh, bx:bx + bw][sub_mask]
        y_vals = y_right[by:by + bh, bx:bx + bw][sub_mask]
        if len(x_vals) == 0:
            continue
        dist_m = float(np.percentile(x_vals, 15))  # leading edge distance of obstacle
        if dist_m > 35.0 or dist_m < 0.8:
            continue
        filtered_obs[by:by + bh, bx:bx + bw] |= sub_mask
        lat_m = float(np.median(y_vals))
        sub_prot = protrusion_m[by:by + bh, bx:bx + bw][sub_mask]
        max_h = float(np.max(sub_prot))
        min_h = float(np.min(sub_prot))

        # Determine dominant hazard kind for this connected region
        h_vals = hazard[by:by + bh, bx:bx + bw][sub_mask]
        n_large = int(np.count_nonzero(h_vals == HAZARD_LARGE_ROCK))
        n_pot = int(np.count_nonzero(h_vals == HAZARD_POTHOLE))
        n_steep = int(np.count_nonzero(h_vals == HAZARD_STEEP_SLOPE))
        n_small = int(np.count_nonzero(h_vals == HAZARD_SMALL_ROCK))
        n_uneven = int(np.count_nonzero(h_vals == HAZARD_UNEVEN))

        if n_pot > max(n_large, n_small) and n_pot >= int(0.35 * area_px):
            kind = "pothole_or_crater"
        elif n_large > 0 or area_px >= 110:
            kind = "large_rock_or_boulder"
        elif n_steep > n_small and n_small == 0:
            kind = "steep_terrain"
        elif n_uneven > max(n_small, n_steep) and n_small == 0:
            kind = "uneven_terrain"
        else:
            kind = "small_rock"

        # Compute hazard severity & perception confidence
        prob_mean = float(np.mean(reliable_obs_prob[by:by + bh, bx:bx + bw][sub_mask]))
        mag = abs(min_h) if kind == "pothole_or_crater" else max(max_h, 0.0)
        area_score = min(1.0, area_px / 140.0)
        conf = float(np.clip(0.42 + 0.30 * prob_mean + 0.28 * min(1.0, mag / 0.45 + 0.35 * area_score), 0.35, 0.98))
        if (dist_m < 3.0 and kind in ("large_rock_or_boulder", "pothole_or_crater")) or dist_m < 2.3:
            severity = "CRITICAL"
        elif kind in ("large_rock_or_boulder", "pothole_or_crater") or dist_m < 4.5:
            severity = "HIGH"
        elif kind in ("steep_terrain", "small_rock") and dist_m < 8.5:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        est_h = round(min_h if kind == "pothole_or_crater" else max(max_h, 0.0), 2)
        boxes.append({
            "kind": kind,
            "bbox_px": [
                int(stats[cid, cv2.CC_STAT_LEFT]),
                int(stats[cid, cv2.CC_STAT_TOP]),
                int(stats[cid, cv2.CC_STAT_WIDTH]),
                int(stats[cid, cv2.CC_STAT_HEIGHT]),
            ],
            "area_px": area_px,
            "distance_m": round(dist_m, 2),
            "lateral_y_m": round(lat_m, 2),
            "est_height_m": est_h,
            "rover_native_xyz": [round(dist_m, 2), round(lat_m, 2), round(-est_h, 2)],
            "severity": severity,
            "confidence": round(conf, 2),
            "sector": "CENTER" if abs(lat_m) <= cfg.center_half_width_m else ("LEFT" if lat_m < 0 else "RIGHT"),
        })

    boxes.sort(key=lambda bx: bx["distance_m"])

    # Update hazard mask to drop tiny filtered speckle
    speckle = (obs_bin > 0) & (~filtered_obs)
    hazard[speckle] = HAZARD_SAFE

    # Evaluate LEFT / CENTER / RIGHT navigation corridors in Rover Native Frame
    in_range = valid_int & (x_fwd >= cfg.corridor_min_x_m) & (x_fwd <= cfg.corridor_max_x_m)
    m_center = in_range & (np.abs(y_right) <= cfg.center_half_width_m)
    m_left = in_range & (y_right < -cfg.center_half_width_m) & (y_right >= -cfg.side_outer_width_m)
    m_right = in_range & (y_right > cfg.center_half_width_m) & (y_right <= cfg.side_outer_width_m)

    def eval_sector(sec_mask: np.ndarray) -> tuple[float, float, float, str]:
        n_sec = int(np.count_nonzero(sec_mask))
        if n_sec == 0:
            return cfg.corridor_max_x_m, 0.0, 0.5, "none"
        sec_obs = sec_mask & filtered_obs
        n_obs = int(np.count_nonzero(sec_obs))
        ratio = n_obs / float(n_sec)
        if n_obs >= cfg.min_sector_obstacle_px:
            # 15th percentile gives robust leading edge without stray noise pixels collapsing clearance
            d_near = float(np.percentile(x_fwd[sec_obs], 15))
            # Dominant hazard inside this sector
            sec_h = hazard[sec_obs]
            counts = {
                "large_rock_or_boulder": int(np.count_nonzero(sec_h == HAZARD_LARGE_ROCK)),
                "pothole_or_crater": int(np.count_nonzero(sec_h == HAZARD_POTHOLE)),
                "small_rock": int(np.count_nonzero(sec_h == HAZARD_SMALL_ROCK)),
                "steep_terrain": int(np.count_nonzero(sec_h == HAZARD_STEEP_SLOPE)),
                "uneven_terrain": int(np.count_nonzero(sec_h == HAZARD_UNEVEN)),
            }
            dom_h = max(counts, key=counts.get)
            if counts[dom_h] == 0:
                dom_h = "small_rock"
        else:
            d_near = cfg.corridor_max_x_m
            dom_h = "none"

        # Safety score [0..1]: distance clearance (65%) + free area (35%) - extra pothole/large-rock penalty
        dist_term = np.clip((d_near - cfg.corridor_min_x_m) / (cfg.corridor_max_x_m - cfg.corridor_min_x_m), 0.0, 1.0)
        free_term = np.clip(1.0 - ratio * 3.5, 0.0, 1.0)
        extra_pen = 0.08 if dom_h in ("pothole_or_crater", "large_rock_or_boulder") and d_near < 6.5 else 0.0
        score = float(np.clip(0.65 * dist_term + 0.35 * free_term - extra_pen, 0.0, 1.0))
        return round(d_near, 2), round(ratio, 4), round(score, 4), dom_h

    d_left, r_left, s_left, h_left = eval_sector(m_left)
    d_center, r_center, s_center, h_center = eval_sector(m_center)
    d_right, r_right, s_right, h_right = eval_sector(m_right)

    nearest_all = min(d_left, d_center, d_right)
    corridor_boxes = [bx for bx in boxes if bx["distance_m"] <= cfg.corridor_max_x_m]
    if corridor_boxes:
        nearest_all = min(nearest_all, corridor_boxes[0]["distance_m"])

    valid_n = max(int(np.count_nonzero(in_range)), 1)
    steep_ratio = float(np.count_nonzero(in_range & (hazard == HAZARD_STEEP_SLOPE))) / valid_n
    pothole_ratio = float(np.count_nonzero(in_range & (hazard == HAZARD_POTHOLE))) / valid_n
    pothole_detected = (
        (h_center == "pothole_or_crater")
        or (h_left == "pothole_or_crater")
        or (h_right == "pothole_or_crater")
        or any(bx["kind"] == "pothole_or_crater" and bx["distance_m"] < 12.0 for bx in boxes)
    )

    has_large_center = (
        (h_center == "large_rock_or_boulder" and d_center < 6.5)
        or (r_center > 0.22 and d_center < 5.5)
        or any(
            bx["sector"] == "CENTER"
            and bx["kind"] == "large_rock_or_boulder"
            and bx["distance_m"] < 6.5
            for bx in boxes
        )
    )

    # Pick dominant obstacle type for dashboard reporting (prioritize CENTER, then nearest side)
    if h_center != "none":
        dominant_type = h_center
    elif d_left <= d_right and h_left != "none":
        dominant_type = h_left
    elif h_right != "none":
        dominant_type = h_right
    elif corridor_boxes:
        dominant_type = corridor_boxes[0]["kind"]
    else:
        dominant_type = "none"

    valid_ground_ratio = float(np.count_nonzero(valid_int)) / float(max(H * W, 1))
    nearest_rover_xyz = corridor_boxes[0]["rover_native_xyz"] if corridor_boxes else (
        boxes[0]["rover_native_xyz"] if boxes else None
    )

    return ObstacleDetectionResult(
        hazard_mask=hazard,
        slope_deg=slope_deg,
        elevation_m=elev_m.astype(np.float32),
        nearest_distance_m=round(nearest_all, 2),
        left_distance_m=d_left,
        center_distance_m=d_center,
        right_distance_m=d_right,
        left_obstacle_ratio=r_left,
        center_obstacle_ratio=r_center,
        right_obstacle_ratio=r_right,
        left_safety_score=s_left,
        center_safety_score=s_center,
        right_safety_score=s_right,
        steep_terrain_ratio=round(steep_ratio, 4),
        obstacle_count=len(boxes),
        boxes=boxes[:25],
        pothole_detected=pothole_detected,
        pothole_ratio=round(pothole_ratio, 4),
        has_large_center_obstacle=has_large_center,
        dominant_obstacle_type=dominant_type,
        left_hazard_type=h_left,
        center_hazard_type=h_center,
        right_hazard_type=h_right,
        valid_ground_ratio=round(valid_ground_ratio, 4),
        nearest_obstacle_rover_xyz=nearest_rover_xyz,
    )


def render_obstacle_overlay(
    est: DepthEstimate,
    det: ObstacleDetectionResult,
    command: str,
    nav_state: str = "EXPLORE",
    out_size: tuple[int, int] = (320, 320),
) -> np.ndarray:
    """Create a crisp annotated RGB obstacle, pothole & corridor overlay for the dashboard."""
    base = est.rgb_resized.copy()
    overlay = base.copy()

    # Color tint per hazard class
    overlay[det.hazard_mask == HAZARD_SAFE] = (0.78 * base[det.hazard_mask == HAZARD_SAFE] + 0.22 * np.array([30, 180, 90])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_SMALL_ROCK] = (0.35 * base[det.hazard_mask == HAZARD_SMALL_ROCK] + 0.65 * np.array([255, 190, 20])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_LARGE_ROCK] = (0.25 * base[det.hazard_mask == HAZARD_LARGE_ROCK] + 0.75 * np.array([255, 45, 45])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_STEEP_SLOPE] = (0.35 * base[det.hazard_mask == HAZARD_STEEP_SLOPE] + 0.65 * np.array([220, 60, 240])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_POTHOLE] = (0.25 * base[det.hazard_mask == HAZARD_POTHOLE] + 0.75 * np.array([20, 175, 255])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_UNEVEN] = (0.40 * base[det.hazard_mask == HAZARD_UNEVEN] + 0.60 * np.array([255, 130, 30])).astype(np.uint8)
    overlay[det.hazard_mask == HAZARD_SKY] = [10, 14, 24]

    vis = cv2.resize(overlay, out_size, interpolation=cv2.INTER_NEAREST)
    sx = out_size[0] / float(est.rgb_resized.shape[1])
    sy = out_size[1] / float(est.rgb_resized.shape[0])

    # Draw bounding boxes and distances for nearest obstacles
    for bx in det.boxes[:10]:
        x, y, w, h = bx["bbox_px"]
        p1 = (int(x * sx), int(y * sy))
        p2 = (int((x + w) * sx), int((y + h) * sy))
        col = {
            "large_rock_or_boulder": (255, 50, 50),
            "pothole_or_crater": (30, 200, 255),
            "steep_terrain": (220, 70, 255),
            "uneven_terrain": (255, 140, 35),
            "small_rock": (255, 200, 40),
        }.get(bx["kind"], (255, 200, 40))
        cv2.rectangle(vis, p1, p2, col, 2)
        tag = f"{bx['distance_m']:.1f}m"
        if bx["kind"] == "pothole_or_crater":
            tag = f"PIT {tag}"
        cv2.putText(vis, tag, (p1[0], max(p1[1] - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    # Top status banner showing CMD, STATE, and L/C/R distances
    cmd_col = {
        "FORWARD": (50, 230, 120),
        "LEFT": (60, 190, 255),
        "RIGHT": (255, 195, 50),
        "REVERSE": (255, 130, 40),
        "STOP": (255, 65, 65),
    }.get(command, (220, 220, 220))
    cv2.rectangle(vis, (0, 0), (out_size[0], 42), (14, 18, 26), -1)
    cv2.putText(vis, f"{command} | {nav_state}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, cmd_col, 1, cv2.LINE_AA)
    cv2.putText(
        vis,
        f"L:{det.left_distance_m:.1f}({int(det.left_safety_score*100)}%) C:{det.center_distance_m:.1f}({int(det.center_safety_score*100)}%) R:{det.right_distance_m:.1f}({int(det.right_safety_score*100)}%)",
        (8, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (215, 226, 240),
        1,
        cv2.LINE_AA,
    )
    return vis

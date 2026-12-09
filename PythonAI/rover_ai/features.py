"""
rover_ai/features.py
====================
Shared multi-scale visual + camera-geometry feature extraction for CPU-efficient
monocular lunar depth estimation and obstacle elevation detection.
Uses the validated LuSNAR camera intrinsics and camera_to_rover_transform.npy
without modifying them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf

DEFAULT_PROC_W = 160
DEFAULT_PROC_H = 160
MAX_DEPTH_M = 60.0
MIN_DEPTH_M = 1.0


def compute_flat_ground_prior(width: int = DEFAULT_PROC_W, height: int = DEFAULT_PROC_H) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytical flat-ground optical-axis Z depth prior and ray
    geometry at processing resolution (width x height) from the validated
    camera_to_rover_transform.npy.

    Returns:
        z_flat_m: (H, W) float32 flat-ground optical-axis Z prior clipped to [1.0, 60.0]
        d_rov:    (H, W, 3) float32 rover-frame ray direction per unit optical-axis Z
        horizon_mask: (H, W) bool True where camera ray points at/above horizontal (sky/far)
    """
    T = np.load(lf.TRANSFORM_NPY)
    R = T[:3, :3]
    cam_z_rover = float(T[2, 3])  # -1.5 m (1.5 m above z_rover = 0 ground plane)

    # Scale intrinsics consistently from 1024x1024 to (width x height)
    sx = width / float(lf.IMAGE_WIDTH)
    sy = height / float(lf.IMAGE_HEIGHT)
    fx = lf.FX * sx
    fy = lf.FY * sy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    v, u = np.indices((height, width), dtype=np.float64)
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    d_rov = d_cam @ R.T
    d_rov_z = d_rov[:, :, 2]  # positive = downward toward ground (+Z down)

    horizon_mask = d_rov_z <= 0.015
    # Ground plane is approx z_rover = -0.025 m (median verified regolith height)
    h_above_ground = -0.025 - cam_z_rover  # ~ 1.475 m
    z_flat = np.where(horizon_mask, MAX_DEPTH_M, h_above_ground / np.maximum(d_rov_z, 0.015))
    z_flat = np.clip(z_flat, MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
    return z_flat, d_rov.astype(np.float32), horizon_mask


def backproject_depth_to_rover(depth_m: np.ndarray, d_rov: np.ndarray, cam_pos: np.ndarray) -> np.ndarray:
    """Back-project a (H, W) optical-axis depth map into Rover Native Frame (H, W, 3)."""
    return cam_pos.reshape(1, 1, 3).astype(np.float32) + depth_m[..., None].astype(np.float32) * d_rov


def detect_lunar_sky_mask(rgb_small: np.ndarray, horizon_mask: np.ndarray) -> np.ndarray:
    """Detect black airless lunar sky / off-mesh space pixels connected to the top border.
    - Above v=0.46*H: classifies dark pixels (gray < 26) connected to row 0 as sky.
    - Down to v=0.76*H: classifies pure-black airless space (gray < 12) connected to row 0
      as off-terrain sky (handles slanted terrain edges when placeholder skirt is disabled
      without misclassifying disconnected shadows on the lunar ground)."""
    gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape

    # Standard dark lunar sky above nominal horizon (46% height)
    sky = np.zeros((H, W), dtype=np.uint8)
    _, labels = cv2.connectedComponents((gray < 26).astype(np.uint8), connectivity=4)
    top_labels = set(np.unique(labels[0, :]).tolist()) - {0}
    for lbl in top_labels:
        sky[labels == lbl] = 1
    sky[int(H * 0.46):, :] = 0

    # Pure-black space void (e.g. Unity sky RGB~(2,3,5)) connected to top border along slanted terrain edges
    space = np.zeros((H, W), dtype=np.uint8)
    _, s_labels = cv2.connectedComponents((gray < 12).astype(np.uint8), connectivity=4)
    s_top = set(np.unique(s_labels[0, :]).tolist()) - {0}
    for lbl in s_top:
        space[s_labels == lbl] = 1
    space[int(H * 0.76):, :] = 0

    return (sky > 0) | (space > 0) | (horizon_mask & (gray < 30))


def extract_pixel_features(
    rgb: np.ndarray,
    z_flat: np.ndarray,
    d_rov: np.ndarray,
    width: int = DEFAULT_PROC_W,
    height: int = DEFAULT_PROC_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a 24-channel multi-scale visual + geometric feature tensor (H, W, F)
    from an RGB image for fast CPU monocular depth & rock-protrusion prediction."""
    if rgb.shape[0] != height or rgb.shape[1] != width:
        rgb_s = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    else:
        rgb_s = rgb

    gray = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Normalize per-frame brightness gently so model transfers better across lighting shifts
    g_med = float(np.median(gray[int(height * 0.45):, :])) + 1e-4
    g_rel = np.clip(gray / max(g_med, 0.12), 0.0, 3.0) / 3.0

    # Multi-scale Gaussian blur & local contrast (sunlit rock faces vs dark cast shadows)
    b3 = cv2.GaussianBlur(gray, (3, 3), 0.8)
    b9 = cv2.GaussianBlur(gray, (9, 9), 2.5)
    b21 = cv2.GaussianBlur(gray, (21, 21), 6.0)
    b41 = cv2.GaussianBlur(gray, (41, 41), 12.0)

    c_small = b3 - b9
    c_med = b9 - b21
    c_large = b21 - b41

    # Local texture energy (std dev at two scales)
    sq9 = cv2.GaussianBlur(gray * gray, (9, 9), 2.5)
    std9 = np.sqrt(np.maximum(sq9 - b9 * b9, 0.0))
    sq21 = cv2.GaussianBlur(gray * gray, (21, 21), 6.0)
    std21 = np.sqrt(np.maximum(sq21 - b21 * b21, 0.0))

    # Gradients & Laplacian (rock silhouettes and facet boundaries)
    gx = cv2.Sobel(b3, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b3, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gmag_s = cv2.GaussianBlur(gmag, (9, 9), 2.5)
    lap = cv2.Laplacian(b3, cv2.CV_32F, ksize=3)

    # Shadow proximity cue: boulders on the Moon cast stark dark shadows immediately adjacent
    dark_mask = (gray < 0.14).astype(np.float32)
    shadow_near = cv2.GaussianBlur(dark_mask, (15, 15), 4.5)
    bright_mask = (g_rel > 0.48).astype(np.float32)
    bright_near = cv2.GaussianBlur(bright_mask, (15, 15), 4.5)
    rock_pair = bright_near * shadow_near  # bright rock facet next to cast shadow!

    # Vertical luminance profile (row-wise bright protrusion above dark horizon/ground)
    row_mean = np.mean(gray, axis=1, keepdims=True)
    row_anom = b9 - row_mean

    # Geometric features from validated camera ray model
    v_norm = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None] * np.ones((1, width), dtype=np.float32)
    u_norm = np.ones((height, 1), dtype=np.float32) * np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    log_z_flat = np.log(z_flat).astype(np.float32)
    d_rov_z = d_rov[:, :, 2]

    # Nonlinear interactions critical for depth residual above horizon vs ground
    above_hor = (d_rov_z <= 0.025).astype(np.float32)
    bright_above_hor = above_hor * b9

    feats = np.stack(
        [
            np.ones_like(gray),       # 0: bias
            v_norm,                   # 1: vertical image coord
            v_norm * v_norm,          # 2: quadratic vertical
            u_norm * u_norm,          # 3: radial horizontal
            log_z_flat,               # 4: analytical flat-ground log-depth prior
            d_rov_z,                  # 5: ray downward slope
            above_hor,                # 6: above-horizon indicator
            gray,                     # 7: raw luminance
            g_rel,                    # 8: brightness-normalized luminance
            b9,                       # 9: medium-scale luminance
            b21,                      # 10: coarse luminance
            c_small,                  # 11: fine local contrast
            c_med,                    # 12: medium local contrast
            c_large,                  # 13: large local contrast
            std9,                     # 14: medium texture std
            std21,                    # 15: coarse texture std
            gmag,                     # 16: edge magnitude
            gmag_s,                   # 17: smoothed edge density
            gy,                       # 18: vertical edge polarity
            lap,                      # 19: Laplacian curvature
            shadow_near,              # 20: cast shadow proximity
            bright_near,              # 21: sunlit surface proximity
            rock_pair,                # 22: bright-next-to-shadow boulder signature
            row_anom,                 # 23: horizontal row brightness anomaly
            bright_above_hor,         # 24: sunlit rock/mountain protruding above horizon
        ],
        axis=-1,
    ).astype(np.float32)

    return feats, rgb_s, gray

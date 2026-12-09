"""
lusnar_frames.py
================
Shared, side-effect-free definitions for the LuSNAR left-camera -> rover
coordinate transformation. Imported by:

    verify_depth_convention.py
    transform_lunar_pointcloud.py
    validate_camera_to_rover.py
    visualize_rover_frame.py

CONVENTIONS (column vectors everywhere:  p_rover = R @ p_cam + t)
-----------------------------------------------------------------
Rover ("vehicle native") frame   [paper Sec. III, Fig. 5]
    +X forward, +Y right, +Z down, origin = rover centre.
LuSNAR left camera optical frame [paper Sec. III, Fig. 5]
    +X right, +Y down, +Z forward (optical axis).
Existing PLY frame ("PLY frame")  [reconstruct_lunar_pointcloud.py etc.]
    +X right, +Y UP, +Z forward  ->  p_cam = S_PLY_TO_CAM @ p_ply,
    S = diag(1, -1, 1). (A reflection: det = -1. It is NOT part of R.)

Calibration values and where they come from are documented in
coordinate_transformation_report.md.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths (repo-relative by default; override via environment variables)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
PROJECT_DIR = Path(os.environ.get("LUNAR_PROJECT_DIR", str(_HERE)))


def _resolve_lusnar_dataset_dir() -> Path:
    env_dir = os.environ.get("LUSNAR_DATASET_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        PROJECT_DIR / "LuSNAR" / "Moon_1" / "Moon_1",
        PROJECT_DIR.parent / "LuSNAR" / "Moon_1" / "Moon_1",
        Path(r"C:\LunarData\LuSNAR\Moon_1\Moon_1"),
    ):
        if cand.exists():
            return cand
    return PROJECT_DIR / "LuSNAR" / "Moon_1" / "Moon_1"


DATASET_DIR = _resolve_lusnar_dataset_dir()
TIMESTAMP = "1693274724086398208"

INPUT_PLY = DATASET_DIR / "lunar_pointcloud_full_resolution.ply"
OUTPUT_PLY = DATASET_DIR / "lunar_pointcloud_rover_frame.ply"
TRANSFORM_NPY = PROJECT_DIR / "camera_to_rover_transform.npy"
TRANSFORM_TXT = PROJECT_DIR / "camera_to_rover_transform.txt"
MANIFEST_JSON = PROJECT_DIR / "camera_to_rover_manifest.json"
DEPTH_EVIDENCE_JSON = PROJECT_DIR / "depth_convention_evidence.json"
SCREENSHOT_PNG = PROJECT_DIR / "rover_frame_visualization.png"

# ---------------------------------------------------------------------------
# Calibration (see report for provenance)
# ---------------------------------------------------------------------------
IMAGE_WIDTH = 1024              # paper + verified from PNG/PFM headers
IMAGE_HEIGHT = 1024
FX = 610.17784                  # paper / official README ("focal length")
FY = 610.17784                  # square pixels: 80 deg x 80 deg FOV, 1024 x 1024
CX = (IMAGE_WIDTH - 1) / 2.0    # ASSUMPTION (not published); used by existing PLY
CY = (IMAGE_HEIGHT - 1) / 2.0
STEREO_BASELINE_M = 0.310       # paper / README; left y=-0.155, right y=+0.155

# Left navigation camera position in the rover frame (paper Sec. III).
T_CAM_IN_ROVER = np.array([1.0, -0.155, -1.5], dtype=np.float64)

# LiDAR position in the rover frame, axes aligned with rover (paper Sec. III).
T_LIDAR_IN_ROVER = np.array([1.0, 0.0, -1.5], dtype=np.float64)

# Camera pitch (paper Sec. III). Sign convention: AirSim / aerospace
# right-handed rotation about the rover +Y (right) axis, positive = nose up.
# -20 deg therefore tilts the optical axis 20 deg DOWN. Verified empirically
# against LiDAR in verify_depth_convention.py.
CAMERA_PITCH_DEG = -20.0

# Reflection converting the existing PLY frame (Y up) to the camera frame (Y down).
S_PLY_TO_CAM = np.diag([1.0, -1.0, 1.0])

# Base axis permutation (camera optical axes -> rover axes at zero pitch).
# Columns are the rover-frame images of camera +X, +Y, +Z:
#   cam +X (right)   -> rover +Y (right)
#   cam +Y (down)    -> rover +Z (down)
#   cam +Z (forward) -> rover +X (forward)
R_ROVER_FROM_OPTICAL_ZERO_PITCH = np.array(
    [[0.0, 0.0, 1.0],
     [1.0, 0.0, 0.0],
     [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def rot_y(angle_rad: float) -> np.ndarray:
    """Right-handed active rotation about +Y (column-vector convention)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=np.float64)


def camera_to_rover_rotation(pitch_deg: float = CAMERA_PITCH_DEG) -> np.ndarray:
    """R_rover_camera = R_y(pitch) @ R_base  (camera optical -> rover)."""
    return rot_y(np.deg2rad(pitch_deg)) @ R_ROVER_FROM_OPTICAL_ZERO_PITCH


def homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def camera_to_rover_transform(pitch_deg: float = CAMERA_PITCH_DEG) -> np.ndarray:
    """4x4 T_rover_camera for points expressed in the LuSNAR camera frame."""
    return homogeneous(camera_to_rover_rotation(pitch_deg), T_CAM_IN_ROVER)


def invert_rigid(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a rigid transform: [R^T, -R^T t; 0 1]."""
    R, t = T[:3, :3], T[:3, 3]
    return homogeneous(R.T, -R.T @ t)


def apply_transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 T to Nx3 points using column-vector semantics.

    p' = T @ [p;1]  <=>  P' = P @ R.T + t   for row-stacked points P (N x 3).
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got {points.shape}")
    return points @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# Depth reader (LuSNAR layout)
# ---------------------------------------------------------------------------
def read_lusnar_depth(path: Path) -> np.ndarray:
    """Read a LuSNAR PFM depth map in image (top-to-bottom) row order.

    The PFM standard stores rows bottom-to-top, but LuSNAR files are stored
    top-to-bottom (verified: sky label pixels coincide with 65504 'far'
    depth only in raw file order). The existing scripts reach the same
    result via flipud(flipud(raw)).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Depth file not found: {path}")
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Invalid PFM header {header!r} in {path}")
        channels = 3 if header == "PF" else 1
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):
            dims = f.readline().decode("ascii").strip()
        w, h = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        data = np.fromfile(f, ("<" if scale < 0 else ">") + "f4")
    if data.size != w * h * channels:
        raise ValueError(f"PFM size mismatch in {path}: {data.size} != {w * h * channels}")
    data = data.reshape((h, w, channels) if channels == 3 else (h, w)).astype(np.float64)
    data *= abs(scale)
    if data.ndim == 3:
        data = data[:, :, 0]
    return data  # raw file order == image order for LuSNAR


# ---------------------------------------------------------------------------
# Exact binary PLY I/O (xyz double + rgb uchar, as written by Open3D)
# ---------------------------------------------------------------------------
PLY_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def read_ply_xyz_rgb(path: Path):
    """Read a binary little-endian PLY with double xyz + uchar rgb exactly."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PLY file not found: {path}")
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unterminated PLY header in {path}")
            header_lines.append(line.decode("ascii").strip())
            if header_lines[-1] == "end_header":
                break
        offset = f.tell()
    if "format binary_little_endian 1.0" not in header_lines:
        raise ValueError(f"Unsupported PLY format in {path}: {header_lines[:3]}")
    props = [l.split()[1:] for l in header_lines if l.startswith("property")]
    expected = [["double", "x"], ["double", "y"], ["double", "z"],
                ["uchar", "red"], ["uchar", "green"], ["uchar", "blue"]]
    if props != expected:
        raise ValueError(f"Unexpected PLY properties in {path}: {props}")
    n = int(next(l for l in header_lines if l.startswith("element vertex")).split()[2])
    data = np.fromfile(path, dtype=PLY_DTYPE, offset=offset)
    if data.size != n:
        raise ValueError(f"PLY vertex count mismatch in {path}: header {n}, data {data.size}")
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    rgb = np.column_stack([data["red"], data["green"], data["blue"]]).astype(np.uint8)
    return xyz, rgb, header_lines


def write_ply_xyz_rgb(path: Path, xyz: np.ndarray, rgb: np.ndarray, comment: str) -> None:
    path = Path(path)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError("xyz / rgb length mismatch")
    data = np.empty(xyz.shape[0], dtype=PLY_DTYPE)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"element vertex {xyz.shape[0]}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

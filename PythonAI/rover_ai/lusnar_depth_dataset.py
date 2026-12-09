"""
rover_ai/lusnar_depth_dataset.py
================================
Chronological, zero-leakage LuSNAR Moon_1 RGB-Depth dataset loader for training
and evaluating the CNN monocular depth model alongside the calibrated Ridge
Regression baseline.

Data Integrity Guarantees:
  - Matches timestamps strictly between image0/color/*.png and image0/depth/*.pfm.
  - Reads PFM depth using the validated top-to-bottom `lf.read_lusnar_depth`.
  - Treats 65504.0 (>= 65500.0) as invalid sky/far depth sentinel.
  - Excludes sky label pixels (if label exists), non-finite values, <= 0,
    < MIN_DEPTH_M (1.0 m), and >= MAX_DEPTH_M (60.0 m).
  - Resizes RGB (INTER_AREA) and depth/valid mask (INTER_NEAREST) consistently
    to prevent edge interpolation artifacts across sky/boulder boundaries.
  - Uses strict chronological train / val / test partitions separated by
    20-frame (~2.2 s) temporal guard gaps so adjacent video frames NEVER leak
    across splits AND the held-out test set [840..1093] is strictly unseen by
    BOTH the existing Ridge baseline (trained on [0..819]) and the new CNN!
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.features import DEFAULT_PROC_H, DEFAULT_PROC_W, MAX_DEPTH_M, MIN_DEPTH_M

INVALID_SENTINEL = 65504.0
SKY_RGB = np.array([34, 201, 248], dtype=np.uint8)
ROCK_RGB = np.array([232, 250, 80], dtype=np.uint8)


@dataclass
class ChronologicalSplit:
    total_matched: int
    train_stems: list[str]
    val_stems: list[str]
    test_stems: list[str]
    train_index_range: tuple[int, int]
    val_index_range: tuple[int, int]
    test_index_range: tuple[int, int]
    guard_gap_frames: int


def get_matched_lusnar_stems(dataset_dir: Path = lf.DATASET_DIR) -> list[str]:
    """Return chronologically sorted matching timestamp stems for image0 RGB & PFM depth."""
    color_dir = Path(dataset_dir) / "image0" / "color"
    depth_dir = Path(dataset_dir) / "image0" / "depth"
    c_stems = {p.stem for p in color_dir.glob("*.png")}
    d_stems = {p.stem for p in depth_dir.glob("*.pfm")}
    matched = sorted(c_stems & d_stems, key=lambda s: int(s) if s.isdigit() else s)
    if not matched:
        raise FileNotFoundError(f"No matched RGB-PFM pairs found under {dataset_dir}/image0")
    return matched


def build_chronological_split(
    dataset_dir: Path = lf.DATASET_DIR,
    train_stride: int = 2,
    val_stride: int = 2,
    test_stride: int = 2,
    guard_gap_frames: int = 20,
) -> ChronologicalSplit:
    """Create strict chronological train / val / test partitions with temporal guard gaps.

    On LuSNAR Moon_1 (1,094 frames, 120.1 s):
      - Train pool: [0 .. 679]    (680 frames, 0.0 s - 75.0 s)
      - Guard gap1: [680 .. 699]  (20 frames ~2.2 s excluded)
      - Val pool  : [700 .. 819]  (120 frames, 77.2 s - 90.3 s; early stopping & LR only)
      - Guard gap2: [820 .. 839]  (20 frames ~2.2 s excluded)
      - Test pool : [840 .. 1093] (254 frames, 92.5 s - 120.1 s; strictly unseen by BOTH
                                   the existing Ridge model [0..819] and the new CNN!)
    """
    stems = get_matched_lusnar_stems(dataset_dir)
    n = len(stems)
    # Match existing Ridge cutoff (int(n * 0.75) = 820) so test set is strictly future & unseen by both
    ridge_cutoff = int(n * 0.75)
    val_end = ridge_cutoff
    val_start = max(int(n * 0.64), val_end - 120)
    train_end = max(1, val_start - guard_gap_frames)
    test_start = min(n - 1, ridge_cutoff + guard_gap_frames)

    train_pool = stems[:train_end]
    val_pool = stems[val_start:val_end]
    test_pool = stems[test_start:]

    train_stems = train_pool[:: max(1, int(train_stride))]
    val_stems = val_pool[:: max(1, int(val_stride))]
    test_stems = test_pool[:: max(1, int(test_stride))]

    # Guarantee zero overlap
    assert set(train_stems).isdisjoint(val_stems), "Temporal leakage detected between train and val!"
    assert set(train_stems).isdisjoint(test_stems), "Temporal leakage detected between train and test!"
    assert set(val_stems).isdisjoint(test_stems), "Temporal leakage detected between val and test!"

    return ChronologicalSplit(
        total_matched=n,
        train_stems=train_stems,
        val_stems=val_stems,
        test_stems=test_stems,
        train_index_range=(0, train_end - 1),
        val_index_range=(val_start, val_end - 1),
        test_index_range=(test_start, n - 1),
        guard_gap_frames=guard_gap_frames,
    )


def load_lusnar_rgb_depth_pair(
    stem: str,
    width: int = DEFAULT_PROC_W,
    height: int = DEFAULT_PROC_H,
    dataset_dir: Path = lf.DATASET_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and consistently resize a matched LuSNAR RGB-depth pair.

    Returns:
        rgb_s    : (H, W, 3) uint8 resized RGB
        depth_s  : (H, W) float32 metric depth in metres (invalid pixels set to 0.0)
        valid    : (H, W) bool True ONLY for finite, non-sky, non-65504 depth in [MIN_DEPTH_M, MAX_DEPTH_M)
        rock_s   : (H, W) bool semantic rock mask (False if label absent)
        sky_s    : (H, W) bool sky / invalid sentinel mask
    """
    ds = Path(dataset_dir) / "image0"
    rgb_full = np.asarray(Image.open(ds / "color" / f"{stem}.png").convert("RGB"))
    depth_full = lf.read_lusnar_depth(ds / "depth" / f"{stem}.pfm")

    lbl_path = ds / "label" / f"{stem}.png"
    if lbl_path.exists():
        lbl_full = np.asarray(Image.open(lbl_path).convert("RGB"))
        sky_full = np.all(lbl_full == SKY_RGB, axis=2)
        rock_full = np.all(lbl_full == ROCK_RGB, axis=2)
        sky_s = cv2.resize(sky_full.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        rock_s = cv2.resize(rock_full.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    else:
        sky_s = np.zeros((height, width), dtype=bool)
        rock_s = np.zeros((height, width), dtype=bool)

    rgb_s = cv2.resize(rgb_full, (width, height), interpolation=cv2.INTER_AREA)
    # Nearest-neighbor resize for depth strictly avoids smearing 65504 sky sentinels into foreground edges
    depth_raw = cv2.resize(depth_full.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)

    is_sentinel = (~np.isfinite(depth_raw)) | (depth_raw >= 65500.0) | (depth_raw == INVALID_SENTINEL)
    sky_mask = sky_s | is_sentinel
    valid = (
        np.isfinite(depth_raw)
        & (~sky_mask)
        & (depth_raw >= MIN_DEPTH_M)
        & (depth_raw < MAX_DEPTH_M)
    )
    depth_clean = np.where(valid, depth_raw, 0.0).astype(np.float32)
    return rgb_s, depth_clean, valid, rock_s, sky_mask


class LuSNARDepthDataset(Dataset):
    """In-memory cached LuSNAR RGB-Depth dataset for fast, deterministic CPU training.
    Supports optional disk caching of resized tensors under C:\\LunarData\\Processing\\
    (never mutates the original LuSNAR dataset)."""

    def __init__(
        self,
        stems: list[str],
        width: int = DEFAULT_PROC_W,
        height: int = DEFAULT_PROC_H,
        dataset_dir: Path = lf.DATASET_DIR,
        rgb_mean: tuple[float, float, float] | None = None,
        rgb_std: tuple[float, float, float] | None = None,
        augment: bool = False,
        seed: int = 42,
        cache_path: Path | None = None,
    ) -> None:
        self.stems = list(stems)
        self.width = int(width)
        self.height = int(height)
        self.dataset_dir = Path(dataset_dir)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(seed)

        loaded_cache = False
        if cache_path is not None and Path(cache_path).exists():
            try:
                c = np.load(cache_path, allow_pickle=False)
                if list(c["stems"].tolist()) == self.stems and int(c["width"]) == self.width and int(c["height"]) == self.height:
                    self.rgbs = c["rgbs"]
                    self.depths = c["depths"]
                    self.valids = c["valids"]
                    self.rocks = c["rocks"]
                    loaded_cache = True
            except Exception:
                loaded_cache = False

        if not loaded_cache:
            n = len(self.stems)
            self.rgbs = np.empty((n, self.height, self.width, 3), dtype=np.uint8)
            self.depths = np.empty((n, self.height, self.width), dtype=np.float32)
            self.valids = np.empty((n, self.height, self.width), dtype=bool)
            self.rocks = np.empty((n, self.height, self.width), dtype=bool)

            for i, stem in enumerate(self.stems):
                rgb_s, d_s, v_s, r_s, _ = load_lusnar_rgb_depth_pair(stem, self.width, self.height, self.dataset_dir)
                self.rgbs[i] = rgb_s
                self.depths[i] = d_s
                self.valids[i] = v_s
                self.rocks[i] = r_s
            if cache_path is not None:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    cache_path,
                    stems=np.array(self.stems),
                    width=np.int32(self.width),
                    height=np.int32(self.height),
                    rgbs=self.rgbs,
                    depths=self.depths,
                    valids=self.valids,
                    rocks=self.rocks,
                )

        if rgb_mean is None or rgb_std is None:
            # Compute exact training-split channel normalization stats in [0, 1]
            f = self.rgbs.astype(np.float32) * (1.0 / 255.0)
            mean = f.mean(axis=(0, 1, 2))
            std = np.maximum(f.std(axis=(0, 1, 2)), 1e-3)
            self.rgb_mean = tuple(float(v) for v in mean)
            self.rgb_std = tuple(float(v) for v in std)
        else:
            self.rgb_mean = tuple(float(v) for v in rgb_mean)
            self.rgb_std = tuple(float(v) for v in rgb_std)

        self._mean_arr = np.array(self.rgb_mean, dtype=np.float32).reshape(3, 1, 1)
        self._std_arr = np.array(self.rgb_std, dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rgb = self.rgbs[idx].astype(np.float32) * (1.0 / 255.0)
        depth = self.depths[idx].copy()
        valid = self.valids[idx].copy()
        rock = self.rocks[idx].copy()

        if self.augment:
            # Horizontal flip preserves camera pitch & vertical ray geometry identically
            if self.rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                depth = np.ascontiguousarray(depth[:, ::-1])
                valid = np.ascontiguousarray(valid[:, ::-1])
                rock = np.ascontiguousarray(rock[:, ::-1])

            # Photometric brightness/contrast/gamma jitter improves LuSNAR -> Unity generalization
            if self.rng.random() < 0.8:
                alpha = float(self.rng.uniform(0.80, 1.25))  # contrast
                beta = float(self.rng.uniform(-0.08, 0.08))  # brightness offset
                gamma = float(self.rng.uniform(0.82, 1.22))
                rgb = np.clip(rgb, 0.0, 1.0)
                rgb = np.power(rgb, gamma)
                rgb = np.clip((rgb - 0.5) * alpha + 0.5 + beta, 0.0, 1.0)

            if self.rng.random() < 0.35:
                noise = self.rng.normal(0.0, 0.015, size=rgb.shape).astype(np.float32)
                rgb = np.clip(rgb + noise, 0.0, 1.0)

        x = np.transpose(rgb, (2, 0, 1))
        x = (x - self._mean_arr) / self._std_arr

        return {
            "rgb": torch.from_numpy(x.astype(np.float32)),
            "depth": torch.from_numpy(depth[None, ...]),
            "valid": torch.from_numpy(valid[None, ...]),
            "rock": torch.from_numpy(rock[None, ...]),
        }

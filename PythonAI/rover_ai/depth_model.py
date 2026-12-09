"""
rover_ai/depth_model.py
=======================
Monocular lunar depth estimation engine with selectable multi-backend support:
  1. Lightweight CNN Encoder-Decoder (`lusnar_depth_cnn_v1`, default when checkpoint
     C:\\LunarData\\models\\lunar_depth_cnn_v1.pt is present):
     Genuine PyTorch U-Net (`LunarDepthUNet`) trained chronologically on LuSNAR Moon_1
     RGB+PFM metric depth. Loaded once at startup, runs strictly in eval/inference mode
     on CPU (~25 ms/frame), outputs strictly non-negative metric depth in metres matching
     obstacle_detector.py's (160x160) resolution.
  2. Calibrated LuSNAR Ridge Regression (`lusnar_calibrated_ridge_v1`, always preserved
     as selectable backend and automatic runtime fallback):
     Fast (~11 ms/frame) supervised depth residual + obstacle-protrusion model trained on
     LuSNAR Moon_1 frames. Never removed or overwritten; automatically takes over if the
     CNN checkpoint is unavailable or produces any invalid/non-finite depth output.
  3. Optional Pretrained ONNX Backend (`onnx_pretrained_geometry_aligned`):
     Available if explicitly requested and C:\\LunarData\\models\\depth_model.onnx exists.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lusnar_frames as lf
from rover_ai.features import (
    DEFAULT_PROC_H,
    DEFAULT_PROC_W,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    compute_flat_ground_prior,
    detect_lunar_sky_mask,
    extract_pixel_features,
)

MODELS_DIR = lf.PROJECT_DIR / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "lusnar_monocular_depth_v1.npz"
DEFAULT_CNN_CKPT = MODELS_DIR / "lunar_depth_cnn_v1.pt"
DEFAULT_ONNX = MODELS_DIR / "depth_model.onnx"
DEFAULT_CONFIG = MODELS_DIR / "model_config.json"

RIDGE_BACKEND_NAME = "lusnar_calibrated_ridge_v1"
CNN_BACKEND_NAME = "lusnar_depth_cnn_v1"


@dataclass
class DepthEstimate:
    depth_m: np.ndarray            # (H, W) float32 estimated optical-axis depth in meters
    obstacle_prob: np.ndarray      # (H, W) float32 rock/obstacle protrusion probability [0, 1]
    sky_mask: np.ndarray           # (H, W) bool True for sky/above-horizon dark pixels
    rgb_resized: np.ndarray        # (H, W, 3) uint8 resized input RGB
    d_rov: np.ndarray              # (H, W, 3) float32 rover-frame ray direction per unit Z
    cam_pos_rover: np.ndarray      # (3,) float64 camera origin in rover frame
    backend: str
    is_relative_only: bool
    calibration_status: str
    units: str
    inference_ms: float


class MonocularDepthEstimator:
    """CPU-practical monocular depth estimator with selectable CNN & Ridge fallback."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        onnx_path: Path = DEFAULT_ONNX,
        prefer_onnx: bool = False,
        backend: str = "auto",
        cnn_checkpoint_path: Path = DEFAULT_CNN_CKPT,
        cnn_threads: int = 2,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.onnx_path = Path(onnx_path)
        self.cnn_checkpoint_path = Path(cnn_checkpoint_path)

        env_backend = os.environ.get("ROVER_DEPTH_BACKEND", "").strip().lower()
        req_backend = (backend or "auto").strip().lower()
        if req_backend == "auto" and env_backend in ("cnn", "ridge", "onnx", "auto"):
            req_backend = env_backend
        self.requested_backend = req_backend

        T = np.load(lf.TRANSFORM_NPY)
        self.cam_pos_rover = T[:3, 3].copy()

        self.proc_w = DEFAULT_PROC_W
        self.proc_h = DEFAULT_PROC_H
        self.w_depth: np.ndarray | None = None
        self.w_obs: np.ndarray | None = None
        self.onnx_net = None
        self.cnn_engine = None
        self.backend = "uninitialized"
        self.fallback_backend = RIDGE_BACKEND_NAME
        self.model_status = "uninitialized"
        self.fallback_count = 0
        self.last_fallback_reason = ""

        # 1. Always load preserved LuSNAR Ridge weights as fallback & obstacle-protrusion cue
        if self.weights_path.exists():
            ckpt = np.load(self.weights_path)
            self.w_depth = ckpt["w_depth"].astype(np.float32)
            self.w_obs = ckpt["w_obs"].astype(np.float32)
            self.proc_w = int(ckpt["proc_width"])
            self.proc_h = int(ckpt["proc_height"])
            self.backend = RIDGE_BACKEND_NAME
            self.model_status = "ready"

        # 2. Load validated CNN depth model once at startup when requested or in auto mode
        want_cnn = req_backend in ("cnn", "auto")
        if want_cnn and self.cnn_checkpoint_path.exists():
            try:
                from rover_ai.cnn_depth_model import CNNDepthInferenceEngine

                self.cnn_engine = CNNDepthInferenceEngine(
                    checkpoint_path=self.cnn_checkpoint_path,
                    num_threads=cnn_threads,
                )
                self.backend = self.cnn_engine.metadata.model_name
                self.model_status = "ready"
            except Exception as exc:
                self.cnn_engine = None
                self.last_fallback_reason = f"CNN load failed: {exc}"
                print(
                    f"[MonocularDepthEstimator] Warning: Failed to load CNN checkpoint "
                    f"{self.cnn_checkpoint_path}: {exc}. Falling back to {RIDGE_BACKEND_NAME}."
                )
                if self.w_depth is not None:
                    self.backend = RIDGE_BACKEND_NAME
                    self.model_status = "fallback_to_ridge"
        elif req_backend == "cnn" and not self.cnn_checkpoint_path.exists():
            self.last_fallback_reason = f"CNN checkpoint missing: {self.cnn_checkpoint_path}"
            print(
                f"[MonocularDepthEstimator] Warning: {self.last_fallback_reason}. "
                f"Falling back to {RIDGE_BACKEND_NAME}."
            )
            if self.w_depth is not None:
                self.backend = RIDGE_BACKEND_NAME
                self.model_status = "fallback_to_ridge"

        # 3. Optional ONNX backend if explicitly requested and no CNN active
        if self.cnn_engine is None and (req_backend == "onnx" or (prefer_onnx and req_backend == "auto")) and self.onnx_path.exists():
            try:
                self.onnx_net = cv2.dnn.readNetFromONNX(str(self.onnx_path))
                self.backend = "onnx_pretrained_geometry_aligned"
                self.model_status = "ready"
            except Exception as exc:
                print(f"[MonocularDepthEstimator] Warning: Failed to load ONNX {self.onnx_path}: {exc}. Using Ridge.")
                self.onnx_net = None

        if self.w_depth is None and self.cnn_engine is None and self.onnx_net is None:
            raise FileNotFoundError(
                f"No depth model weights found at {self.cnn_checkpoint_path}, {self.weights_path}, or {self.onnx_path}. "
                "Run `python rover_ai/train_depth_model.py` or `python rover_ai/train_cnn_depth_model.py` first."
            )

        self.z_flat, self.d_rov, self.horizon_mask = compute_flat_ground_prior(self.proc_w, self.proc_h)
        self.log_z_flat = np.log(self.z_flat)
        self.config_meta = {}
        if DEFAULT_CONFIG.exists():
            try:
                self.config_meta = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            except Exception:
                self.config_meta = {}

    def get_model_status(self) -> dict[str, Any]:
        """Return health metadata describing active depth model, status, and fallback state."""
        info: dict[str, Any] = {
            "active_depth_model": self.backend,
            "requested_backend": self.requested_backend,
            "model_status": self.model_status,
            "fallback_backend": self.fallback_backend if self.w_depth is not None else None,
            "fallback_available": self.w_depth is not None,
            "fallback_count": self.fallback_count,
            "last_fallback_reason": self.last_fallback_reason,
            "cnn_loaded": self.cnn_engine is not None,
        }
        if self.cnn_engine is not None:
            meta = self.cnn_engine.metadata
            info["cnn_param_count"] = meta.param_count
            info["cnn_input_resolution"] = [meta.input_width, meta.input_height]
            info["cnn_checkpoint"] = meta.checkpoint_path
            info["cnn_trained_epochs"] = meta.trained_epochs
        return info

    def _run_ridge_depth(self, feats: np.ndarray) -> np.ndarray:
        if self.w_depth is None:
            raise RuntimeError("Ridge fallback weights are not loaded.")
        pred_res = np.tensordot(feats, self.w_depth, axes=([-1], [0]))
        pred_res = np.clip(pred_res, -1.8, 0.8)
        depth_m = np.clip(np.exp(self.log_z_flat + pred_res), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
        depth_m = cv2.bilateralFilter(depth_m, d=5, sigmaColor=0.6, sigmaSpace=3.0)
        return depth_m

    def _run_onnx_relative(self, rgb: np.ndarray) -> np.ndarray:
        """Run optional MiDaS/DepthAnything ONNX model via OpenCV DNN and return relative inverse-depth."""
        blob = cv2.dnn.blobFromImage(
            rgb,
            scalefactor=1.0 / 255.0,
            size=(256, 256),
            mean=(123.675, 116.28, 103.53),
            swapRB=False,
            crop=False,
        )
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        blob = blob / std
        self.onnx_net.setInput(blob)
        out = self.onnx_net.forward()
        inv_depth = np.squeeze(out).astype(np.float32)
        inv_depth = cv2.resize(inv_depth, (self.proc_w, self.proc_h), interpolation=cv2.INTER_LINEAR)
        return inv_depth

    def _align_relative_to_ground_geometry(self, inv_depth: np.ndarray, sky_mask: np.ndarray) -> np.ndarray:
        H = self.proc_h
        ground_band = np.zeros_like(sky_mask, dtype=bool)
        ground_band[int(H * 0.55):int(H * 0.95), :] = True
        ground_band &= ~sky_mask
        gt_inv = 1.0 / self.z_flat[ground_band]
        pred_inv = inv_depth[ground_band]
        A = np.column_stack([pred_inv, np.ones_like(pred_inv)])
        sol, _, _, _ = np.linalg.lstsq(A, gt_inv, rcond=None)
        a = max(float(sol[0]), 1e-4)
        b = float(sol[1])
        aligned_inv = np.maximum(a * inv_depth + b, 1.0 / MAX_DEPTH_M)
        depth_m = np.clip(1.0 / aligned_inv, MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
        return depth_m

    def _validate_cnn_output(self, depth_m: np.ndarray, sky_mask: np.ndarray) -> None:
        if depth_m is None or depth_m.shape != (self.proc_h, self.proc_w):
            raise RuntimeError(f"Invalid CNN depth shape: {None if depth_m is None else depth_m.shape}")
        if not np.all(np.isfinite(depth_m)):
            raise RuntimeError("CNN depth map contains NaN or Inf values.")
        if float(depth_m.min()) < 0.0 or float(depth_m.max()) > MAX_DEPTH_M + 1e-2:
            raise RuntimeError(f"CNN depth out of valid metric range: [{float(depth_m.min()):.3f}, {float(depth_m.max()):.3f}]")
        ground = ~sky_mask
        if int(np.count_nonzero(ground)) >= 64 and float(depth_m[ground].std()) < 1e-5:
            raise RuntimeError("CNN depth output collapsed to a constant map.")

    def estimate(self, rgb: np.ndarray, source_domain: str = "unity") -> DepthEstimate:
        """Estimate metric depth map and obstacle protrusion probability from an RGB image."""
        t0 = time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB uint8 image, got shape {rgb.shape}")

        feats, rgb_s, _ = extract_pixel_features(rgb, self.z_flat, self.d_rov, self.proc_w, self.proc_h)
        sky_mask = detect_lunar_sky_mask(rgb_s, self.horizon_mask)

        if self.w_obs is not None:
            obs_prob = np.clip(np.tensordot(feats, self.w_obs, axes=([-1], [0])), 0.0, 1.0).astype(np.float32)
        else:
            obs_prob = np.zeros((self.proc_h, self.proc_w), dtype=np.float32)

        used_backend = self.backend
        is_rel = False

        if self.cnn_engine is not None:
            try:
                depth_m, _, _ = self.cnn_engine.predict(rgb_s, output_size=(self.proc_w, self.proc_h))
                self._validate_cnn_output(depth_m, sky_mask)
                used_backend = self.cnn_engine.metadata.model_name
                cal_status = (
                    "lusnar_cnn_validated_m"
                    if source_domain == "lusnar"
                    else "lusnar_cnn_metric_m_unity_domain"
                )
            except Exception as exc:
                # Safe automatic fallback to preserved calibrated Ridge Regression model
                self.fallback_count += 1
                self.last_fallback_reason = str(exc)
                self.model_status = "fallback_active"
                if self.w_depth is None:
                    raise
                depth_m = self._run_ridge_depth(feats)
                used_backend = RIDGE_BACKEND_NAME
                cal_status = "fallback_ridge_after_cnn_invalid_output"
        elif self.onnx_net is not None:
            rel_inv = self._run_onnx_relative(rgb)
            depth_m = self._align_relative_to_ground_geometry(rel_inv, sky_mask)
            used_backend = "onnx_pretrained_geometry_aligned"
            is_rel = True
            cal_status = "relative_depth_geometry_aligned_approx_m"
        else:
            depth_m = self._run_ridge_depth(feats)
            used_backend = RIDGE_BACKEND_NAME
            cal_status = (
                "lusnar_calibrated_validated_m"
                if source_domain == "lusnar"
                else "geometry_calibrated_approx_m_unity_domain"
            )

        # Mask sky pixels to MAX_DEPTH_M and zero obstacle prob
        depth_m = np.where(sky_mask, MAX_DEPTH_M, depth_m).astype(np.float32)
        obs_prob = np.where(sky_mask, 0.0, obs_prob).astype(np.float32)
        inf_ms = (time.perf_counter() - t0) * 1000.0

        return DepthEstimate(
            depth_m=depth_m,
            obstacle_prob=obs_prob,
            sky_mask=sky_mask,
            rgb_resized=rgb_s,
            d_rov=self.d_rov,
            cam_pos_rover=self.cam_pos_rover,
            backend=used_backend,
            is_relative_only=is_rel,
            calibration_status=cal_status,
            units="meters (CNN metric)" if used_backend == CNN_BACKEND_NAME else (
                "meters (approx)" if source_domain != "lusnar" else "meters (LuSNAR calibrated)"
            ),
            inference_ms=inf_ms,
        )


def colorize_depth_map(depth_m: np.ndarray, sky_mask: np.ndarray, max_vis_m: float = 30.0) -> np.ndarray:
    """Render an RGB visualization of the depth map (near=bright yellow/red, far=deep purple, sky=black)."""
    d_clip = np.clip(depth_m, MIN_DEPTH_M, max_vis_m)
    norm = 1.0 - (np.log(d_clip) - np.log(MIN_DEPTH_M)) / (np.log(max_vis_m) - np.log(MIN_DEPTH_M))
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[sky_mask] = [8, 10, 16]
    return rgb

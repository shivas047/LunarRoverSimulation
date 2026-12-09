"""
rover_ai/cnn_depth_model.py
===========================
Lightweight CPU-practical CNN Encoder-Decoder (`LunarDepthUNet`) and dedicated
inference engine (`CNNDepthInferenceEngine`) for supervised monocular metric
depth estimation on the LuSNAR lunar terrain dataset and Unity Lunar Rover Sim.

Architecture Highlights:
  - External input: normalized RGB tensor (B, 3, H, W) at configurable resolution
    (default 160x160 matching obstacle_detector.py).
  - Internal CoordConv geometric positional encoding: appends deterministic
    normalized pixel coordinates (u, v in [-1, 1]) inside forward() so the CNN
    knows exact vertical elevation ray geometry without breaking the RGB API.
  - 4-stage downsampling encoder (H -> H/2 -> H/4 -> H/8 -> H/16) using standard
    oneDNN/AVX2-vectorized Conv2d-BatchNorm-ReLU residual blocks (fast ~25-30 ms
    CPU inference without grouped-conv slowdowns) with configurable model width
    (`base_channels`, default 16).
  - Global scene context pooling + squeeze-excitation bottleneck capturing
    rover pitch, horizon line shift, terrain slope, and large boulder profiles.
  - 4-stage bilinear-upsampling decoder with U-Net skip connections.
  - Strictly positive, bounded metric depth output (B, 1, H, W) in metres via a
    log-sigmoid head mapping smoothly into [min_depth_m, max_depth_m].
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rover_ai.features import DEFAULT_PROC_H, DEFAULT_PROC_W, MAX_DEPTH_M, MIN_DEPTH_M

CNN_BACKEND_NAME = "lusnar_depth_cnn_v1"
_PYTHON_AI_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CNN_CHECKPOINT = _PYTHON_AI_ROOT / "models" / "lunar_depth_cnn_v1.pt"


class ConvBNReLU(nn.Module):
    """Standard oneDNN-accelerated 2D convolution + BatchNorm + ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    """Two-layer dense 3x3 residual block with optional downsampling & channel attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        dilation: int = 1,
        dropout: float = 0.0,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, kernel_size=3, stride=stride, dilation=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        if use_se:
            mid = max(out_ch // 4, 8)
            self.se: nn.Module = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_ch, mid, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, out_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            self.se = nn.Identity()

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.drop(self.conv2(h))
        if not isinstance(self.se, nn.Identity):
            h = h * self.se(h)
        return self.act(h + self.shortcut(x))


class UpSkipBlock(nn.Module):
    """Bilinear upsampling + skip concatenation + fast 1x1 projection & 3x3 refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fuse = ConvBNReLU(in_ch + skip_ch, out_ch, kernel_size=1, stride=1, padding=0)
        self.refine = ConvBNReLU(out_ch, out_ch, kernel_size=3, stride=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.drop(self.refine(self.fuse(x)))


class LunarDepthUNet(nn.Module):
    """Lightweight CNN Encoder-Decoder for supervised monocular metric depth regression.

    Input:  x (B, 3, H, W) normalized RGB tensor
    Output: depth_m (B, 1, H, W) strictly positive metric depth in [min_depth_m, max_depth_m]
    """

    def __init__(
        self,
        base_channels: int = 16,
        min_depth_m: float = MIN_DEPTH_M,
        max_depth_m: float = MAX_DEPTH_M,
        dropout: float = 0.06,
        use_coord_conv: bool = True,
    ) -> None:
        super().__init__()
        if base_channels < 8:
            raise ValueError("base_channels must be >= 8")
        if min_depth_m <= 0.0 or max_depth_m <= min_depth_m:
            raise ValueError("Require 0 < min_depth_m < max_depth_m")

        self.base_channels = int(base_channels)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.log_min = float(math.log(self.min_depth_m))
        self.log_max = float(math.log(self.max_depth_m))
        self.dropout = float(dropout)
        self.use_coord_conv = bool(use_coord_conv)

        c0 = self.base_channels         # 16  (H x W)
        c1 = self.base_channels * 2     # 32  (H/2 x W/2)
        c2 = self.base_channels * 4     # 64  (H/4 x W/4)
        c3 = self.base_channels * 6     # 96  (H/8 x W/8)
        c4 = self.base_channels * 8     # 128 (H/16 x W/16)

        in_ch = 5 if self.use_coord_conv else 3

        # Encoder: 4 progressive 2x downsampling stages
        self.stem = ConvBNReLU(in_ch, c0, kernel_size=3, stride=1)
        self.enc1 = ResConvBlock(c0, c1, stride=2)
        self.enc2 = ResConvBlock(c1, c2, stride=2, dropout=self.dropout * 0.5)
        self.enc3 = ResConvBlock(c2, c3, stride=2, dropout=self.dropout)
        self.enc4 = ResConvBlock(c3, c4, stride=2, dilation=2, dropout=self.dropout, use_se=True)

        # Global scene context branch at bottleneck (captures horizon line & rover pitch)
        self.global_ctx = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c4, c4, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # Decoder: 4 progressive 2x bilinear-upsample + skip-connection stages
        self.dec3 = UpSkipBlock(c4, c3, c2, dropout=self.dropout * 0.5)  # 64
        self.dec2 = UpSkipBlock(c2, c2, c1, dropout=self.dropout * 0.25) # 32
        self.dec1 = UpSkipBlock(c1, c1, c0, dropout=0.0)                 # 16
        self.dec0 = ConvBNReLU(c0 + c0, c0, kernel_size=3, stride=1)

        # Dense single-channel metric depth head
        self.head = nn.Conv2d(c0, 1, kernel_size=1, stride=1)
        # Initialize bias cleanly around ~3.5 m (median lunar terrain depth)
        init_frac = (math.log(3.5) - self.log_min) / max(self.log_max - self.log_min, 1e-6)
        init_frac = min(max(init_frac, 0.05), 0.95)
        init_logit = math.log(init_frac / (1.0 - init_frac))
        nn.init.constant_(self.head.bias, init_logit)

    @staticmethod
    def _build_coord_grid(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([xs, ys], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) RGB tensor, got shape {tuple(x.shape)}")
        if self.use_coord_conv:
            coords = self._build_coord_grid(x.shape[0], x.shape[2], x.shape[3], x.device, x.dtype)
            x_in = torch.cat([x, coords], dim=1)
        else:
            x_in = x

        s0 = self.stem(x_in)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)
        b = b + self.global_ctx(b)

        u3 = self.dec3(b, s3)
        u2 = self.dec2(u3, s2)
        u1 = self.dec1(u2, s1)
        u1_up = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = self.dec0(torch.cat([u1_up, s0], dim=1))

        logits = self.head(u0)
        log_depth = self.log_min + (self.log_max - self.log_min) * torch.sigmoid(logits)
        depth_m = torch.exp(log_depth)
        return depth_m


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


@dataclass
class CNNDepthMetadata:
    model_name: str
    checkpoint_path: str
    input_width: int
    input_height: int
    base_channels: int
    min_depth_m: float
    max_depth_m: float
    param_count: int
    rgb_mean: tuple[float, float, float]
    rgb_std: tuple[float, float, float]
    best_val_mae_m: float | None = None
    best_val_abs_rel: float | None = None
    trained_epochs: int = 0


class CNNDepthInferenceEngine:
    """Dedicated CPU inference wrapper for LunarDepthUNet.

    Loads checkpoint weights once at initialization, runs strictly in eval() +
    torch.inference_mode() (never retrains), normalizes RGB identically to
    training, and validates metric output before returning.
    """

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CNN_CHECKPOINT,
        num_threads: int = 2,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"CNN depth checkpoint not found: {self.checkpoint_path}")

        if num_threads is not None and num_threads > 0:
            torch.set_num_threads(int(num_threads))

        ckpt: dict[str, Any] = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", {})
        norm = ckpt.get("normalization", {})

        self.input_width = int(arch.get("input_width", DEFAULT_PROC_W))
        self.input_height = int(arch.get("input_height", DEFAULT_PROC_H))
        self.base_channels = int(arch.get("base_channels", 16))
        self.min_depth_m = float(arch.get("min_depth_m", MIN_DEPTH_M))
        self.max_depth_m = float(arch.get("max_depth_m", MAX_DEPTH_M))
        self.use_coord_conv = bool(arch.get("use_coord_conv", True))
        self.dropout = float(arch.get("dropout", 0.06))

        mean_list = norm.get("rgb_mean", [0.45, 0.45, 0.45])
        std_list = norm.get("rgb_std", [0.28, 0.28, 0.28])
        self.rgb_mean = np.array(mean_list, dtype=np.float32).reshape(3, 1, 1)
        self.rgb_std = np.maximum(np.array(std_list, dtype=np.float32).reshape(3, 1, 1), 1e-4)

        self.model = LunarDepthUNet(
            base_channels=self.base_channels,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            dropout=self.dropout,
            use_coord_conv=self.use_coord_conv,
        )
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        p_counts = count_parameters(self.model)
        metrics = ckpt.get("val_metrics", {})
        self.metadata = CNNDepthMetadata(
            model_name=str(ckpt.get("model_name", CNN_BACKEND_NAME)),
            checkpoint_path=str(self.checkpoint_path),
            input_width=self.input_width,
            input_height=self.input_height,
            base_channels=self.base_channels,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            param_count=p_counts["total"],
            rgb_mean=tuple(float(v) for v in mean_list),
            rgb_std=tuple(float(v) for v in std_list),
            best_val_mae_m=metrics.get("mae_m"),
            best_val_abs_rel=metrics.get("abs_rel"),
            trained_epochs=int(ckpt.get("epoch", 0)),
        )

    def preprocess(self, rgb: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        """Resize (if needed) and normalize an HxWx3 uint8 RGB image consistently."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got shape {rgb.shape}")
        if rgb.shape[0] != self.input_height or rgb.shape[1] != self.input_width:
            rgb_s = cv2.resize(rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb
        x = rgb_s.astype(np.float32) * (1.0 / 255.0)
        x = np.transpose(x, (2, 0, 1))
        x = (x - self.rgb_mean) / self.rgb_std
        tensor = torch.from_numpy(x[None, ...])
        return tensor, rgb_s

    @torch.inference_mode()
    def predict(
        self,
        rgb: np.ndarray,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run CPU forward pass and return validated (depth_m, rgb_resized, inference_ms)."""
        t0 = time.perf_counter()
        inp, rgb_s = self.preprocess(rgb)
        out = self.model(inp)
        depth_m = out.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

        if depth_m.ndim != 2 or not np.all(np.isfinite(depth_m)):
            raise RuntimeError("CNN produced non-finite or malformed depth output.")
        if float(depth_m.min()) < 0.0:
            raise RuntimeError(f"CNN produced negative depth value: {float(depth_m.min())}")

        depth_m = np.clip(depth_m, self.min_depth_m, self.max_depth_m).astype(np.float32)

        if output_size is not None:
            out_w, out_h = int(output_size[0]), int(output_size[1])
            if depth_m.shape[1] != out_w or depth_m.shape[0] != out_h:
                depth_m = cv2.resize(depth_m, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                rgb_s = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

        inf_ms = (time.perf_counter() - t0) * 1000.0
        return depth_m, rgb_s, inf_ms

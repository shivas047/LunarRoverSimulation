"""
rover_ai/download_onnx_depth_model.py
=====================================
Optional helper to download a pretrained MiDaS v2.1 Small ONNX monocular depth
model into C:\\LunarData\\models\\depth_model.onnx (for OpenCV DNN inference).
Not required for baseline operation — the calibrated LuSNAR Ridge model
(lusnar_monocular_depth_v1.npz) runs offline on CPU with zero external downloads.
"""

from __future__ import annotations

from pathlib import Path
import requests

TARGET = Path(__file__).resolve().parent.parent / "models" / "depth_model.onnx"
MIDAS_SMALL_ONNX_URL = (
    "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"
)


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MiDaS v2.1 Small ONNX to {TARGET} ...")
    with requests.get(MIDAS_SMALL_ONNX_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(TARGET, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    print(f"Saved {TARGET} ({TARGET.stat().st_size / (1024*1024):.1f} MB).")
    print("MonocularDepthEstimator will automatically use this ONNX backend on next launch.")


if __name__ == "__main__":
    main()

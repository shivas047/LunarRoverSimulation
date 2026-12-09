# Software-Based Monocular Depth Estimation and Obstacle Awareness for a Simulated Lunar Rover

An autonomous lunar rover simulation combining a **Unity 6 (`6000.3.28f1`, URP `17.3.0`)** 3D lunar terrain environment (reconstructed from the **LuSNAR** dataset) with a **Python/PyTorch** monocular depth estimation, hazard detection, A* coverage planning, and 14-state navigation server (`http://127.0.0.1:5055`).

---

## System Architecture

```text
+-------------------------------------------------------------------+
| Unity 6 Simulation (Assets/Scenes/LunarEnvironment.unity)         |
|  - Reconstructed 16-chunk LuSNAR Terrain (non-convex MeshCollider)|
|  - 6-Wheel Rover Physics & Suspension (LunarRoverController.cs)   |
|  - Forward 80 deg FOV Camera (320x320 RGB -> PNG, RoverCameraCapture) |
|  - Telemetry & Command Bridge (RoverAIClient.cs -> 127.0.0.1:5055)|
|  - Real-time Exploration HUD & Maps (LunarDashboardUI.cs)         |
+---------------------------------+---------------------------------+
                                  | HTTP REST (/health, /analyze, /reset, /export)
                                  v
+-------------------------------------------------------------------+
| Python AI Bridge (PythonAI/rover_ai/server.py)                    |
|  1. Monocular Depth (depth_model.py + cnn_depth_model.py)         |
|     - Primary: LunarDepthUNet CNN (`lusnar_depth_cnn_v1`, PyTorch)|
|     - Fallback: Calibrated Ridge (`lusnar_calibrated_ridge_v1`)   |
|  2. 3D Backprojection & Hazard Segmentation (obstacle_detector.py)|
|     - Rocks/boulders, potholes/craters, steep slopes, uneven areas|
|  3. Terrain-Aware A* & Serpentine Planner (coverage_planner.py)   |
|  4. 14-State Recovery & Avoidance Controller (navigator.py)       |
+-------------------------------------------------------------------+
```

---

## Key Features & Technologies

- **Unity Simulation (`Unity 6.3 LTS / 6000.3.28f1`, `URP 17.3.0`, Input System `1.20.1`):**
  - Preserves vertex-colored 16-chunk LuSNAR terrain geometry (`Assets/Shaders/LunarVertexColorURP.shader`, `Assets/Models/LunarTerrain/*.asset`) with non-convex `MeshCollider` components and primitive `SphereCollider` rock obstacles.
  - Physical 6-wheel rover (`WheelCollider` drive, Ackerman-like steering pivots, anti-tunneling collision detection, WASD/Space manual control + `AUTO`/`MANUAL` toggle).
  - Calibrated navigation camera (`CoordinateUtils.cs`: local position `[-0.155, 1.5, 1.0]` m, `+20 deg` downward pitch, `80 deg` vertical/horizontal FOV matching LuSNAR intrinsics).

- **Monocular Depth Estimation (`PythonAI/rover_ai/`):**
  - **Primary CNN (`lusnar_depth_cnn_v1`, [models/lunar_depth_cnn_v1.pt](PythonAI/models/lunar_depth_cnn_v1.pt)):** Lightweight 4-stage `LunarDepthUNet` (`330,769` parameters, `base_channels=12`, `160x160` RGB + deterministic CoordConv channels, bounded log-sigmoid metric head predicting depth in `[1.0, 60.0]` m).
  - **Calibrated Ridge Fallback (`lusnar_calibrated_ridge_v1`, [models/lusnar_monocular_depth_v1.npz](PythonAI/models/lusnar_monocular_depth_v1.npz)):** Automatically retained as a selectable backend and fail-safe fallback if the CNN checkpoint is missing or produces non-finite/collapsed predictions.
  - **Sky & Sentinel Handling:** Training excludes `65504` sky/far sentinels and invalid depths; live inference masks airless black sky and off-terrain boundaries to `60.0 m` (`detect_lunar_sky_mask`).

- **Obstacle Awareness & Autonomous Exploration:**
  - Projects depth pixels into Rover Native Frame (`+X` forward, `+Y` right, `+Z` down) via `camera_to_rover_transform.npy`.
  - Evaluates **LEFT / CENTER / RIGHT** corridors for rocks, boulders, depressions/potholes, and terrain slopes, tracks hazard lifecycles (`DETECTED`, `AVOIDING`, `AVOIDED`), plans A* paths across 4 m exploration cells, and prevents infinite spin/stop loops with bounded `REVERSE` and `RECOVER` maneuvers.

---

## Monocular Depth Benchmark (Held-Out LuSNAR Frames)

Evaluated chronologically on **254 strictly held-out future LuSNAR `Moon_1` frames (`indices 840..1093`, `4,945,791` valid pixels)** unseen by both models (`evaluate_depth_models.py --test-stride 1 --threads 2`):

| Model | MAE (m) | RMSE (m) | AbsRel | $\delta < 1.25$ | $\delta < 1.25^2$ | $\delta < 1.25^3$ | Rock MAE (m) | CPU Latency / Frame |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated Ridge** (`lusnar_calibrated_ridge_v1`) | 2.2692 | 6.7106 | 0.1824 | 87.00% | 92.14% | 94.48% | 12.5435 | 13.31 ms |
| **CNN** (`LunarDepthUNet` / `lusnar_depth_cnn_v1`) | **0.9484** | **3.6835** | **0.0547** | **93.13%** | **97.44%** | **99.04%** | **4.5360** | 30.62 ms *(model)* |

---

## Repository Structure

```text
LunarRoverSimulation/
├── Assets/                     # Unity scenes, URP settings, shaders, rover prefab, terrain meshes & C# scripts
│   ├── Scenes/LunarEnvironment.unity
│   └── Scripts/                # LunarRoverController.cs, RoverAIClient.cs, RoverCameraCapture.cs,
│                               # LunarDashboardUI.cs, LunarTerrainLoader.cs, CoordinateUtils.cs, Editor/
├── Packages/                   # Unity package manifest & lockfile
├── ProjectSettings/            # Unity project & input system configuration
├── PythonAI/
│   ├── rover_ai/               # Server, CNN & Ridge models, feature extractor, detector, planner, navigator
│   ├── models/                 # Trained checkpoints (lunar_depth_cnn_v1.pt, lusnar_monocular_depth_v1.npz, model_config.json)
│   ├── data/LunarTerrain/      # Compact terrain manifest & pre-rasterized 50 cm surface cache for planner
│   ├── tests/                  # Smoke & subsystem verification scripts
│   ├── lusnar_frames.py        # Shared coordinate conventions, PFM depth reader & path resolution
│   ├── camera_to_rover_transform.npy
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation & Running

### 1. Python AI Server (`PythonAI/`)

Requires **Python 3.10+** (tested on Python 3.12 with CPU-only PyTorch).

```bash
cd PythonAI
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the local HTTP bridge on `http://127.0.0.1:5055` (`--depth-backend auto` loads `lusnar_depth_cnn_v1` with Ridge fallback):

```bash
python rover_ai/server.py --host 127.0.0.1 --port 5055 --depth-backend auto
```

Verify server readiness:

```bash
curl http://127.0.0.1:5055/health
```

- Switch depth backend explicitly with `--depth-backend ridge` or `--depth-backend cnn` (or env var `ROVER_DEPTH_BACKEND`).
- Optional environment overrides when using an external LuSNAR dataset / export directory: `LUSNAR_DATASET_DIR`, `LUNAR_TERRAIN_EXPORT_DIR`, `LUNAR_PROJECT_DIR`.

### 2. Unity 6 Simulation

1. Open the project root (`LunarRoverSimulation/`) in **Unity 6 (`6000.3.28f1`)**.
2. Open [Assets/Scenes/LunarEnvironment.unity](Assets/Scenes/LunarEnvironment.unity).
3. Ensure the Python AI server is listening on `http://127.0.0.1:5055`.
4. Press **Play**.
   - **AUTO mode:** Rover requests navigation commands every `0.15 s`, builds coverage across the reconstructed terrain, avoids hazards, and exposes live depth/obstacle/map overlays on the dashboard.
   - **MANUAL mode:** Toggle on the HUD (`MODE` button) and drive with `W/A/S/D` or Arrow keys and `Space` brake (`C` switches camera view).

---

## Testing

### Standalone Repository Verification (No External Dataset Required)

```bash
cd PythonAI
python tests/test_repo_smoke.py
```

This verifies repo-relative path resolution, CNN + Ridge loading, metric depth bounds, runtime Ridge fallback, `TerrainCoveragePlanner` loading, obstacle detection, and the live Flask `/health`, `/analyze`, and `/reset` endpoints.

### Full Subsystem & Dataset Validation Suites

Additional validation scripts in `PythonAI/tests/` (`test_cnn_depth_model.py`, `test_rock_detection_and_collision_fix.py`, `test_terrain_aware_navigation.py`, `test_full_lunar_coverage.py`, `test_autonomous_navigation_upgrade.py`, and `test_lunar_rover_system.py`) include checks against the full **LuSNAR `Moon_1`** dataset (`LUSNAR_DATASET_DIR`), historical Unity frame captures (`Processing/ai_runs/`), or optional `open3d` (`test_lunar_rover_system.py`), which are intentionally excluded from Git tracking via `.gitignore`.

---

## Excluded Files

Per repository hygiene, `.gitignore` excludes Unity generated directories (`Library/`, `Temp/`, `Obj/`, `Logs/`, `UserSettings/`), IDE files, Python virtual environments and bytecode (`.venv/`, `__pycache__/`), raw LuSNAR point clouds/images (`LuSNAR/`), raw terrain exports (`UnityExport/`), backups (`Backups/`, `*.bak`), and runtime logs/artifacts (`logs/`, `Processing/`, `*.jsonl`).

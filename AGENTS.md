# Repository Guidelines

## Project Structure

- `src/`: calibration and realtime entry points plus reusable detection and 3D modules.
- `src/contact/`: online contact-detection features and state machine.
- `src/realtime/`: realtime runner, ball/player filters, correction, rendering,
  and the interactive manual-anchor editor.
- `src/court_model.py`: badminton court geometry (13.40m x 6.10m doubles, 1.55m net height).
- `models/`: TrackNetV3 shuttle checkpoint and optional ONNX detector weights.
- `config/`: calibration JSON files.
- `data/raw/`: original match videos and reference snapshots.
- `data/clips/`: short clips used for development and demos.
- `data/calibration/`: calibration frame and generated calibration overlays.
- `outputs/`: generated JSON, JSONL, images, and videos grouped by experiment.
- `docs/`: historical notes. Root-level `README.md` contains current commands.

Scripts resolve built-in resources from the repository root, so commands may be launched from any working directory. User-supplied paths remain relative to the caller.

## Development Commands

```powershell
python -m compileall src
python src\calibrate.py --repick --video data\raw\video.mp4 --output config\calibration.json
python src\realtime_track.py data\raw\video.mp4 --calibration config\calibration.json --display --manual --manual-output-dir outputs\manual\session
```

Generated files belong under `outputs/`; do not add new root-level artifacts.

## Coding and Testing

Use four-space indentation, `snake_case` names, and `UPPER_SNAKE_CASE` constants. Include units in names such as `_px`, `_m`, and `_mps`. Keep pipeline stages independently runnable and preserve documented JSON schemas.

No formal test suite exists. At minimum, compile all modules.

## Key Badminton-Specific Changes

- Court: 13.40m x 6.10m doubles, net at X=6.70m, height 1.55m
- Landmarks: 10 ground (4 corners + center line + short service lines), 2 singles-sideline ground at net, 2 singles-sideline net-top
- Fitting: hard endpoints, gravity plus quadratic drag, terminal velocity fitted near 6.8 m/s
- Geometry keys: `short_service_left_x_m`, `short_service_right_x_m` instead of `attack_*`
- Manual tracking: START/END are fully manual; TrackNetV3 runs only on CALCULATE.

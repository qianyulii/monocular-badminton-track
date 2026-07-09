# CLAUDE.md

## Goal

Adapt the fixed-camera realtime volleyball tracker into a badminton trajectory
editor. Output: shuttlecock 3D trajectories from manual anchor annotations
with camera calibration.

## Current Pipeline

1. `src/calibrate.py`: ground homography `H` and full projection `P` using
   badminton court landmarks (13.40m x 6.10m, 1.55m net).
2. `src/realtime_track.py`: manual trajectory editor with seek controls,
   START/END anchor placement, and trajectory fitting.
3. Fitting: constant-acceleration model with wide bounds (±80 m/s^2 in X/Y,
   -60 to +20 in Z) and weak gravity prior to accommodate shuttlecock drag.

Ground XY is reliable. Airborne Z remains low-confidence because the
constant-acceleration model does not capture shuttlecock aerodynamic drag.

## Repository Layout

See `README.md`. Keep Python in `src/`, weights in `models/`, inputs in `data/`,
configuration in `config/`, and generated artifacts in `outputs/`.

## Runtime

Use `python` with the dependencies from `requirements.txt`. ONNX Runtime GPU
uses CUDA with CPU fallback. The shuttlecock detection model is TBD — the
current ball_detector wraps a volleyball YOLOX model that will not work for
shuttlecocks.

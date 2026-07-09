# Manual Badminton Trajectory Tracking

Fixed-camera, single-view badminton trajectory editor. Adapted from the
volleyball tracking project. This branch currently supports:

1. Calibrate a camera from a video with `src/calibrate.py`.
2. Open the video with that calibration in the manual trajectory editor using
   `src/realtime_track.py`.

The reconstructed 3D trajectory is labeled `LOW`. It uses a quadratic-drag
point-mass model parameterized by shuttlecock terminal velocity.

## Key Differences from Volleyball

| Aspect | Volleyball | Badminton |
|--------|-----------|-----------|
| Court | 18m x 9m | 13.40m x 6.10m (doubles) |
| Net height | 2.43m | 1.55m |
| Net position | X = 9m | X = 6.70m |
| Attack / Service lines | 3m from net | 1.98m short service lines |
| Vertical ref points | Posts outside sidelines | Singles sideline / net intersections |
| Ball flight | Parabola (gravity-dominant) | High drag, non-parabolic |
| Trajectory model | Constant acceleration | Gravity + quadratic drag |

## Project Layout

```text
src/calibrate.py          Video-frame selection and camera calibration
src/realtime_track.py     Video tracking and manual trajectory editor
src/calibration/          Calibration input helpers
src/realtime/manual/      Manual anchors, fitting, session, and export
src/court_model.py        Badminton court geometry and landmarks
models/                   TrackNetV3 checkpoint and optional ONNX models
config/                   Calibration JSON files
data/raw/                 Source videos
data/calibration/         Selected calibration frames
outputs/manual/           Saved sessions and exported review clips
```

## Setup

```powershell
python -m pip install -r requirements.txt
```

## 1. Calibrate the Video

For a new camera/video:

```powershell
python src\calibrate.py --repick ^
  --video data\raw\video.mp4 ^
  --output config\calibration.json
```

The first window selects the reference frame. Drag the timeline, use the arrow
keys for single-frame movement, `A`/`D` for one second, and Page Up/Down for
ten seconds. Press Enter or Space to open the calibration editor.

Place points 1–10 on ground court landmarks, points 11–12 at the singles
sideline / net intersections on the ground, and points 13–14 at the same
positions but at net-top height (1.55m). Press Enter, `S`, or **Save & Solve**
to write the JSON.

## 2. Run the Manual Editor

```powershell
python src\realtime_track.py ^
  data\raw\video.mp4 ^
  --calibration config\calibration.json ^
  --display --manual ^
  --manual-output-dir outputs\manual\session
```

Use the bottom timeline to seek. Select `START` or `END`, set the endpoint on
the current frame, and drag the projected X/Y guides or their intersection.
START and END heights can both be adjusted on their Z guides.
Setting START or END is fully manual and does not invoke a detector.
`CALCULATE` runs TrackNetV3 over the selected frame range, then fits a
trajectory through both hard endpoints. Clicking or starting a drag pauses
playback; moving the mouse without clicking does not.

## Shuttlecock Detection Model

Manual `CALCULATE` uses `models/TrackNet_best.pt`, from the official TrackNetV3
checkpoint. It consumes eight consecutive RGB frames plus a median background
and produces shuttlecock heatmaps. The model is loaded lazily; normal preview
and setting START/END do not load it. Inference runs in a child process to keep
PyTorch and SciPy OpenMP runtimes isolated. TrackNetV3 code is MIT-licensed;
see `models/TRACKNETV3_LICENSE.txt`.

The first implementation stores direct TrackNet detections only. Missing frames
are not yet filled by InpaintNet.

## Development Check

```powershell
python -m compileall src
python src\calibrate.py --help
python src\realtime_track.py --help
```

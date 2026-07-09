"""Repository paths shared by command-line scripts.

All built-in defaults are absolute and independent of the current working
directory. User-supplied CLI paths remain relative to the caller's directory.
"""
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "src" else _HERE
SRC_DIR = ROOT / "src"
MODELS_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLIPS_DIR = DATA_DIR / "clips"
CALIBRATION_DATA_DIR = DATA_DIR / "calibration"
OUTPUTS_DIR = ROOT / "outputs"

CALIBRATION_JSON = CONFIG_DIR / "calibration.json"
CALIBRATION_FRAME = CALIBRATION_DATA_DIR / "calib_frame.png"
# TODO: replace with badminton shuttlecock detection model
BALL_MODEL = MODELS_DIR / "shuttlecock_detector.onnx"
TRACKNET_MODEL = MODELS_DIR / "TrackNet_best.pt"
# Person detector (reuse YOLOX COCO model for player detection)
PERSON_MODEL = MODELS_DIR / "yolox_s_coco.onnx"
SERVE_CLIP = CLIPS_DIR / "serve_02.mp4"
SERVE_OUTPUT_DIR = OUTPUTS_DIR / "serve_02"
REALTIME_OUTPUT_DIR = OUTPUTS_DIR / "realtime"


def ensure_parent(path):
    """Create an output path's parent directory and return it as a Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

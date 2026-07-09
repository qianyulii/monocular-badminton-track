"""Nuitka entry point for the fixed-calibration manual tracker package."""

# nuitka-project: --mode=standalone
# nuitka-project: --assume-yes-for-downloads
# nuitka-project: --output-dir={MAIN_DIRECTORY}/../dist
# nuitka-project: --output-filename=hawkeye_1020.exe
# nuitka-project: --remove-output
# nuitka-project: --windows-console-mode=force
# nuitka-project: --nofollow-import-to=matplotlib
# nuitka-project: --nofollow-import-to=torch
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../models/yolox-s_diverse45_avg_stage3_decode_5_15_newdata2_noval_negative.onnx=models/yolox-s_diverse45_avg_stage3_decode_5_15_newdata2_noval_negative.onnx
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../config/calibration.json=config/calibration.json
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../README.md=README.md
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../README.zh-CN.md=README.zh-CN.md
# nuitka-project: --report={MAIN_DIRECTORY}/../dist/compilation-report.xml

import argparse

import numpy as np

from ball_detector import BallDetector
from paths import CALIBRATION_JSON
from realtime.runner import run


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Manual badminton trajectory editor packaged with the fixed "
            "1020 camera calibration."))
    parser.add_argument("video", nargs="?", help="source video path")
    parser.add_argument(
        "--output-dir",
        help="directory for session, tracking log, and exported clips")
    parser.add_argument(
        "--session",
        help="session JSON override; otherwise OUTPUT_DIR/session.json")
    parser.add_argument(
        "--log",
        help="tracking JSONL override; otherwise OUTPUT_DIR/realtime.jsonl")
    parser.add_argument("--player-every", type=int, default=3)
    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--display-height", type=int, default=720)
    parser.add_argument(
        "--no-throttle", action="store_true",
        help="process as fast as possible instead of following video time")
    parser.add_argument(
        "--check-gpu", action="store_true",
        help="initialize the ball model, run dummy inference, and require CUDA")
    return parser


def check_gpu():
    image = np.zeros((720, 1280, 3), np.uint8)
    detectors = [("ball", BallDetector())]
    for label, detector in detectors:
        providers = detector.sess.get_providers()
        print(f"{label} providers: {providers}")
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"{label} detector did not initialize CUDAExecutionProvider")
        detections = detector.detect(image)
        print(
            f"{label} CUDA inference: OK "
            f"({len(detections)} dummy detections)")
    print("GPU CHECK PASSED")


def main(require_gpu=False):
    parser = build_arg_parser()
    package_args = parser.parse_args()
    if not CALIBRATION_JSON.is_file():
        parser.error(
            f"packaged calibration is missing: {CALIBRATION_JSON}")
    if package_args.check_gpu:
        try:
            check_gpu()
        except Exception as exc:
            parser.exit(2, f"GPU CHECK FAILED: {exc}\n")
        return
    if not package_args.video:
        parser.error("video is required unless --check-gpu is used")
    if not package_args.output_dir:
        parser.error("--output-dir is required unless --check-gpu is used")

    args = argparse.Namespace(
        video=package_args.video,
        display=True,
        output=None,
        log=package_args.log,
        calibration=str(CALIBRATION_JSON),
        player_every=package_args.player_every,
        display_width=package_args.display_width,
        display_height=package_args.display_height,
        no_throttle=package_args.no_throttle,
        no_progress=True,
        manual=True,
        manual_session=package_args.session,
        manual_output_dir=package_args.output_dir,
        require_gpu=bool(require_gpu),
    )
    run(args)


if __name__ == "__main__":
    main()

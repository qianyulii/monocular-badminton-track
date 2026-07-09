"""On-demand ball tracking for one manually selected flight."""

import cv2

from ball_detector import BallDetector
from realtime.ball import BallKalman2D


class ManualFlightTracker:
    """Load the detector lazily and scan only a selected flight."""

    def __init__(self, video, fps, require_gpu=False):
        self.video = str(video)
        self.fps = float(fps)
        self.require_gpu = bool(require_gpu)
        self.detector = None
        self.providers = None

    def _ensure_detector(self, status=None):
        if self.detector is None:
            if status is not None:
                status("Loading ball model...")
            self.detector = BallDetector()
            self.providers = self.detector.sess.get_providers()
            print("manual ball providers:", self.providers, flush=True)
        if self.require_gpu and \
                "CUDAExecutionProvider" not in self.providers:
            raise RuntimeError(
                "CUDAExecutionProvider is unavailable; install the CUDA 12 "
                "and cuDNN 9 runtime required by ONNX Runtime GPU")

    def scan(self, start_frame, end_frame, start_uv_px, status=None):
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        if end_frame <= start_frame:
            raise RuntimeError("END must be after START before tracking")
        self._ensure_detector(status)

        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot reopen {self.video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        ball_filter = BallKalman2D()
        ball_filter.update({
            "u": float(start_uv_px[0]),
            "v": float(start_uv_px[1]),
            "conf": 1.0,
        })
        total = end_frame - start_frame + 1
        progress_step = max(1, total // 10)
        observations = []
        frame_idx = start_frame
        try:
            while frame_idx <= end_frame:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"source video ended at f{frame_idx}")
                ball_filter.predict(1.0 / self.fps)
                detections = self.detector.detect(frame)
                selected = ball_filter.choose(detections)
                ball_filter.update(selected)
                if selected is not None:
                    observations.append({
                        "frame": int(frame_idx),
                        "u": float(selected["u"]),
                        "v": float(selected["v"]),
                        "confidence": float(selected.get("conf", 0.0)),
                    })
                completed = frame_idx - start_frame + 1
                if status is not None and (
                        completed == total or completed % progress_step == 0):
                    status(
                        f"Tracking ball: {completed}/{total} frames, "
                        f"{len(observations)} detections")
                frame_idx += 1
        finally:
            cap.release()
        return observations

    def detect_frame(self, frame_idx, status=None):
        """Detect the highest-confidence ball on one explicitly selected frame."""
        self._ensure_detector(status)
        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot reopen {self.video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise RuntimeError(f"cannot read END frame f{frame_idx}")
        detections = self.detector.detect(frame)
        if not detections:
            return None
        return max(detections, key=lambda item: item["conf"])

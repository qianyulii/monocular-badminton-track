"""Heavy TrackNetV3 inference implementation used by the worker process."""

from pathlib import Path

import cv2
import numpy as np
import torch

from paths import TRACKNET_MODEL
from realtime.manual.tracknet_model import TrackNet


MODEL_WIDTH_PX = 512
MODEL_HEIGHT_PX = 288
HEATMAP_THRESHOLD = 0.5


class ManualShuttleTracker:
    """Load TrackNet lazily and scan only when CALCULATE is requested."""

    def __init__(
            self, video, fps, model_path=TRACKNET_MODEL, batch_size=2):
        self.video = str(video)
        self.fps = float(fps)
        self.model_path = Path(model_path)
        self.batch_size = max(1, int(batch_size))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.sequence_length = None
        self.background_mode = None

    def _ensure_model(self, status=None):
        if self.model is not None:
            return
        if not self.model_path.exists():
            raise RuntimeError(
                f"TrackNet checkpoint not found: {self.model_path}")
        if status is not None:
            status(f"Loading TrackNetV3 on {self.device}...")
        checkpoint = torch.load(
            self.model_path, map_location=self.device)
        params = checkpoint["param_dict"]
        self.sequence_length = int(params["seq_len"])
        self.background_mode = str(params.get("bg_mode", ""))
        if self.background_mode != "concat":
            raise RuntimeError(
                "this TrackNet wrapper requires bg_mode=concat")
        self.model = TrackNet(
            in_channels=(self.sequence_length + 1) * 3,
            out_channels=self.sequence_length,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        print(
            f"manual shuttle tracker: TrackNetV3 device={self.device}, "
            f"seq_len={self.sequence_length}, "
            f"bg_mode={self.background_mode}",
            flush=True,
        )

    @staticmethod
    def _read_frames(video, start_frame, end_frame):
        capture = cv2.VideoCapture(video)
        if not capture.isOpened():
            raise RuntimeError(f"cannot reopen {video}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        frames = []
        try:
            for frame_idx in range(int(start_frame), int(end_frame) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"source video ended at f{frame_idx}")
                frames.append(frame)
        finally:
            capture.release()
        return frames

    @staticmethod
    def _prepare_frames(frames):
        resized = np.asarray([
            cv2.cvtColor(
                cv2.resize(frame, (MODEL_WIDTH_PX, MODEL_HEIGHT_PX)),
                cv2.COLOR_BGR2RGB,
            )
            for frame in frames
        ], dtype=np.float32)
        return resized / 255.0

    @staticmethod
    def _ensemble_weights(length):
        weights = np.ones(length, dtype=np.float32)
        for index in range((length + 1) // 2):
            value = index + 1
            weights[index] = value
            weights[length - index - 1] = value
        return weights

    @staticmethod
    def _heatmap_point(heatmap):
        binary = np.asarray(
            heatmap > HEATMAP_THRESHOLD, dtype=np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        x_px, y_px, width_px, height_px = cv2.boundingRect(contour)
        return {
            "x": x_px + width_px / 2.0,
            "y": y_px + height_px / 2.0,
            "confidence": float(np.max(heatmap[contour[:, 0, 1],
                                                   contour[:, 0, 0]])),
        }

    def scan(self, start_frame, end_frame, _start_uv_px=None, status=None):
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        if end_frame <= start_frame:
            raise RuntimeError("END must be after START before tracking")
        self._ensure_model(status)
        frames = self._read_frames(self.video, start_frame, end_frame)
        prepared = self._prepare_frames(frames)
        frame_count = len(prepared)
        if frame_count < self.sequence_length:
            raise RuntimeError(
                f"flight needs at least {self.sequence_length} frames "
                "for TrackNetV3")

        background = np.median(prepared, axis=0)
        heatmap_sum = np.zeros(
            (frame_count, MODEL_HEIGHT_PX, MODEL_WIDTH_PX),
            dtype=np.float32)
        weight_sum = np.zeros(frame_count, dtype=np.float32)
        weights = self._ensemble_weights(self.sequence_length)
        sequence_count = frame_count - self.sequence_length + 1

        with torch.inference_mode():
            for batch_start in range(0, sequence_count, self.batch_size):
                batch_starts = range(
                    batch_start,
                    min(sequence_count, batch_start + self.batch_size),
                )
                model_inputs = []
                for sequence_start in batch_starts:
                    sequence = prepared[
                        sequence_start:
                        sequence_start + self.sequence_length]
                    # The released checkpoint was trained with the median
                    # background as the first RGB channel group.
                    model_input = np.concatenate(
                        [background, *sequence], axis=2)
                    model_inputs.append(np.transpose(
                        model_input, (2, 0, 1)))
                predictions = self.model(torch.from_numpy(
                    np.stack(model_inputs)).to(self.device)).cpu().numpy()
                for prediction_index, sequence_start in enumerate(batch_starts):
                    prediction = predictions[prediction_index]
                    for offset, weight in enumerate(weights):
                        frame_offset = sequence_start + offset
                        heatmap_sum[frame_offset] += (
                            prediction[offset] * weight)
                        weight_sum[frame_offset] += weight
                completed = min(
                    sequence_count, batch_start + self.batch_size)
                if status is not None and (
                        completed == sequence_count
                        or completed % max(1, sequence_count // 10) <=
                        self.batch_size):
                    status(
                        f"TrackNetV3: {completed}/"
                        f"{sequence_count} sequences")

        observations = []
        for offset in range(frame_count):
            heatmap = heatmap_sum[offset] / max(weight_sum[offset], 1e-6)
            point = self._heatmap_point(heatmap)
            if point is None:
                continue
            observations.append({
                "frame": start_frame + offset,
                "u": point["x"] * frames[offset].shape[1] / MODEL_WIDTH_PX,
                "v": point["y"] * frames[offset].shape[0] / MODEL_HEIGHT_PX,
                "confidence": point["confidence"],
                "source": "tracknet",
            })
        return observations

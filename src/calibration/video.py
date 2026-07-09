"""Read or interactively select a single calibration frame from a video."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    image: np.ndarray
    frame_index: int
    fps: float
    frame_count: int

    @property
    def time_s(self):
        return self.frame_index / self.fps


def parse_time_seconds(value):
    """Parse seconds or HH:MM:SS(.sss) into non-negative seconds."""
    text = str(value).strip()
    if not text:
        raise ValueError("time cannot be empty")
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError("expected seconds, MM:SS, or HH:MM:SS")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid time: {value}") from exc
    if any(number < 0 for number in numbers):
        raise ValueError("time cannot be negative")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60.0 + number
    return seconds


def _open_video(video_path):
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"video reports invalid FPS: {fps}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, max(0, frame_count)


def _read_at(cap, frame_index, fps, frame_count):
    if frame_index < 0:
        raise ValueError("frame index cannot be negative")
    if frame_count and frame_index >= frame_count:
        raise ValueError(
            f"frame index {frame_index} is outside 0..{frame_count - 1}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read video frame {frame_index}")
    actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
    if actual < 0:
        actual = int(frame_index)
    return VideoFrame(frame, actual, fps, frame_count)


def read_video_frame(video_path, frame_index=None, time_s=None):
    """Read one frame without opening a window."""
    if frame_index is not None and time_s is not None:
        raise ValueError("specify frame_index or time_s, not both")
    cap, fps, frame_count = _open_video(video_path)
    try:
        if time_s is not None:
            frame_index = int(round(float(time_s) * fps))
        if frame_index is None:
            frame_index = 0
        return _read_at(cap, int(frame_index), fps, frame_count)
    finally:
        cap.release()


def _format_time(seconds):
    milliseconds = int(round(max(0.0, seconds) * 1000.0))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs = remainder / 1000.0
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def _annotate(frame, selected, video_name):
    preview = frame.copy()
    height, width = preview.shape[:2]
    overlay = preview.copy()
    panel_height = min(92, height)
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, preview, 0.38, 0, preview)
    total = selected.frame_count
    total_text = str(total - 1) if total else "?"
    cv2.putText(
        preview,
        f"{video_name}  frame {selected.frame_index}/{total_text}  "
        f"time {_format_time(selected.time_s)}",
        (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (255, 255, 255), 1,
        cv2.LINE_AA)
    cv2.putText(
        preview,
        "Left/Right: 1 frame   A/D: 1 s   PgUp/PgDn: 10 s   "
        "Enter/Space: use frame   Esc: cancel",
        (14, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 225, 235), 1,
        cv2.LINE_AA)
    return preview


def select_video_frame(video_path, initial_frame=0, display_width=1280,
                       display_height=800):
    """Open a seekable OpenCV selector and return the accepted frame."""
    cap, fps, frame_count = _open_video(video_path)
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(
            "interactive selection requires a known video frame count")

    window = "Select calibration frame"
    state = {"target": int(np.clip(initial_frame, 0, frame_count - 1)),
             "suppress": False}

    def on_seek(position):
        if not state["suppress"]:
            state["target"] = int(position)

    selected = None
    shown_index = None
    video_name = Path(video_path).name
    window_created = False
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        window_created = True
        cv2.resizeWindow(window, int(display_width), int(display_height))
        cv2.createTrackbar(
            "frame", window, state["target"], frame_count - 1, on_seek)
        print(
            "Select calibration frame: drag the frame slider, use arrow/A/D/"
            "Page keys, then press Enter or Space.")
        while True:
            target = int(np.clip(state["target"], 0, frame_count - 1))
            if target != shown_index:
                selected = _read_at(cap, target, fps, frame_count)
                shown_index = selected.frame_index
                state["suppress"] = True
                cv2.setTrackbarPos("frame", window, shown_index)
                state["suppress"] = False
                cv2.imshow(window, _annotate(selected.image, selected, video_name))

            key = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("video frame selection cancelled")
            if key in (13, 10, 32):
                return selected
            if key == 27:
                raise RuntimeError("video frame selection cancelled")

            step = None
            if key in (2424832, 65361, ord(",")):
                step = -1
            elif key in (2555904, 65363, ord(".")):
                step = 1
            elif key in (ord("a"), ord("A")):
                step = -max(1, int(round(fps)))
            elif key in (ord("d"), ord("D")):
                step = max(1, int(round(fps)))
            elif key in (2162688, 65365):
                step = -max(1, int(round(10 * fps)))
            elif key in (2228224, 65366):
                step = max(1, int(round(10 * fps)))
            elif key in (2359296, 65360):
                state["target"] = 0
            elif key in (2293760, 65367):
                state["target"] = frame_count - 1
            if step is not None:
                state["target"] = int(np.clip(
                    shown_index + step, 0, frame_count - 1))
    finally:
        cap.release()
        if window_created:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass

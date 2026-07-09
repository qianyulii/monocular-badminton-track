"""Reusable shuttlecock detector wrapping the YOLOX-s ONNX model.

Verified model details (see CLAUDE.md):
  - 640x640 input, RGB order (NOT BGR), no normalization
  - output (8400, 6) = [cx, cy, w, h, obj_conf, class_conf], already decoded
  - single class (ball); only fires while the ball is in flight
"""
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from paths import BALL_MODEL

MODEL_PATH = str(BALL_MODEL)
INPUT_SIZE = 640
_DLL_DIR_HANDLES = []


def preferred_providers():
    available = ort.get_available_providers()
    nvidia_root = None
    if os.name == "nt":
        for dll_dir in os.environ.get(
                "HAWKEYE_CUDA_DLL_DIRS", "").split(os.pathsep):
            if dll_dir and Path(dll_dir).is_dir():
                _DLL_DIR_HANDLES.append(
                    os.add_dll_directory(str(Path(dll_dir).resolve())))
        nvidia_root = Path(ort.__file__).resolve().parents[1] / "nvidia"
        if nvidia_root.exists() and not _DLL_DIR_HANDLES:
            for dll_dir in nvidia_root.glob("*/bin"):
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_dir)))
                os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ["PATH"]
    if "CUDAExecutionProvider" in available and \
            nvidia_root is not None and nvidia_root.exists() and \
            hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def letterbox(img, size=INPUT_SIZE):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (nw, nh))
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_top = (size - nh) // 2
    pad_left = (size - nw) // 2
    padded[pad_top:pad_top + nh, pad_left:pad_left + nw] = img_resized
    return padded, scale, pad_left, pad_top


class BallDetector:
    def __init__(self, model_path=MODEL_PATH, conf_thresh=0.3, nms_thresh=0.45):
        self.sess = ort.InferenceSession(
            model_path, providers=preferred_providers())
        self.input_name = self.sess.get_inputs()[0].name
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

    def _preprocess(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_lb, scale, pad_left, pad_top = letterbox(img_rgb)
        blob = img_lb.astype(np.float32).transpose(2, 0, 1)[None]  # NCHW, RGB, no norm
        return blob, scale, pad_left, pad_top

    def _postprocess(self, output, scale, pad_left, pad_top):
        preds = output[0]  # (8400, 6)
        scores = preds[:, 4] * preds[:, 5]
        mask = scores > self.conf_thresh
        preds, scores = preds[mask], scores[mask]
        if len(preds) == 0:
            return []
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - w / 2 - pad_left) / scale
        y1 = (cy - h / 2 - pad_top) / scale
        x2 = (cx + w / 2 - pad_left) / scale
        y2 = (cy + h / 2 - pad_top) / scale
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                               self.conf_thresh, self.nms_thresh)
        out = []
        for i in (idx.flatten() if len(idx) else []):
            bx = boxes[i]
            u = float((bx[0] + bx[2]) / 2)
            v = float((bx[1] + bx[3]) / 2)
            out.append({"u": u, "v": v, "conf": float(scores[i]),
                        "box": [float(b) for b in bx]})
        return out

    def detect(self, img_bgr):
        """Return list of dicts {u, v, conf, box} for one BGR frame."""
        blob, scale, pad_left, pad_top = self._preprocess(img_bgr)
        output = self.sess.run(None, {self.input_name: blob})[0]
        return self._postprocess(output, scale, pad_left, pad_top)

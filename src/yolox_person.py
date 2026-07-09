"""Apache-2.0 person detector using a COCO-pretrained YOLOX-s ONNX (no torch/
ultralytics -> license-clean, like the ball detector). Returns person boxes;
the box bottom-center is the ground point for court projection.

Stock YOLOX preprocessing: BGR, top-left letterbox to 640, no normalization.
Output is raw per-anchor predictions -> standard grid/stride decode.

CLI (feasibility viz): python yolox_person.py <clip.mp4> <frame_idx> [prefix]
"""
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from paths import PERSON_MODEL

MODEL = str(PERSON_MODEL)
INPUT = 640
STRIDES = (8, 16, 32)
PERSON_CLASS = 0
_DLL_DIR_HANDLES = []


def preferred_providers():
    available = ort.get_available_providers()
    if os.name == "nt":
        nvidia_root = Path(ort.__file__).resolve().parents[1] / "nvidia"
        if nvidia_root.exists() and not _DLL_DIR_HANDLES:
            for dll_dir in nvidia_root.glob("*/bin"):
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_dir)))
                os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ["PATH"]
    if "CUDAExecutionProvider" in available and \
            hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def preproc(img, size=INPUT):
    r = size / max(img.shape[:2])
    nh, nw = int(img.shape[0] * r), int(img.shape[1] * r)
    resized = cv2.resize(img, (nw, nh))
    padded = np.full((size, size, 3), 114.0, dtype=np.float32)
    padded[:nh, :nw] = resized                       # top-left pad (YOLOX convention)
    return padded.transpose(2, 0, 1)[None], r        # BGR, CHW, no normalization


def _grids():
    grids, strides = [], []
    for s in STRIDES:
        g = INPUT // s
        xv, yv = np.meshgrid(np.arange(g), np.arange(g))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((g * g, 1), s))
    return np.concatenate(grids, 0), np.concatenate(strides, 0)


_GRID, _STRIDE = _grids()


class PersonDetector:
    def __init__(self, model=MODEL, conf=0.4, nms=0.45):
        self.sess = ort.InferenceSession(
            model, providers=preferred_providers())
        self.iname = self.sess.get_inputs()[0].name
        self.conf, self.nms = conf, nms

    def detect(self, img_bgr):
        blob, r = preproc(img_bgr)
        out = self.sess.run(None, {self.iname: blob})[0][0]   # (8400, 85)
        # decode
        xy = (out[:, :2] + _GRID) * _STRIDE
        wh = np.exp(out[:, 2:4]) * _STRIDE
        scores = out[:, 4:5] * out[:, 5:]                     # obj * cls
        cls_score = scores[:, PERSON_CLASS]
        keep = cls_score > self.conf
        xy, wh, cs = xy[keep], wh[keep], cls_score[keep]
        if len(xy) == 0:
            return []
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r      # x1,y1,w,h in orig px
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), cs.tolist(), self.conf, self.nms)
        out_boxes = []
        for i in (idx.flatten() if len(idx) else []):
            x, y, w, h = boxes[i]
            out_boxes.append((float(x), float(y), float(x + w), float(y + h), float(cs[i])))
        return out_boxes

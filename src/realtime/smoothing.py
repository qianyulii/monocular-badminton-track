"""Display-only smoothing for in-flight 2D ball trails."""
from collections import deque

import numpy as np


class FlightSmoother2D:
    """Maintain a per-flight image-space smoothed trail.

    This is intentionally separate from the detection and Kalman state. It is
    only a visual aid for the realtime display before a segment is batch
    corrected.
    """

    def __init__(self, max_points=90, min_fit_points=4, max_draw_points=120):
        self.points = deque(maxlen=max_points)
        self.min_fit_points = min_fit_points
        self.max_draw_points = max_draw_points

    def clear(self):
        self.points.clear()

    def reset(self, frame=None, uv=None):
        self.clear()
        if frame is not None and uv is not None:
            self.add(frame, uv)

    def add(self, frame, uv):
        if uv is None:
            return
        arr = np.asarray(uv, float)
        if arr.shape[0] < 2 or not np.all(np.isfinite(arr[:2])):
            return
        if self.points and int(frame) == self.points[-1][0]:
            self.points[-1] = (int(frame), float(arr[0]), float(arr[1]))
        else:
            self.points.append((int(frame), float(arr[0]), float(arr[1])))

    def trail(self):
        if not self.points:
            return []
        data = np.asarray(self.points, float)
        frames = data[:, 0]
        uvs = data[:, 1:3]
        if len(data) < self.min_fit_points:
            return [uv.copy() for uv in uvs]

        t = frames - frames[0]
        if t[-1] <= 0:
            return [uv.copy() for uv in uvs]

        degree = min(2, len(data) - 1)
        coeff_u = np.polyfit(t, uvs[:, 0], degree)
        coeff_v = np.polyfit(t, uvs[:, 1], degree)
        sample_count = min(self.max_draw_points, max(len(data), int(t[-1]) + 1))
        sample_t = np.linspace(0.0, t[-1], sample_count)
        return [
            np.array([np.polyval(coeff_u, tau), np.polyval(coeff_v, tau)],
                     float)
            for tau in sample_t
        ]

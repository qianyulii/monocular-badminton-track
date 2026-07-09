"""2D ball filtering for the realtime pipeline."""
import numpy as np


MAX_BALL_MISSES = 8


class BallKalman2D:
    """Constant-velocity image-space filter with short-gap prediction."""

    def __init__(self):
        self.x = None
        self.cov = None
        self.misses = 0
        self.last_innovation = None
        self.last_nis = None

    @property
    def active(self):
        return self.x is not None

    def reset(self):
        self.x = None
        self.cov = None
        self.misses = 0
        self.last_innovation = None
        self.last_nis = None

    def predict(self, dt):
        if not self.active:
            return None
        # Image velocity is stored in pixels/frame. A frame-step model tracks
        # the strong perspective acceleration better than a weak px/s model.
        step = 1.0
        F = np.array([[1, 0, step, 0],
                      [0, 1, 0, step],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], float)
        q = 36.0
        Q = q * np.array([[0.25, 0, 0.5, 0],
                          [0, 0.25, 0, 0.5],
                          [0.5, 0, 1.0, 0],
                          [0, 0.5, 0, 1.0]], float)
        self.x = F @ self.x
        self.cov = F @ self.cov @ F.T + Q
        return self.x[:2].copy()

    def choose(self, detections):
        if not detections:
            return None
        if not self.active:
            return max(detections, key=lambda d: d["conf"])
        predicted = self.x[:2]
        ranked = sorted(detections,
                        key=lambda d: np.linalg.norm(
                            np.array([d["u"], d["v"]]) - predicted))
        if np.linalg.norm(np.array([ranked[0]["u"], ranked[0]["v"]])
                          - predicted) <= 220:
            return ranked[0]
        return max(detections, key=lambda d: d["conf"])

    def update(self, detection):
        if detection is None:
            if self.active:
                self.misses += 1
                if self.misses > MAX_BALL_MISSES:
                    self.reset()
            return None
        z = np.array([detection["u"], detection["v"]], float)
        if not self.active:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.cov = np.diag([9.0, 9.0, 400.0, 400.0])
            self.misses = 0
            self.last_innovation = np.zeros(2)
            self.last_nis = 0.0
            return self.x[:2].copy()
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.diag([9.0, 9.0])
        innovation = z - H @ self.x
        S = H @ self.cov @ H.T + R
        gain = self.cov @ H.T @ np.linalg.inv(S)
        self.x = self.x + gain @ innovation
        self.cov = (np.eye(4) - gain @ H) @ self.cov
        self.misses = 0
        self.last_innovation = innovation
        self.last_nis = float(innovation.T @ np.linalg.inv(S) @ innovation)
        return self.x[:2].copy()


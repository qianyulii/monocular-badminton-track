"""Experimental low-confidence 3D EKF for realtime display."""
import numpy as np

from reconstruct_3d import G


class BallEKF3D:
    """Experimental ballistic EKF using the current, weak full projection P."""

    def __init__(self, P):
        self.P = np.asarray(P, float)
        self.x = None
        self.cov = None
        self.last_nis = None

    @property
    def active(self):
        return self.x is not None

    def reset(self):
        self.x = None
        self.cov = None
        self.last_nis = None

    def initialize(self, xy, z=2.5):
        self.x = np.array([xy[0], xy[1], z, 0.0, 0.0, 0.0], float)
        self.cov = np.diag([1.0, 1.0, 0.75 ** 2, 225.0, 225.0, 100.0])
        self.last_nis = None

    def predict(self, dt):
        if not self.active:
            return
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        gravity = np.array([0, 0, -0.5 * G * dt ** 2, 0, 0, -G * dt])
        self.x = F @ self.x + gravity
        self.cov = F @ self.cov @ F.T + \
            np.diag([0.01, 0.01, 0.02, 0.5, 0.5, 0.8])

    def update(self, uv):
        if not self.active or uv is None:
            return
        xyz1 = np.r_[self.x[:3], 1.0]
        abc = self.P @ xyz1
        if abs(abc[2]) < 1e-8:
            return
        predicted = abc[:2] / abc[2]
        jac = np.zeros((2, 6))
        jac[0, :3] = (self.P[0, :3] * abc[2]
                      - abc[0] * self.P[2, :3]) / abc[2] ** 2
        jac[1, :3] = (self.P[1, :3] * abc[2]
                      - abc[1] * self.P[2, :3]) / abc[2] ** 2
        innovation = np.asarray(uv, float) - predicted
        R = np.diag([25.0, 25.0])
        S = jac @ self.cov @ jac.T + R
        gain = self.cov @ jac.T @ np.linalg.inv(S)
        self.x = self.x + gain @ innovation
        self.cov = (np.eye(6) - gain @ jac) @ self.cov
        self.last_nis = float(innovation.T @ np.linalg.inv(S) @ innovation)


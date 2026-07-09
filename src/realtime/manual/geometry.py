"""Projection helpers used by the manual anchor editor."""

import numpy as np
from scipy.optimize import minimize_scalar


def project_points(P, points_xyz):
    """Project one or more world-space XYZ points into image pixels."""
    points = np.atleast_2d(np.asarray(points_xyz, float))
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    projected = (np.asarray(P, float) @ homogeneous.T).T
    denominator = projected[:, 2:3]
    if np.any(np.abs(denominator) < 1e-9):
        raise RuntimeError("point projects at infinity")
    return projected[:, :2] / denominator


def intersect_image_ray_with_z_plane(P, uv_px, z_m):
    """Intersect an image ray with the horizontal plane Z=z_m."""
    u_px, v_px = np.asarray(uv_px, float)
    P = np.asarray(P, float)
    rows = np.vstack([
        u_px * P[2] - P[0],
        v_px * P[2] - P[1],
    ])
    lhs = rows[:, :2]
    rhs = -(rows[:, 2] * float(z_m) + rows[:, 3])
    if np.linalg.cond(lhs) > 1e10:
        raise RuntimeError("image ray is nearly parallel to the XY plane")
    xy_m = np.linalg.solve(lhs, rhs)
    xyz_m = np.array([xy_m[0], xy_m[1], float(z_m)], float)
    if not np.all(np.isfinite(xyz_m)):
        raise RuntimeError("invalid image-ray/XY-plane intersection")
    return xyz_m


def closest_z_on_vertical(P, uv_px, xy_m, z_min_m=0.0, z_max_m=8.0):
    """Find the height on a fixed world vertical nearest an image pixel."""
    uv_px = np.asarray(uv_px, float)
    xy_m = np.asarray(xy_m, float)

    def pixel_error(z_m):
        projected = project_points(
            P, [[xy_m[0], xy_m[1], float(z_m)]])[0]
        return float(np.sum((projected - uv_px) ** 2))

    result = minimize_scalar(
        pixel_error, bounds=(float(z_min_m), float(z_max_m)),
        method="bounded", options={"xatol": 1e-5})
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError("could not resolve height on the vertical axis")
    return float(np.clip(result.x, z_min_m, z_max_m))

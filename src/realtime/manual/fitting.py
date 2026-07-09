"""Quadratic-drag shuttle trajectory fitting with two hard 3D anchors."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from realtime.manual.geometry import project_points


G_MPS2 = 9.81
DENSE_SAMPLES = 400
MIN_DURATION_FRAMES = 2
SPARSE_OBSERVATIONS = 3
MODEL_NAME = "hard_endpoints_quadratic_drag_terminal_velocity"

DEFAULT_TERMINAL_VELOCITY_MPS = 6.8
TERMINAL_VELOCITY_LOWER_MPS = 5.5
TERMINAL_VELOCITY_UPPER_MPS = 8.5
TERMINAL_VELOCITY_PRIOR_SIGMA_MPS = 0.7
TERMINAL_VELOCITY_PRIOR_WEIGHT_PX = 3.0
MAX_INITIAL_SPEED_MPS = 150.0


def _derivative(_time_s, state, drag_per_m):
    velocity_mps = state[3:]
    speed_mps = float(np.linalg.norm(velocity_mps))
    gravity_mps2 = np.array([0.0, 0.0, -G_MPS2])
    acceleration_mps2 = (
        gravity_mps2
        - float(drag_per_m) * speed_mps * velocity_mps
    )
    return np.r_[velocity_mps, acceleration_mps2]


def _integrate(
        start_xyz_m, velocity_mps, times_s, terminal_velocity_mps):
    times_s = np.asarray(times_s, float)
    if times_s.ndim != 1 or len(times_s) == 0:
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=float)
    if np.any(times_s < 0) or np.any(np.diff(times_s) < 0):
        raise RuntimeError("trajectory times must be sorted and non-negative")
    end_time_s = float(times_s[-1])
    initial_state = np.r_[
        np.asarray(start_xyz_m, float),
        np.asarray(velocity_mps, float),
    ]
    if end_time_s == 0.0:
        states = np.repeat(initial_state[None, :], len(times_s), axis=0)
        return states[:, :3], states[:, 3:]

    drag_per_m = G_MPS2 / float(terminal_velocity_mps) ** 2
    solution = solve_ivp(
        _derivative,
        (0.0, end_time_s),
        initial_state,
        args=(drag_per_m,),
        t_eval=times_s,
        method="DOP853",
        rtol=1e-7,
        atol=1e-9,
        max_step=min(1.0 / 120.0, end_time_s / 20.0),
    )
    if not solution.success or solution.y.shape[1] != len(times_s):
        raise RuntimeError(f"trajectory integration failed: {solution.message}")
    states = solution.y.T
    return states[:, :3], states[:, 3:]


def positions_at(
        start_xyz_m, velocity_mps, times_s, acceleration_mps2=None,
        terminal_velocity_mps=None):
    """Evaluate either the drag model or a legacy constant-acceleration fit."""
    if terminal_velocity_mps is not None:
        xyz_m, _ = _integrate(
            start_xyz_m, velocity_mps, times_s, terminal_velocity_mps)
        return xyz_m
    times_s = np.asarray(times_s, float)
    acceleration_mps2 = np.asarray(
        acceleration_mps2
        if acceleration_mps2 is not None
        else [0.0, 0.0, -G_MPS2],
        float,
    )
    return (
        np.asarray(start_xyz_m, float)[None, :]
        + times_s[:, None] * np.asarray(velocity_mps, float)[None, :]
        + 0.5 * times_s[:, None] ** 2 * acceleration_mps2[None, :]
    )


def _shoot_velocity(
        start_xyz_m, end_xyz_m, duration_s, terminal_velocity_mps,
        initial_guess_mps=None):
    gravity_mps2 = np.array([0.0, 0.0, -G_MPS2])
    if initial_guess_mps is None:
        initial_guess_mps = (
            end_xyz_m - start_xyz_m
            - 0.5 * gravity_mps2 * duration_s ** 2
        ) / duration_s

    def endpoint_residual(velocity_mps):
        xyz_m, _ = _integrate(
            start_xyz_m,
            velocity_mps,
            [0.0, duration_s],
            terminal_velocity_mps,
        )
        return xyz_m[-1] - end_xyz_m

    fit = least_squares(
        endpoint_residual,
        np.clip(initial_guess_mps, -MAX_INITIAL_SPEED_MPS,
                MAX_INITIAL_SPEED_MPS),
        bounds=(-MAX_INITIAL_SPEED_MPS, MAX_INITIAL_SPEED_MPS),
        xtol=1e-9,
        ftol=1e-9,
        gtol=1e-9,
        max_nfev=120,
    )
    endpoint_error_m = float(np.linalg.norm(endpoint_residual(fit.x)))
    if not fit.success or endpoint_error_m > 1e-4:
        raise RuntimeError(
            "cannot satisfy hard END anchor under drag model "
            f"(error={endpoint_error_m:.6f}m)")
    return np.asarray(fit.x, float), endpoint_error_m


def _fit_terminal_velocity(
        start_xyz_m, end_xyz_m, duration_s, observation_times_s,
        observed_uv_px, observation_weights, projection):
    if len(observation_times_s) == 0:
        velocity_mps, endpoint_error_m = _shoot_velocity(
            start_xyz_m,
            end_xyz_m,
            duration_s,
            DEFAULT_TERMINAL_VELOCITY_MPS,
        )
        return (
            DEFAULT_TERMINAL_VELOCITY_MPS,
            velocity_mps,
            endpoint_error_m,
            None,
        )

    last_velocity_guess = None

    def residual(terminal_velocity_array):
        nonlocal last_velocity_guess
        terminal_velocity_mps = float(terminal_velocity_array[0])
        velocity_mps, _ = _shoot_velocity(
            start_xyz_m,
            end_xyz_m,
            duration_s,
            terminal_velocity_mps,
            initial_guess_mps=last_velocity_guess,
        )
        last_velocity_guess = velocity_mps
        xyz_m, _ = _integrate(
            start_xyz_m,
            velocity_mps,
            observation_times_s,
            terminal_velocity_mps,
        )
        uv_px = project_points(projection, xyz_m)
        image_residual = (
            (uv_px - observed_uv_px) * observation_weights[:, None]
        ).ravel()
        prior = np.array([
            (terminal_velocity_mps - DEFAULT_TERMINAL_VELOCITY_MPS)
            / TERMINAL_VELOCITY_PRIOR_SIGMA_MPS
            * TERMINAL_VELOCITY_PRIOR_WEIGHT_PX
        ])
        return np.r_[image_residual, prior]

    fit = least_squares(
        residual,
        [DEFAULT_TERMINAL_VELOCITY_MPS],
        bounds=(
            [TERMINAL_VELOCITY_LOWER_MPS],
            [TERMINAL_VELOCITY_UPPER_MPS],
        ),
        loss="soft_l1",
        f_scale=10.0,
        max_nfev=80,
    )
    terminal_velocity_mps = float(fit.x[0])
    velocity_mps, endpoint_error_m = _shoot_velocity(
        start_xyz_m,
        end_xyz_m,
        duration_s,
        terminal_velocity_mps,
        initial_guess_mps=last_velocity_guess,
    )
    return terminal_velocity_mps, velocity_mps, endpoint_error_m, fit


def calculate_trajectory(start_anchor, end_anchor, fps, observations, P):
    """Fit terminal velocity while preserving both endpoint positions."""
    start_frame = int(start_anchor["frame"])
    end_frame = int(end_anchor["frame"])
    frame_delta = end_frame - start_frame
    if frame_delta < MIN_DURATION_FRAMES:
        raise RuntimeError(
            f"end frame must be at least {MIN_DURATION_FRAMES} frames "
            "after start")
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise RuntimeError("invalid video FPS")

    start_xyz_m = np.asarray(start_anchor["xyz_m"], float)
    end_xyz_m = np.asarray(end_anchor["xyz_m"], float)
    if start_xyz_m.shape != (3,) or end_xyz_m.shape != (3,) or \
            not np.all(np.isfinite(np.r_[start_xyz_m, end_xyz_m])):
        raise RuntimeError("anchors must contain finite XYZ coordinates")
    if not (0.0 <= start_xyz_m[2] <= 8.0 and
            0.0 <= end_xyz_m[2] <= 8.0):
        raise RuntimeError("anchor Z must remain within 0-8m")

    duration_s = frame_delta / fps
    used = [
        item for item in observations
        if start_frame < int(item["frame"]) < end_frame
        and item.get("uv_px") is not None
    ]
    observation_times_s = np.asarray([
        (int(item["frame"]) - start_frame) / fps for item in used
    ], float)
    observed_uv_px = np.asarray(
        [item["uv_px"] for item in used], float).reshape((-1, 2))
    observation_weights = np.sqrt(np.clip(np.asarray([
        item.get("confidence", 1.0) for item in used
    ], float), 0.25, 1.0))

    terminal_velocity_mps, velocity_start_mps, endpoint_error_m, fit = \
        _fit_terminal_velocity(
            start_xyz_m,
            end_xyz_m,
            duration_s,
            observation_times_s,
            observed_uv_px,
            observation_weights,
            P,
        )

    dense_times_s = np.linspace(0.0, duration_s, DENSE_SAMPLES)
    dense_xyz_m, dense_velocity_mps = _integrate(
        start_xyz_m,
        velocity_start_mps,
        dense_times_s,
        terminal_velocity_mps,
    )
    dense_uv_px = project_points(P, dense_xyz_m)

    residuals_px = []
    if used:
        observation_xyz_m, _ = _integrate(
            start_xyz_m,
            velocity_start_mps,
            observation_times_s,
            terminal_velocity_mps,
        )
        predicted_uv_px = project_points(P, observation_xyz_m)
        residuals_px = np.linalg.norm(
            predicted_uv_px - observed_uv_px, axis=1).tolist()

    rms_px = (
        float(np.sqrt(np.mean(np.square(residuals_px))))
        if residuals_px else None
    )
    apex_index = int(np.argmax(dense_xyz_m[:, 2]))
    apex_m = float(dense_xyz_m[apex_index, 2])
    velocity_end_mps = dense_velocity_mps[-1]
    drag_per_m = G_MPS2 / terminal_velocity_mps ** 2
    warnings = []
    if len(used) == 0:
        warnings.append("NO TRACK SCORE: no accepted detector observations")
    elif len(used) < SPARSE_OBSERVATIONS:
        warnings.append(
            f"SPARSE TRACK: {len(used)} observations "
            f"(< {SPARSE_OBSERVATIONS})")
    if rms_px is not None and rms_px > 5.0:
        warnings.append(f"2D reprojection RMS is high ({rms_px:.1f}px)")
    if fit is not None and not fit.success:
        warnings.append("TERMINAL VELOCITY FIT DID NOT CONVERGE")
    if terminal_velocity_mps < 5.7 or terminal_velocity_mps > 8.3:
        warnings.append(
            "terminal velocity is near the allowed boundary "
            f"({terminal_velocity_mps:.2f}m/s)")
    if float(np.min(dense_xyz_m[:, 2])) < -0.05:
        warnings.append("trajectory goes below the floor")
    if not (0.0 <= apex_m <= 8.0):
        warnings.append(f"apex height is outside 0-8m ({apex_m:.2f}m)")
    if float(np.linalg.norm(velocity_start_mps)) > 120.0:
        warnings.append("initial shuttle speed exceeds 120m/s")

    return {
        "model": MODEL_NAME,
        "confidence": "low",
        "start_frame": start_frame,
        "end_frame": end_frame,
        "duration_s": float(duration_s),
        "start_xyz_m": start_xyz_m.tolist(),
        "end_xyz_m": end_xyz_m.tolist(),
        "terminal_velocity_mps": terminal_velocity_mps,
        "drag_per_m": float(drag_per_m),
        "hard_endpoint_error_m": endpoint_error_m,
        "track_fit_success": fit is None or bool(fit.success),
        "velocity_start_mps": velocity_start_mps.tolist(),
        "velocity_end_mps": velocity_end_mps.tolist(),
        "speed_start_mps": float(np.linalg.norm(velocity_start_mps)),
        "speed_end_mps": float(np.linalg.norm(velocity_end_mps)),
        "apex_m": apex_m,
        "apex_time_s": float(dense_times_s[apex_index]),
        "num_observations": len(used),
        "reprojection_rms_px": rms_px,
        "observation_residuals_px": residuals_px,
        "warnings": warnings,
        "dense_times_s": dense_times_s.tolist(),
        "dense_xyz_m": dense_xyz_m.tolist(),
        "dense_uv_px": dense_uv_px.tolist(),
    }

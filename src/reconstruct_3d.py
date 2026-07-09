"""Reconstruct a badminton flight from a monocular 2D tracklet.

Two modes are available:

1. Legacy mode uses the calibrated projection matrix directly:
     python reconstruct_3d.py tracklet.json
2. Anchored mode selects a player/net-contact -> floor-contact flight and
   jointly fits the ballistic trajectory plus only the vertical column of P:
     python reconstruct_3d.py tracklet.json --contacts contacts.json \
         --clip serve_02.mp4

In anchored mode the reliable ground homography H remains fixed. The floor
contact is a hard XYZ endpoint. Player starts use player XY/contact-height
priors; net starts use the X=9 m plane and a net-height prior. Results are
experimental and include explicit confidence checks.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

import court_model as cm
from paths import CALIBRATION_JSON, SERVE_OUTPUT_DIR, ensure_parent

G = 9.81
PLAYER_XY_SIGMA_M = 1.0
PLAYER_Z_PRIOR_M = 2.5
PLAYER_Z_SIGMA_M = 0.75
REPROJ_SIGMA_PX = 2.0
NETTOP_SIGMA_PX = 8.0
MIN_ANCHORED_DETECTIONS = 5
RECOMMENDED_ANCHORED_DETECTIONS = 8
NET_X_SIGMA_M = 0.10
NET_Y_SIGMA_M = 0.75
NET_Z_SIGMA_M = 0.35
SUPPORTED_START_KINDS = {"player", "net"}


def load_calib(path=str(CALIBRATION_JSON)):
    data = json.load(open(path))
    return data, np.array(data["P"], float), np.array(data["H"], float)


def project(P, pts3d):
    pts = np.atleast_2d(np.asarray(pts3d, float))
    homo = np.hstack([pts, np.ones((len(pts), 1))])
    projected = (P @ homo.T).T
    return projected[:, :2] / projected[:, 2:3]


def pos_at(theta, tau):
    X0, Y0, Z0, Vx, Vy, Vz = theta
    tau = np.asarray(tau, float)
    return np.stack([X0 + Vx * tau,
                     Y0 + Vy * tau,
                     Z0 + Vz * tau - 0.5 * G * tau ** 2], axis=-1)


def fit_parabola(P, taus, uvs):
    """Linear DLT solve for theta=[X0,Y0,Z0,Vx,Vy,Vz]."""
    p1, p2, p3 = P[0], P[1], P[2]
    lhs, rhs = [], []
    for tau, (u, v) in zip(taus, uvs):
        B = np.array([[1, 0, 0, tau, 0, 0],
                      [0, 1, 0, 0, tau, 0],
                      [0, 0, 1, 0, 0, tau],
                      [0, 0, 0, 0, 0, 0]], float)
        d = np.array([0, 0, -0.5 * G * tau ** 2, 1], float)
        for row in (u * p3 - p1, v * p3 - p2):
            lhs.append(row @ B)
            rhs.append(-(row @ d))
    theta, *_ = np.linalg.lstsq(np.array(lhs), np.array(rhs), rcond=None)
    return theta


def reproj_resid(P, theta, taus, uvs):
    return np.linalg.norm(project(P, pos_at(theta, taus)) - uvs, axis=1)


def ransac_fit(P, taus, uvs, iters=300, threshold=4.0, seed=0):
    rng = np.random.default_rng(seed)
    best_inliers = None
    for _ in range(iters):
        idx = np.arange(len(taus)) if len(taus) <= 5 else \
            rng.choice(len(taus), 5, replace=False)
        try:
            theta = fit_parabola(P, taus[idx], uvs[idx])
        except np.linalg.LinAlgError:
            continue
        inliers = reproj_resid(P, theta, taus, uvs) < threshold
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers is None or best_inliers.sum() < 4:
        raise RuntimeError("could not find a valid ballistic fit")
    return fit_parabola(P, taus[best_inliers], uvs[best_inliers]), best_inliers


def select_flight(tracklet, contacts):
    """Select the first supported contact followed by a floor contact."""
    ordered = sorted(contacts["contacts"], key=lambda c: c["frame"])
    for start in ordered:
        if start["kind"] not in SUPPORTED_START_KINDS or \
                not start.get("anchor_xy"):
            continue
        end = next((c for c in ordered
                    if c["frame"] > start["frame"] and c["kind"] == "floor"
                    and c.get("anchor_xy")), None)
        if end is None:
            continue
        segment = [p for p in tracklet["tracklet"]
                   if start["frame"] <= p["frame"] <= end["frame"]]
        if len(segment) < MIN_ANCHORED_DETECTIONS:
            raise RuntimeError(
                "selected contact interval has too few detections "
                f"({len(segment)} < {MIN_ANCHORED_DETECTIONS})")
        return start, end, segment
    raise RuntimeError(
        "no supported player/net-contact -> floor-contact interval found")


def compose_projection(H, vertical_column):
    """P=[H_x, H_y, P_z, H_translation], preserving all Z=0 projections."""
    return np.column_stack([H[:, 0], H[:, 1], vertical_column, H[:, 2]])


def pixel_intersection_with_x_plane(P, uv, x_m):
    """Intersect an image ray with the vertical world plane X=x_m."""
    u, v = map(float, uv)
    rows = np.vstack([u * P[2] - P[0], v * P[2] - P[1]])
    lhs = rows[:, 1:3]
    rhs = -(rows[:, 0] * float(x_m) + rows[:, 3])
    yz, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    point = np.array([float(x_m), yz[0], yz[1]], float)
    if not np.all(np.isfinite(point)):
        raise RuntimeError("net-plane image-ray intersection is invalid")
    return point


def anchored_positions(landing_xy, velocity_at_landing, times_to_landing):
    t = np.asarray(times_to_landing, float)
    vx, vy, vz = velocity_at_landing
    return np.stack([landing_xy[0] + vx * t,
                     landing_xy[1] + vy * t,
                     vz * t - 0.5 * G * t ** 2], axis=-1)


def calibration_net_points(calib):
    if "net_top_world_points" in calib and "net_top_image_points" in calib:
        return (np.asarray(calib["net_top_world_points"], float),
                np.asarray(calib["net_top_image_points"], float))

    image_points = calib.get("image_points", [])
    if len(image_points) < 12:
        raise RuntimeError("calibration needs the two saved net-top image points")

    # Legacy 12-point calibration: ground controls followed by the two net
    # tops at the sidelines. Kept for existing outputs until recalibration.
    geometry = cm.geometry_from_dict(calib.get("court_geometry"))
    net_x = geometry["center_x_m"]
    width = geometry["width_m"]
    net_height = geometry["net_height_m"]
    world = np.array([
        (net_x, 0, net_height),
        (net_x, width, net_height),
    ], float)
    image = np.array(image_points[10:12], float)
    return world, image


def anchored_fit(calib, P_initial, H, tracklet, contacts):
    start, end, segment = select_flight(tracklet, contacts)
    fps = float(tracklet["fps"])
    landing_xy = np.array(end["anchor_xy"], float)
    times = np.array([(p["frame"] - end["frame"]) / fps for p in segment])
    uvs = np.array([[p["u"], p["v"]] for p in segment], float)
    duration = (end["frame"] - start["frame"]) / fps
    if duration <= 0:
        raise RuntimeError("invalid contact order")

    geometry = cm.geometry_from_dict(calib.get("court_geometry"))
    start_kind = start["kind"]
    if start_kind == "player":
        start_anchor_xy = np.array(start["anchor_xy"], float)
        start_prior_xyz = np.r_[
            start_anchor_xy, PLAYER_Z_PRIOR_M]
        start_sigma_xyz = np.array([
            PLAYER_XY_SIGMA_M, PLAYER_XY_SIGMA_M, PLAYER_Z_SIGMA_M])
    elif start_kind == "net":
        start_prior_xyz = pixel_intersection_with_x_plane(
            P_initial, start["ball_uv"], geometry["center_x_m"])
        start_prior_xyz[2] = geometry["net_height_m"]
        start_anchor_xy = start_prior_xyz[:2].copy()
        start_sigma_xyz = np.array([
            NET_X_SIGMA_M, NET_Y_SIGMA_M, NET_Z_SIGMA_M])
    else:
        raise RuntimeError(f"unsupported anchored start kind: {start_kind}")

    # Endpoint geometry gives a stable physical initial velocity estimate.
    vxy0 = (landing_xy - start_anchor_xy) / duration
    vz0 = (-start_prior_xyz[2] - 0.5 * G * duration ** 2) / duration
    x0 = np.r_[P_initial[:, 2], vxy0, vz0]
    net_world, net_image = calibration_net_points(calib)

    def residual(params):
        vertical = params[:3]
        velocity = params[3:]
        P = compose_projection(H, vertical)
        xyz = anchored_positions(landing_xy, velocity, times)
        reproj = (project(P, xyz) - uvs).ravel() / REPROJ_SIGMA_PX
        start_xyz = xyz[0]
        start_resid = (start_xyz - start_prior_xyz) / start_sigma_xyz
        net_resid = (project(P, net_world) - net_image).ravel() / NETTOP_SIGMA_PX
        return np.r_[reproj, start_resid, net_resid]

    fit = least_squares(residual, x0, loss="soft_l1", f_scale=1.0,
                        x_scale="jac", max_nfev=20000)
    vertical = fit.x[:3]
    velocity = fit.x[3:]
    P_fitted = compose_projection(H, vertical)
    xyz = anchored_positions(landing_xy, velocity, times)
    reproj = np.linalg.norm(project(P_fitted, xyz) - uvs, axis=1)
    net_errors = np.linalg.norm(project(P_fitted, net_world) - net_image, axis=1)

    # Fixed-P baseline over exactly the same interval.
    baseline_ransac_success = True
    try:
        baseline_theta, baseline_inliers = ransac_fit(
            P_initial, times, uvs)
    except RuntimeError:
        # The fixed-P baseline is diagnostic only. Sparse but anchored fits
        # should still be returned when RANSAC cannot form a 4-point consensus.
        baseline_ransac_success = False
        baseline_theta = fit_parabola(P_initial, times, uvs)
        baseline_inliers = np.ones(len(times), dtype=bool)
    baseline_xyz = pos_at(baseline_theta, times)
    baseline_resid = reproj_resid(P_initial, baseline_theta, times, uvs)

    return {
        "start": start, "end": end, "segment": segment, "times": times,
        "uvs": uvs, "landing_xy": landing_xy,
        "player_xy": start_anchor_xy,
        "start_anchor_xy": start_anchor_xy,
        "start_prior_xyz": start_prior_xyz,
        "start_kind": start_kind,
        "P": P_fitted, "vertical": vertical, "velocity": velocity,
        "xyz": xyz, "reproj": reproj, "net_errors": net_errors,
        "optimizer": fit, "baseline_theta": baseline_theta,
        "baseline_xyz": baseline_xyz, "baseline_resid": baseline_resid,
        "baseline_inliers": baseline_inliers,
        "baseline_ransac_success": baseline_ransac_success,
    }


def trajectory_metrics(result, geometry=None):
    geometry = cm.geometry_from_dict(geometry)
    xyz = result["xyz"]
    times = result["times"]
    velocity = result["velocity"]
    num_observations = len(result["segment"])
    start_error = float(np.linalg.norm(
        xyz[0, :2] - result["start_anchor_xy"]))
    rms = float(np.sqrt(np.mean(result["reproj"] ** 2)))
    baseline_mask = result["baseline_inliers"]
    baseline_rms = float(np.sqrt(
        np.mean(result["baseline_resid"][baseline_mask] ** 2)))

    # Dense samples include the true apex.
    dense_t = np.linspace(times[0], 0.0, 400)
    dense_xyz = anchored_positions(result["landing_xy"], velocity, dense_t)
    apex = float(dense_xyz[:, 2].max())
    horizontal_speed = float(np.hypot(velocity[0], velocity[1]))
    speed_at_landing = float(np.linalg.norm(velocity))
    net_height = None
    net_time = None
    if abs(velocity[0]) > 1e-8:
        net_time = float(
            (geometry["center_x_m"] - result["landing_xy"][0]) / velocity[0])
        if times[0] <= net_time <= 0:
            net_height = float(anchored_positions(
                result["landing_xy"], velocity, np.array([net_time]))[0, 2])

    warnings = []
    if num_observations < RECOMMENDED_ANCHORED_DETECTIONS:
        warnings.append(
            f"sparse fit uses only {num_observations} detections "
            f"(< {RECOMMENDED_ANCHORED_DETECTIONS})")
    if not result["baseline_ransac_success"]:
        warnings.append(
            "fixed-P baseline RANSAC had no 4-point consensus; used all points")
    if rms > 5:
        warnings.append(f"2D reprojection RMS is high ({rms:.1f}px > 5px)")
    if float(np.max(result["net_errors"])) > 10:
        warnings.append("net-top calibration residual exceeds 10px")
    if start_error > 1.5:
        warnings.append(
            f"{result['start_kind']} XY anchor error is high "
            f"({start_error:.2f}m)")
    if np.min(dense_xyz[:, 2]) < -0.05:
        warnings.append("trajectory goes below the floor")
    if net_height is None or net_height <= geometry["net_height_m"]:
        warnings.append(
            f"trajectory does not clear the {geometry['net_height_m']:.2f}m net")
    if not (2.0 <= apex <= 8.0):
        warnings.append(f"apex height is implausible ({apex:.2f}m)")
    if not (5.0 <= horizontal_speed <= 35.0):
        warnings.append(f"horizontal speed is implausible ({horizontal_speed:.1f}m/s)")

    return {
        "num_observations": num_observations,
        "fit_quality": "sparse"
        if num_observations < RECOMMENDED_ANCHORED_DETECTIONS else "standard",
        "baseline_ransac_success": result["baseline_ransac_success"],
        "reproj_rms_px": rms,
        "baseline_reproj_rms_px": baseline_rms,
        "start_kind": result["start_kind"],
        "start_anchor_xy_error_m": start_error,
        "serve_anchor_xy_error_m": start_error,
        "start_xyz_m": xyz[0].tolist(),
        "landing_xyz_m": xyz[-1].tolist(),
        "apex_m": apex,
        "horizontal_speed_mps": horizontal_speed,
        "landing_speed_mps": speed_at_landing,
        "net_height_m": net_height,
        "net_time_from_landing_s": net_time,
        "nettop_reproj_errors_px": result["net_errors"].tolist(),
        "confidence": "low" if warnings else "pass",
        "warnings": warnings,
        "dense_times": dense_t,
        "dense_xyz": dense_xyz,
    }


def save_anchored_outputs(result, metrics, output_prefix, clip=None,
                          geometry=None):
    geometry = cm.geometry_from_dict(geometry)
    out_json = output_prefix + ".json"
    out_png = output_prefix + ".png"
    out_video = output_prefix + "_overlay.mp4"
    payload = {
        "mode": "floor_anchored_joint_vertical_fit",
        "frame_range": [result["start"]["frame"], result["end"]["frame"]],
        "start_contact": result["start"],
        "end_contact": result["end"],
        "velocity_at_landing_mps": result["velocity"].tolist(),
        "fitted_vertical_projection_column": result["vertical"].tolist(),
        "projection_matrix": result["P"].tolist(),
        "court_geometry": geometry,
        "optimizer_success": bool(result["optimizer"].success),
        "optimizer_message": result["optimizer"].message,
        **{k: v for k, v in metrics.items()
           if k not in ("dense_times", "dense_xyz")},
    }
    out_json = ensure_parent(out_json)
    out_png = ensure_parent(out_png)
    out_video = ensure_parent(out_video)
    json.dump(payload, open(out_json, "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dense = metrics["dense_xyz"]
    fig, (top, side) = plt.subplots(1, 2, figsize=(14, 5))
    top.add_patch(plt.Rectangle(
        (0, 0), geometry["length_m"], geometry["width_m"], fill=False, ec="k"))
    top.plot(
        [geometry["center_x_m"], geometry["center_x_m"]],
        [0, geometry["width_m"]], "k--")
    top.plot(dense[:, 0], dense[:, 1], "b-", label="anchored fit")
    top.scatter(result["xyz"][:, 0], result["xyz"][:, 1], c="r", s=8)
    top.scatter(*result["landing_xy"], c="g", marker="x", s=90, label="floor anchor")
    top.scatter(*result["start_anchor_xy"], c="orange", marker="x", s=90,
                label=f"{result['start_kind']} start")
    top.set_aspect("equal")
    top.invert_yaxis()  # match the broadcast view: near camera is lower
    top.set_xlabel("X (m)"); top.set_ylabel("Y (m)"); top.legend()
    side.plot(dense[:, 0], dense[:, 2], "b-")
    side.scatter(result["xyz"][:, 0], result["xyz"][:, 2], c="r", s=8)
    side.axvline(geometry["center_x_m"], color="gray", ls=":")
    side.axhline(geometry["net_height_m"], color="gray", ls="--")
    side.axhline(0, color="k", lw=1)
    side.set_xlabel("X (m)"); side.set_ylabel("Z (m)")
    side.set_title(f"confidence={metrics['confidence']}, "
                   f"RMS={metrics['reproj_rms_px']:.1f}px")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    if clip:
        cap = cv2.VideoCapture(clip)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        by_frame = {p["frame"]: (p["u"], p["v"]) for p in result["segment"]}
        dense_uv = project(result["P"], metrics["dense_xyz"])
        frame_idx = 0
        start_frame, end_frame = payload["frame_range"]
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if start_frame <= frame_idx <= end_frame:
                for i in range(1, len(dense_uv)):
                    a, b = dense_uv[i - 1], dense_uv[i]
                    cv2.line(frame, tuple(np.round(a).astype(int)),
                             tuple(np.round(b).astype(int)), (255, 0, 0), 1)
                tau = (frame_idx - end_frame) / fps
                pred = anchored_positions(result["landing_xy"],
                                          result["velocity"], [tau])
                pred_uv = project(result["P"], pred)[0]
                cv2.circle(frame, tuple(np.round(pred_uv).astype(int)),
                           6, (255, 0, 0), 2)
                if frame_idx in by_frame:
                    detected = tuple(np.round(by_frame[frame_idx]).astype(int))
                    cv2.circle(frame, detected, 4, (0, 255, 255), -1)
            cv2.putText(frame, f"3D fit: {metrics['confidence'].upper()}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if metrics["warnings"] else (0, 200, 0), 2)
            writer.write(frame)
            frame_idx += 1
        cap.release()
        writer.release()
    return out_json, out_png, out_video if clip else None


def run_legacy(tracklet_path):
    _, P, _ = load_calib()
    data = json.load(open(tracklet_path))
    tr = data["tracklet"]
    t0 = tr[0]["t"]
    taus = np.array([p["t"] - t0 for p in tr])
    uvs = np.array([[p["u"], p["v"]] for p in tr])
    theta, inliers = ransac_fit(P, taus, uvs)
    residuals = reproj_resid(P, theta, taus, uvs)
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    print("=== legacy fixed-P fit ===")
    print(f"frames={len(tr)} inliers={int(inliers.sum())} RMS={rms:.2f}px")
    print(f"theta={np.round(theta, 3).tolist()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracklet", nargs="?",
                        default=str(SERVE_OUTPUT_DIR / "tracklet.json"))
    parser.add_argument("--contacts", help="classified contacts JSON",
                        default=str(SERVE_OUTPUT_DIR / "contacts.json"))
    parser.add_argument("--clip", help="source video for overlay")
    parser.add_argument("--calibration", default=str(CALIBRATION_JSON))
    parser.add_argument("--output-prefix",
                        default=str(SERVE_OUTPUT_DIR / "trajectory_3d"))
    args = parser.parse_args()

    if not args.contacts:
        run_legacy(args.tracklet)
        return

    calib, P_initial, H = load_calib(args.calibration)
    tracklet = json.load(open(args.tracklet))
    contacts = json.load(open(args.contacts))
    result = anchored_fit(calib, P_initial, H, tracklet, contacts)
    geometry = calib.get("court_geometry")
    metrics = trajectory_metrics(result, geometry)
    paths = save_anchored_outputs(
        result, metrics, args.output_prefix, args.clip, geometry)

    print("\n=== anchored 3D trajectory fit ===")
    print(f"flight: f{result['start']['frame']} -> f{result['end']['frame']}")
    print(f"reprojection RMS: {metrics['reproj_rms_px']:.2f}px "
          f"(fixed-P baseline {metrics['baseline_reproj_rms_px']:.2f}px)")
    print(f"start XYZ: {np.round(metrics['start_xyz_m'], 3).tolist()}  "
          f"serve XY error: {metrics['serve_anchor_xy_error_m']:.2f}m")
    print(f"landing XYZ: {np.round(metrics['landing_xyz_m'], 3).tolist()}")
    print(f"apex: {metrics['apex_m']:.2f}m  "
          f"horizontal speed: {metrics['horizontal_speed_mps']:.2f}m/s")
    print(f"net height: {metrics['net_height_m']}")
    print(f"net-top residuals: "
          f"{np.round(metrics['nettop_reproj_errors_px'], 2).tolist()}px")
    print(f"confidence: {metrics['confidence'].upper()}")
    for warning in metrics["warnings"]:
        print(f"  WARNING: {warning}")
    print("saved:", ", ".join(str(p) for p in paths if p))


if __name__ == "__main__":
    main()

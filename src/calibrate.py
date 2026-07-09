"""Fixed-camera calibration: pick court landmarks -> full projection matrix P.

The normalized DLT uses 10 court-ground points and two vertical net-top pairs.
Each pair contains a doubles-sideline ground contact at the net plus its
net-top intersection.  Both points share the fitted net-line X and that Y,
with Z fixed to 0 and 1.55 m respectively.

Usage:
  python calibrate.py --edit --video match.mp4 --output calib.json
  python calibrate.py --repick --video match.mp4 --output calib.json
  python calibrate.py --solve --frame calib.png --output calib.json

Video input first opens a seekable frame selector unless --frame-index or
--time is supplied. The editor then shows the full court template at once.
Drag any numbered point,
press S/Enter or "Save & Solve" to accept, R to reset, D for the automatic
template, and Esc to cancel. Calibration JSON is always written. Validation
overlays are written only when --overlay-dir is supplied.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import court_model as cm
from calibration.video import (parse_time_seconds, read_video_frame,
                               select_video_frame)
from paths import ensure_parent

FRAME_PATH = None
CALIB_PATH = None
CALIBRATION_DATA_DIR = None

DEFAULT_GEOMETRY_PRIOR_SIGMAS = {
    # Deliberately loose.  These are soft priors, not hard court dimensions.
    "length_m": 1.5,
    "width_m": 0.9,
    "center_x_m": 0.75,
    "short_service_distance_m": 0.6,
    "line_order_m": 0.15,
}
GROUND_REPROJ_SIGMA_PX = 2.5


# ----------------------------------------------------------------------------
# Interactive template editor
# ----------------------------------------------------------------------------
GROUND_SEGMENTS = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # boundary
    (4, 5),                            # center line
    (6, 7), (8, 9),                   # short service lines
]
NET_SEGMENTS = [
    (10, 12),  # far post: ground -> net top
    (11, 13),  # near post: ground -> net top
    (12, 13),  # top line between posts
]


def automatic_template(image_size):
    """Return a usable perspective court template for a new image.

    Tuned for a behind-baseline camera angle: the near baseline is at the
    bottom of the frame, wider; the far baseline is at the top, narrower.
    Users refine by dragging the four corners.
    """
    width, height = image_size
    # Bilinear corner order. Coordinates are normalized so the template stays
    # centered and usable for different video resolutions.
    #   [0] sx=0,sy=0  -> bottom-left   (X=0,   Y=0)
    #   [1] sx=1,sy=0  -> top-left      (X=LEN, Y=0)
    #   [2] sx=1,sy=1  -> top-right     (X=LEN, Y=WIDTH)
    #   [3] sx=0,sy=1  -> bottom-right  (X=0,   Y=WIDTH)
    corners = np.array([
        [0.328 * width, 0.879 * height],   # bottom-left
        [0.401 * width, 0.315 * height],   # top-left
        [0.599 * width, 0.315 * height],   # top-right
        [0.672 * width, 0.879 * height],   # bottom-right
    ], dtype=float)

    def bilinear(X, Y):
        sx, sy = X / cm.COURT_LENGTH, Y / cm.COURT_WIDTH
        top = (1 - sx) * corners[0] + sx * corners[1]
        bottom = (1 - sx) * corners[3] + sx * corners[2]
        return (1 - sy) * top + sy * bottom

    points = [bilinear(*world[:2]) for _, world in cm.GROUND_LANDMARKS]
    post_ground = [
        bilinear(cm.COURT_LENGTH / 2, 0.0),
        bilinear(cm.COURT_LENGTH / 2, cm.COURT_WIDTH),
    ]
    net_rise = np.array([0.0, -0.12 * height])
    net_top = [post_ground[0] + net_rise, post_ground[1] + net_rise]
    points.extend(post_ground + net_top)
    return np.asarray(points, dtype=float)


def _geometry_theta(geometry):
    g = cm.geometry_from_dict(geometry)
    return np.array([
        g["length_m"],
        g["width_m"],
        g["center_x_m"],
        g["short_service_left_x_m"],
        g["short_service_right_x_m"],
    ], dtype=np.float64)


def _geometry_from_theta(theta):
    length, width, center, ssl, ssr = map(float, theta)
    return {
        "length_m": length,
        "width_m": width,
        "center_x_m": center,
        "short_service_left_x_m": ssl,
        "short_service_right_x_m": ssr,
        "net_height_m": cm.NET_HEIGHT,
    }


def _positive_violation(value):
    return max(0.0, -float(value))


def geometry_prior_residuals(geometry, sigmas=None):
    """Soft-prior residuals for a fitted court geometry."""
    sigmas = {**DEFAULT_GEOMETRY_PRIOR_SIGMAS, **(sigmas or {})}
    g = cm.geometry_from_dict(geometry)
    length = g["length_m"]
    width = g["width_m"]
    center = g["center_x_m"]
    ssl = g["short_service_left_x_m"]
    ssr = g["short_service_right_x_m"]

    residuals = [
        (length - cm.COURT_LENGTH) / sigmas["length_m"],
        (width - cm.COURT_WIDTH) / sigmas["width_m"],
        (center - 0.5 * length) / sigmas["center_x_m"],
        ((center - ssl) - cm.SHORT_SERVICE_DISTANCE) /
        sigmas["short_service_distance_m"],
        ((ssr - center) - cm.SHORT_SERVICE_DISTANCE) /
        sigmas["short_service_distance_m"],
    ]

    # Keep a physically ordered template without making exact dimensions hard.
    order_sigma = sigmas["line_order_m"]
    residuals.extend([
        _positive_violation(length - 1.0) / order_sigma,
        _positive_violation(width - 1.0) / order_sigma,
        _positive_violation(center - 0.5) / order_sigma,
        _positive_violation(ssl - 0.25) / order_sigma,
        _positive_violation(ssr - ssl - 0.5) / order_sigma,
        _positive_violation(length - ssr - 0.25) / order_sigma,
    ])
    return np.asarray(residuals, dtype=np.float64)


def fit_court_geometry(image_points, prior_sigmas=None,
                       ground_sigma_px=GROUND_REPROJ_SIGMA_PX):
    """Fit a slightly non-regulation ground template from clicked lines.

    The image points stay fixed.  The court is represented by five parameters:
    length, width, center-line X, and the two short-service-line X positions.  A
    homography is refit for every candidate geometry; loose priors prevent the
    single-view problem from degenerating into an arbitrary planar warp.
    """
    points = np.asarray(image_points, dtype=np.float64)
    n = len(cm.GROUND_LANDMARKS)
    image_ground = points[:n]

    def residual(theta):
        geometry = _geometry_from_theta(theta)
        if not np.all(np.isfinite(theta)):
            return np.ones(2 * n + 11, dtype=np.float64) * 1e6
        world_xy = np.array(
            [w[:2] for _, w in cm.ground_landmarks(geometry)],
            dtype=np.float64)
        H = compute_homography(points, geometry)
        if H is None or not np.all(np.isfinite(H)):
            return np.ones(2 * n + 11, dtype=np.float64) * 1e6
        projected = project_homography(H, world_xy)
        reproj = ((projected - image_ground) / ground_sigma_px).ravel()
        priors = geometry_prior_residuals(geometry, prior_sigmas)
        return np.r_[reproj, priors]

    x0 = _geometry_theta(cm.default_geometry())
    # Wide absolute bounds are only guard rails; regulation dimensions are soft
    # priors through geometry_prior_residuals().
    lower = np.array([12.0, 6.0, 1.0, 0.25, 1.0])
    upper = np.array([24.0, 13.0, 23.0, 22.0, 23.5])
    fit = least_squares(
        residual, x0, bounds=(lower, upper), loss="soft_l1",
        f_scale=1.0, max_nfev=300)
    geometry = _geometry_from_theta(fit.x)
    return geometry, fit


def project_homography(H, world_xy):
    xy = np.atleast_2d(np.asarray(world_xy, dtype=np.float64))
    homogeneous = np.hstack([xy, np.ones((len(xy), 1))])
    projected = (np.asarray(H, dtype=np.float64) @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


def image_to_ground(H, image_uv):
    return project_homography(np.linalg.inv(H), image_uv)


def calibration_world_points(image_points, H, geometry=None):
    """Build 3D controls, deriving each post Y from its ground click.

    The post is constrained to the fitted center-line extension. Its Y remains
    measured from the ground homography, avoiding an assumed post offset.
    """
    points = np.asarray(image_points, dtype=np.float64)
    geometry = cm.geometry_from_dict(geometry)
    n_ground = len(cm.GROUND_LANDMARKS)
    n_posts = len(cm.POST_GROUND_LANDMARKS)
    base_uv = points[n_ground:n_ground + n_posts]
    base_xy = image_to_ground(H, base_uv)
    base_xy[:, 0] = geometry["center_x_m"]

    ground_world = [world for _, world in cm.ground_landmarks(geometry)]
    bases = [(float(x), float(y), 0.0) for x, y in base_xy]
    tops = [(float(x), float(y), geometry["net_height_m"]) for x, y in base_xy]
    return np.asarray(ground_world + bases + tops, dtype=np.float64)


def valid_saved_points(saved, expected_count):
    """Load schema 3 points or seed the editor from an older calibration."""
    points = np.asarray(saved.get("image_points", []), dtype=float)
    current_names = [name for name, _ in cm.ALL_LANDMARKS]
    is_current = saved.get("schema_version") == 3 and \
        saved.get("landmark_names") == current_names
    if is_current and points.shape == (expected_count, 2) and \
            np.all(np.isfinite(points)):
        return points

    legacy_count = len(cm.GROUND_LANDMARKS) + len(cm.NET_TOP_LANDMARKS)
    if points.shape not in ((legacy_count, 2), (expected_count, 2)) or \
            not np.all(np.isfinite(points)):
        return None

    # Preserve the old top clicks. Schema 2 ordered them at 10:12 before the
    # incorrect net-bottom controls; legacy schema had exactly the same prefix.
    old_top = points[len(cm.GROUND_LANDMARKS):
                     len(cm.GROUND_LANDMARKS) + len(cm.NET_TOP_LANDMARKS)]

    # Seed post contacts at doubles sidelines. These are editor starting
    # positions, not observations; check them manually.
    h = np.asarray(saved.get("H", []), dtype=float)
    if h.shape == (3, 3) and np.all(np.isfinite(h)):
        net_x = cm.COURT_LENGTH / 2.0
        post_ground = project_homography(
            h, [(net_x, 0.0),
                (net_x, cm.COURT_WIDTH)])
    else:
        post_ground = np.asarray([points[4], points[5]], dtype=float)
    return np.vstack([points[:len(cm.GROUND_LANDMARKS)],
                      post_ground, old_top])


def validate_calibration_points(image_points, image_size, flexible_court=True,
                                prior_sigmas=None,
                                ground_sigma_px=GROUND_REPROJ_SIGMA_PX):
    """Validate editor points and return the current calibration solution."""
    width, height = image_size
    points = np.asarray(image_points, dtype=np.float64)
    expected = len(cm.ALL_LANDMARKS)
    if points.shape != (expected, 2):
        return False, f"expected {expected} points, got {points.shape}", None
    if not np.all(np.isfinite(points)):
        return False, "one or more points are not finite", None
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or \
            np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        return False, "all points must remain inside the image", None

    n_court_ground = len(cm.GROUND_LANDMARKS)
    ground_distances = np.linalg.norm(
        points[:n_court_ground, None] -
        points[None, :n_court_ground], axis=2)
    ground_distances += np.eye(n_court_ground) * 1e9
    if float(ground_distances.min()) < 6.0:
        return False, "two court-ground controls overlap (minimum 6 px)", None

    # A regulation post may be only 0.5 m outside the sideline and can project
    # very close to the center-line endpoint, especially on the far side.
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    distances += np.eye(len(points)) * 1e9
    if float(distances.min()) < 0.5:
        return False, "two calibration controls are indistinguishable", None

    outer = points[[0, 1, 2, 3]].astype(np.float32)
    if abs(float(cv2.contourArea(outer))) < width * height * 0.002:
        return False, "outer court quadrilateral is degenerate", None

    try:
        geometry_fit = None
        geometry = cm.default_geometry()
        if flexible_court:
            geometry, geometry_fit = fit_court_geometry(
                points, prior_sigmas, ground_sigma_px)
        H = compute_homography(points, geometry)
        world_all = calibration_world_points(points, H, geometry)
        P = compute_P_dlt(world_all, points)
        if H is None or not np.all(np.isfinite(H)) or \
                np.linalg.matrix_rank(H) < 3 or np.linalg.cond(H) > 1e12:
            return False, "ground homography is degenerate", None
        if not np.all(np.isfinite(P)) or np.linalg.matrix_rank(P) < 3:
            return False, "3D projection matrix is degenerate", None

        n_ground = len(cm.GROUND_LANDMARKS)
        ground_world = np.asarray(
            [world[:2] for _, world in cm.ground_landmarks(geometry)])
        ground_h = np.hstack(
            [ground_world, np.ones((len(ground_world), 1))])
        ground_raw = (H @ ground_h.T).T
        if np.any(np.abs(ground_raw[:, 2]) < 1e-9):
            return False, "ground projection reaches infinity", None
        ground_projection = ground_raw[:, :2] / ground_raw[:, 2:3]
        projection = project(P, world_all)
        if not np.all(np.isfinite(projection)):
            return False, "3D projection reaches infinity", None

        ground_errors = np.linalg.norm(
            ground_projection - points[:n_ground], axis=1)
        all_errors = np.linalg.norm(projection - points, axis=1)
        post_end = n_ground + len(cm.POST_GROUND_LANDMARKS)
        post_ground_errors = all_errors[n_ground:post_end]
        net_top_errors = all_errors[post_end:]
        post_ys = world_all[n_ground:post_end, 1]
        # Posts sit on the doubles sidelines; allow small numerical drift.
        margin = 0.5
        if not (-margin <= post_ys[0] <= geometry["width_m"] + margin
                and -margin <= post_ys[1] <= geometry["width_m"] + margin
                and post_ys[0] < post_ys[1]):
            return False, (
                "net-top points out of expected range "
                f"(derived Y={post_ys.round(2).tolist()}, "
                f"court width={geometry['width_m']:.2f}m)"), None
        result = {
            "H": H,
            "P": P,
            "court_geometry": geometry,
            "court_geometry_fit": geometry_fit,
            "world_points": world_all,
            "post_ys": post_ys,
            "projection": projection,
            "all_errors": all_errors,
            "ground_rms": float(np.sqrt(np.mean(ground_errors ** 2))),
            "ground_max": float(ground_errors.max()),
            "post_ground_rms": float(
                np.sqrt(np.mean(post_ground_errors ** 2))),
            "net_top_rms": float(np.sqrt(np.mean(net_top_errors ** 2))),
        }
        return True, "ready to save", result
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return False, f"cannot solve calibration: {exc}", None


class CourtTemplateEditor:
    """Matplotlib editor for dragging named calibration landmarks."""

    PICK_RADIUS_PX = 16

    def __init__(self, frame, points, auto_points, flexible_court=True,
                 prior_sigmas=None, ground_sigma_px=GROUND_REPROJ_SIGMA_PX):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.plt = plt
        self.frame = frame
        self.points = np.asarray(points, dtype=float).copy()
        self.opening_points = self.points.copy()
        self.auto_points = np.asarray(auto_points, dtype=float).copy()
        self.flexible_court = flexible_court
        self.prior_sigmas = prior_sigmas
        self.ground_sigma_px = ground_sigma_px
        self.names = [name for name, _ in cm.ALL_LANDMARKS]
        self.worlds = [world for _, world in cm.ALL_LANDMARKS]
        self.selected = None
        self.hovered = None
        self.accepted = False
        self.dragging = False
        self.valid = False
        self.validation_message = ""
        self.solution = None

        # Keep the initial window within a typical 1280x720 desktop. The image
        # gets a small data-space margin so edge controls and labels are never
        # clipped by the axes.
        self.fig = plt.figure(figsize=(11.8, 6.6))
        self.ax = self.fig.add_axes([0.015, 0.15, 0.79, 0.80])
        self.ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.reset_view()
        self.ax.set_axis_off()

        self.ground_lines = [
            self.ax.plot([], [], color="#00e5ff", linewidth=1.0,
                         alpha=0.55)[0]
            for _ in GROUND_SEGMENTS
        ]
        self.net_lines = [
            self.ax.plot([], [], color="#ff4fd8", linewidth=1.1,
                         alpha=0.60)[0]
            for _ in NET_SEGMENTS
        ]
        self.fitted_lines = [
            self.ax.plot([], [], color="#49ff70", linewidth=0.8,
                         alpha=0.45)[0]
            for _ in cm.court_wireframe_segments()
        ]
        self.error_lines = [
            self.ax.plot([], [], color="#ffe44d", linewidth=0.7,
                         alpha=0.50)[0]
            for _ in self.names
        ]
        self.reprojection_marks = [
            self.ax.plot([], [], marker="x", linestyle="None", color="white",
                         markersize=4.5, markeredgewidth=0.8,
                         alpha=0.65, zorder=4)[0]
            for _ in self.names
        ]
        self.point_marks = []
        for index in range(len(self.names)):
            if index < len(cm.GROUND_LANDMARKS):
                marker = "o"
            elif index < len(cm.GROUND_LANDMARKS) + \
                    len(cm.POST_GROUND_LANDMARKS):
                marker = "s"
            else:
                marker = "^"
            self.point_marks.append(self.ax.plot(
                [], [], marker=marker, linestyle="None", color="#00e5ff",
                markeredgecolor="black", markeredgewidth=0.5,
                markersize=4, alpha=0.68, zorder=5)[0])
        self.labels = []
        for index, point in enumerate(self.points):
            label = self.ax.annotate(
                str(index + 1), point, xytext=(4, -4),
                textcoords="offset points",
                color="white", fontsize=7, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.08", "fc": "black",
                      "ec": "none", "alpha": 0.50},
                zorder=6)
            self.labels.append(label)

        self.info = self.fig.text(
            0.815, 0.92,
            "Drag any point\n\n"
            "1-10 ground (circles)\n"
            "11-12 post ground (squares)\n"
            "13-14 post/net top (triangles)\n"
            "Each square/triangle pair\n"
            "must be on the same post.\n\n"
            "Wheel / toolbar: zoom\n"
            "S / Enter: save\n"
            "R: reset points\n"
            "D: default template\n"
            "F / Home: full image\n"
            "Esc: cancel",
            va="top", fontsize=8, family="monospace")
        self.status = self.fig.text(
            0.815, 0.47, "", va="top", fontsize=8.5,
            family="monospace", color="#202020")

        button_specs = [
            ("Save & Solve", [0.18, 0.035, 0.15, 0.055], self.accept),
            ("Reset", [0.36, 0.035, 0.11, 0.055], self.reset),
            ("Default", [0.50, 0.035, 0.15, 0.055],
             self.use_auto_template),
            ("Cancel", [0.68, 0.035, 0.10, 0.055], self.cancel),
        ]
        self.buttons = []
        for text, rect, callback in button_specs:
            button = Button(self.fig.add_axes(rect), text)
            button.on_clicked(callback)
            self.buttons.append(button)

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.recalculate()
        self.redraw()

    @staticmethod
    def error_color(error):
        if error <= 3.0:
            return "#49ff70"
        if error <= 8.0:
            return "#ffe44d"
        return "#ff4b4b"

    def toolbar_busy(self):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        return bool(toolbar and getattr(toolbar, "mode", ""))

    def nearest_point(self, event):
        if event.x is None or event.y is None:
            return None
        display = self.ax.transData.transform(self.points)
        distances = np.linalg.norm(
            display - np.array([event.x, event.y]), axis=1)
        index = int(np.argmin(distances))
        return index if distances[index] <= self.PICK_RADIUS_PX else None

    def redraw(self):
        for line, (a, b) in zip(self.ground_lines, GROUND_SEGMENTS):
            line.set_data(
                [self.points[a, 0], self.points[b, 0]],
                [self.points[a, 1], self.points[b, 1]])
        for line, (a, b) in zip(self.net_lines, NET_SEGMENTS):
            line.set_data(
                [self.points[a, 0], self.points[b, 0]],
                [self.points[a, 1], self.points[b, 1]])
        for index, (mark, label, point) in enumerate(zip(
                self.point_marks, self.labels, self.points)):
            mark.set_data([point[0]], [point[1]])
            highlighted = index in (self.selected, self.hovered)
            mark.set_markersize(7 if highlighted else 4)
            mark.set_markeredgewidth(1.0 if highlighted else 0.5)
            label.xy = point
        active = self.selected if self.selected is not None else self.hovered
        if active is not None:
            x, y = self.points[active]
            self.status.set_text(
                f"Point {active + 1}\n"
                f"{self.names[active]}\n"
                f"pixel=({x:.1f}, {y:.1f})\n"
                f"world={self.worlds[active]}")
            self.status.set_color("#202020")
        elif self.valid:
            self.status.set_text(
                "VALID\n"
                f"ground RMS  {self.solution['ground_rms']:.2f}px\n"
                f"ground max  {self.solution['ground_max']:.2f}px\n"
                f"post base RMS "
                f"{self.solution['post_ground_rms']:.2f}px\n"
                f"net-top RMS {self.solution['net_top_rms']:.2f}px")
            self.status.set_color("#087a28")
        else:
            self.status.set_text(
                "INVALID\n" + self.validation_message)
            self.status.set_color("#b00020")
        self.ax.set_title(
            "Court calibration template - drag points onto matching landmarks",
            fontsize=13)
        self.fig.canvas.draw_idle()

    def recalculate(self):
        self.valid, self.validation_message, self.solution = \
            validate_calibration_points(
                self.points, (self.frame.shape[1], self.frame.shape[0]),
                flexible_court=self.flexible_court,
                prior_sigmas=self.prior_sigmas,
                ground_sigma_px=self.ground_sigma_px)
        if not self.valid:
            for mark in self.point_marks:
                mark.set_color("#ff4b4b")
            for artist in self.error_lines + self.reprojection_marks + \
                    self.fitted_lines:
                artist.set_data([], [])
            return

        projected = self.solution["projection"]
        errors = self.solution["all_errors"]
        self.worlds = self.solution["world_points"].tolist()
        for index, (mark, error_line, reprojection) in enumerate(zip(
                self.point_marks, self.error_lines,
                self.reprojection_marks)):
            color = self.error_color(float(errors[index]))
            mark.set_color(color)
            error_line.set_color(color)
            error_line.set_data(
                [self.points[index, 0], projected[index, 0]],
                [self.points[index, 1], projected[index, 1]])
            reprojection.set_data(
                [projected[index, 0]], [projected[index, 1]])
        for line, segment in zip(
                self.fitted_lines,
                cm.court_wireframe_segments(
                    self.solution["post_ys"],
                    self.solution["court_geometry"])):
            fitted = project(self.solution["P"], segment)
            line.set_data(fitted[:, 0], fitted[:, 1])

    def on_press(self, event):
        if event.button != 1 or event.inaxes != self.ax or \
                event.xdata is None or self.toolbar_busy():
            return
        self.selected = self.nearest_point(event)
        if self.selected is not None:
            self.dragging = True
            self.points[self.selected] = [event.xdata, event.ydata]
        self.redraw()

    def on_motion(self, event):
        if self.toolbar_busy():
            return
        if not self.dragging:
            hovered = self.nearest_point(event) \
                if event.inaxes == self.ax else None
            if hovered != self.hovered:
                self.hovered = hovered
                self.redraw()
            return
        if self.selected is None or event.inaxes != self.ax or \
                event.xdata is None:
            return
        self.points[self.selected] = [event.xdata, event.ydata]
        self.redraw()

    def on_release(self, _event):
        if self.dragging:
            self.recalculate()
        self.dragging = False
        self.selected = None
        self.redraw()

    def on_scroll(self, event):
        if event.inaxes != self.ax or event.xdata is None or \
                event.ydata is None:
            return
        scale = 0.78 if event.button == "up" else 1.28
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        new_width = (xmax - xmin) * scale
        new_height = (ymax - ymin) * scale
        rel_x = (event.xdata - xmin) / (xmax - xmin)
        rel_y = (event.ydata - ymin) / (ymax - ymin)
        self.ax.set_xlim(
            event.xdata - rel_x * new_width,
            event.xdata + (1 - rel_x) * new_width)
        self.ax.set_ylim(
            event.ydata - rel_y * new_height,
            event.ydata + (1 - rel_y) * new_height)
        self.fig.canvas.draw_idle()

    def reset_view(self):
        height, width = self.frame.shape[:2]
        margin_x = width * 0.015
        margin_y = height * 0.015
        self.ax.set_xlim(-margin_x, width + margin_x)
        self.ax.set_ylim(height + margin_y, -margin_y)

    def on_key(self, event):
        key = (event.key or "").lower()
        if key in ("s", "enter", "return"):
            self.accept()
        elif key == "r":
            self.reset()
        elif key in ("d", "a"):
            self.use_auto_template()
        elif key in ("f", "home"):
            self.reset_view()
            self.fig.canvas.draw_idle()
        elif key == "escape":
            self.cancel()

    def accept(self, _event=None):
        self.recalculate()
        self.selected = None
        self.hovered = None
        self.redraw()
        if not self.valid:
            return
        self.accepted = True
        self.plt.close(self.fig)

    def reset(self, _event=None):
        self.points = self.opening_points.copy()
        self.selected = None
        self.hovered = None
        self.recalculate()
        self.redraw()

    def use_auto_template(self, _event=None):
        self.points = self.auto_points.copy()
        self.selected = None
        self.hovered = None
        self.recalculate()
        self.redraw()

    def cancel(self, _event=None):
        self.accepted = False
        self.plt.close(self.fig)

    def on_close(self, _event):
        if not self.accepted:
            self.accepted = False

    def show(self):
        self.plt.show()
        if not self.accepted:
            raise SystemExit("Calibration edit cancelled; saved points unchanged.")
        return self.points.tolist()


def edit_points(frame, initial_points, auto_points, flexible_court=True,
                prior_sigmas=None, ground_sigma_px=GROUND_REPROJ_SIGMA_PX):
    return CourtTemplateEditor(
        frame, initial_points, auto_points, flexible_court,
        prior_sigmas, ground_sigma_px).show()


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def compute_homography(image_points, geometry=None):
    """Ground homography world (X,Y) -> pixel, from the Z=0 landmarks only.
    Used for an independent check of the planar fit / click quality."""
    n = len(cm.GROUND_LANDMARKS)
    world_xy = np.array(
        [w[:2] for _, w in cm.ground_landmarks(geometry)], dtype=np.float64)
    img_xy = np.array(image_points[:n], dtype=np.float64)
    H, _ = cv2.findHomography(world_xy, img_xy, method=0)
    return H


def _normalize_2d(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return T


def _normalize_3d(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(3) / d
    U = np.array([
        [s, 0, 0, -s * c[0]],
        [0, s, 0, -s * c[1]],
        [0, 0, s, -s * c[2]],
        [0, 0, 0, 1],
    ])
    return U


def compute_P_dlt(world_pts, img_pts):
    """Normalized DLT for the 3x4 projection matrix from non-coplanar points."""
    world = np.asarray(world_pts, dtype=np.float64)
    img = np.asarray(img_pts, dtype=np.float64)
    T = _normalize_2d(img)
    U = _normalize_3d(world)

    img_h = np.hstack([img, np.ones((len(img), 1))])
    img_n = (T @ img_h.T).T
    world_h = np.hstack([world, np.ones((len(world), 1))])
    world_n = (U @ world_h.T).T

    A = []
    for (X, Y, Z, _), (u, v, w) in zip(world_n, img_n):
        A.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        A.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    P_n = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(T) @ P_n @ U          # denormalize
    return P / P[2, 3]                       # fix scale (P34 = 1)


def rq3(M):
    """RQ decomposition of a 3x3 matrix -> (R upper-triangular, Q orthogonal),
    with positive diagonal on R. Diagnostic only."""
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float)
    Mt = P @ M
    Q, R = np.linalg.qr(Mt.T)
    R = P @ R.T @ P
    Q = P @ Q.T
    D = np.diag(np.sign(np.diag(R)) + (np.diag(R) == 0))
    R = R @ D
    Q = D @ Q
    return R, Q


def decompose_P(P):
    """Return K, R, camera-center C from P (diagnostic / sanity check)."""
    K, R = rq3(P[:, :3])
    K = K / K[2, 2]
    _, _, Vt = np.linalg.svd(P)
    C = Vt[-1]
    C = C[:3] / C[3]
    return K, R, C


def project(P, pts3d):
    pts = np.asarray(pts3d, dtype=np.float64)
    homo = np.hstack([pts, np.ones((len(pts), 1))])
    proj = (P @ homo.T).T
    return proj[:, :2] / proj[:, 2:3]


# ----------------------------------------------------------------------------
# Validation overlays
# ----------------------------------------------------------------------------
def overlay_ground(frame, H, image_points, geometry=None):
    img = frame.copy()
    n = len(cm.GROUND_LANDMARKS)
    world_xy = np.array(
        [w[:2] for _, w in cm.ground_landmarks(geometry)], dtype=np.float64)
    homo = np.hstack([world_xy, np.ones((n, 1))])
    proj = (H @ homo.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    clicked = np.array(image_points[:n])
    errs = np.linalg.norm(proj - clicked, axis=1)
    for (px, py), (cx_, cy_) in zip(proj, clicked):
        cv2.circle(img, (int(cx_), int(cy_)), 5, (0, 255, 255), 1)
        cv2.drawMarker(img, (int(px), int(py)), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
    rms = float(np.sqrt(np.mean(errs ** 2)))
    cv2.putText(img, f"ground reproj RMS={rms:.2f}px max={errs.max():.2f}px",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if CALIBRATION_DATA_DIR is not None:
        output = ensure_parent(CALIBRATION_DATA_DIR / "overlay_ground.png")
        cv2.imwrite(str(output), img)
    return rms, float(errs.max()), errs


def overlay_3d(frame, P, image_points, world_all, post_ys, geometry=None):
    img = frame.copy()
    for p0, p1 in cm.court_wireframe_segments(post_ys, geometry):
        a = project(P, [p0])[0]
        b = project(P, [p1])[0]
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 0), 2)
    # All calibration points reprojected via P; off-ground errors highlighted.
    proj = project(P, world_all)
    clicked = np.array(image_points)
    errs = np.linalg.norm(proj - clicked, axis=1)
    n_ground = len(cm.GROUND_LANDMARKS)
    for i, ((px, py), (cx_, cy_)) in enumerate(zip(proj, clicked)):
        col = (255, 0, 255) if i >= n_ground else (0, 255, 255)
        cv2.circle(img, (int(cx_), int(cy_)), 6, col, 2)
        cv2.drawMarker(img, (int(px), int(py)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    post_end = n_ground + len(cm.POST_GROUND_LANDMARKS)
    post_ground_errs = errs[n_ground:post_end]
    net_top_errs = errs[post_end:]
    net_top_rms = float(np.sqrt(np.mean(net_top_errs ** 2)))
    post_ground_rms = float(np.sqrt(np.mean(post_ground_errs ** 2)))
    all_rms = float(np.sqrt(np.mean(errs ** 2)))
    cv2.putText(
        img,
        f"post-ground RMS={post_ground_rms:.2f}px "
        f"net-top RMS={net_top_rms:.2f}px "
        f"all-pts RMS={all_rms:.2f}px",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if CALIBRATION_DATA_DIR is not None:
        output = ensure_parent(CALIBRATION_DATA_DIR / "overlay_3d.png")
        cv2.imwrite(str(output), img)
    return net_top_rms, post_ground_rms, all_rms, errs


# ----------------------------------------------------------------------------
def atomic_write_json(path, payload):
    """Write JSON beside its destination, then atomically replace it."""
    destination = Path(path)
    ensure_parent(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    global FRAME_PATH, CALIB_PATH, CALIBRATION_DATA_DIR

    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--edit", action="store_true",
        help="edit saved points, or an automatic template if none exist")
    mode.add_argument(
        "--repick", action="store_true",
        help="start the draggable editor from a fresh automatic template")
    mode.add_argument(
        "--solve", action="store_true",
        help="skip the editor and solve from saved image_points")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--frame",
        help="calibration frame image path")
    source.add_argument(
        "--video",
        help="source video; opens a frame selector unless a position is given")
    position = ap.add_mutually_exclusive_group()
    position.add_argument(
        "--frame-index", type=int,
        help="zero-based video frame to use without opening the selector")
    position.add_argument(
        "--time",
        help="video time as seconds, MM:SS, or HH:MM:SS")
    ap.add_argument(
        "--snapshot",
        help="path for the selected video frame PNG")
    ap.add_argument(
        "--selector-width", type=int, default=1280,
        help="initial video selector window width")
    ap.add_argument(
        "--selector-height", type=int, default=800,
        help="initial video selector window height")
    ap.add_argument(
        "--output", required=True,
        help="calibration JSON output path")
    ap.add_argument(
        "--overlay-dir",
        help="write overlay_ground.png and overlay_3d.png to this directory")
    ap.add_argument(
        "--fixed-court", action="store_true",
        help="use regulation 18x9m ground geometry instead of loose geometry fit")
    ap.add_argument(
        "--ground-sigma-px", type=float, default=GROUND_REPROJ_SIGMA_PX,
        help="pixel sigma for flexible court ground reprojection residuals")
    ap.add_argument(
        "--length-sigma-m", type=float,
        default=DEFAULT_GEOMETRY_PRIOR_SIGMAS["length_m"],
        help="soft prior sigma for total court length")
    ap.add_argument(
        "--width-sigma-m", type=float,
        default=DEFAULT_GEOMETRY_PRIOR_SIGMAS["width_m"],
        help="soft prior sigma for court width")
    ap.add_argument(
        "--line-sigma-m", type=float,
        default=DEFAULT_GEOMETRY_PRIOR_SIGMAS["center_x_m"],
        help="soft prior sigma for center/short service line placement")
    args = ap.parse_args()

    CALIB_PATH = args.output
    CALIBRATION_DATA_DIR = \
        Path(args.overlay_dir) if args.overlay_dir else None
    if not args.video and (
            args.frame_index is not None or args.time is not None or
            args.snapshot is not None):
        ap.error("--frame-index, --time, and --snapshot require --video")
    if args.frame_index is not None and args.frame_index < 0:
        ap.error("--frame-index cannot be negative")
    try:
        time_s = parse_time_seconds(args.time) if args.time is not None else None
    except ValueError as exc:
        ap.error(str(exc))

    saved = {}
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH, encoding="utf-8") as stream:
            saved = json.load(stream)

    source_metadata = None
    if args.video:
        selected_index = args.frame_index
        saved_source = saved.get("source", {})
        saved_video = saved_source.get("video_path")
        same_saved_video = bool(saved_video) and \
            Path(saved_video).resolve() == Path(args.video).resolve()
        if selected_index is None and time_s is None and args.solve:
            if same_saved_video:
                selected_index = saved_source.get("frame_index")
            if selected_index is None:
                ap.error(
                    "--solve with --video requires --frame-index/--time or "
                    "matching video source metadata in the saved calibration")

        try:
            if selected_index is None and time_s is None:
                video_frame = select_video_frame(
                    args.video,
                    initial_frame=(
                        saved_source.get("frame_index", 0)
                        if same_saved_video else 0),
                    display_width=args.selector_width,
                    display_height=args.selector_height)
            else:
                video_frame = read_video_frame(
                    args.video, frame_index=selected_index, time_s=time_s)
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

        snapshot_path = Path(args.snapshot) if args.snapshot else None
        if snapshot_path is not None:
            ensure_parent(snapshot_path)
            if not cv2.imwrite(str(snapshot_path), video_frame.image):
                raise SystemExit(
                    f"Could not save selected frame: {snapshot_path}")
        frame = video_frame.image
        FRAME_PATH = None if snapshot_path is None else str(snapshot_path)
        source_metadata = {
            "type": "video",
            "video_path": str(Path(args.video).resolve()),
            "frame_index": int(video_frame.frame_index),
            "time_s": float(video_frame.time_s),
            "fps": float(video_frame.fps),
            "frame_count": int(video_frame.frame_count),
        }
        snapshot_note = ""
        if snapshot_path is not None:
            source_metadata["snapshot_path"] = str(snapshot_path.resolve())
            snapshot_note = f"; snapshot -> {snapshot_path}"
        print(
            f"Using video frame {video_frame.frame_index} "
            f"at {video_frame.time_s:.3f}s{snapshot_note}")
    else:
        FRAME_PATH = args.frame
        frame = cv2.imread(FRAME_PATH)
        if frame is None:
            raise SystemExit(f"Missing {FRAME_PATH}")
        source_metadata = {
            "type": "image",
            "image_path": str(Path(FRAME_PATH).resolve()),
        }

    prior_sigmas = {
        "length_m": args.length_sigma_m,
        "width_m": args.width_sigma_m,
        "center_x_m": args.line_sigma_m,
        "short_service_distance_m": args.line_sigma_m,
    }

    H_img, W_img = frame.shape[:2]

    expected_count = len(cm.ALL_LANDMARKS)
    saved_count = len(saved.get("image_points", []))
    legacy_count = len(cm.GROUND_LANDMARKS) + len(cm.NET_TOP_LANDMARKS)
    current_names = [name for name, _ in cm.ALL_LANDMARKS]
    saved_needs_upgrade = bool(saved) and (
        saved_count != expected_count or
        saved.get("schema_version") != 3 or
        saved.get("landmark_names") != current_names)
    saved_points = valid_saved_points(saved, expected_count)
    auto_points = automatic_template((W_img, H_img))

    if args.solve and saved_needs_upgrade:
        raise SystemExit(
            "Saved calibration uses an older landmark layout. Run "
            "`python src/calibrate.py --edit`, place points 11-12 on the "
            "two post ground contacts, and points 13-14 on the corresponding "
            "post/net-top intersections.")

    should_edit = not args.solve and (
        args.edit or args.repick or saved_points is None or
        saved_needs_upgrade)
    if not should_edit:
        if saved_points is None:
            raise SystemExit(
                f"{CALIB_PATH} does not contain {expected_count} valid points; "
                "run with --edit or --repick.")
        image_points = saved_points.tolist()
        print(f"Using {len(image_points)} saved image points.")
    else:
        initial_points = auto_points if args.repick or saved_points is None \
            else saved_points
        source = "automatic" if initial_points is auto_points else \
            ("upgraded saved" if saved_needs_upgrade else "saved")
        print(f"Opening draggable editor with {source} template.")
        image_points = edit_points(
            frame, initial_points, auto_points,
            flexible_court=not args.fixed_court,
            prior_sigmas=prior_sigmas,
            ground_sigma_px=args.ground_sigma_px)
    valid, message, solution = validate_calibration_points(
        image_points, (W_img, H_img),
        flexible_court=not args.fixed_court,
        prior_sigmas=prior_sigmas,
        ground_sigma_px=args.ground_sigma_px)
    if not valid:
        raise SystemExit(f"Calibration points are invalid: {message}")

    world_all = solution["world_points"]
    P = solution["P"]
    H = solution["H"]
    post_ys = solution["post_ys"]
    geometry = solution["court_geometry"]
    K, R, C = decompose_P(P)

    g_rms, g_max, g_errs = overlay_ground(frame, H, image_points, geometry)
    nt_rms, pg_rms, all_rms, all_errs = overlay_3d(
        frame, P, image_points, world_all, post_ys, geometry)

    geometry_fit = solution.get("court_geometry_fit")
    geometry_fit_payload = None
    if geometry_fit is not None:
        geometry_fit_payload = {
            "optimizer_success": bool(geometry_fit.success),
            "optimizer_message": str(geometry_fit.message),
            "cost": float(geometry_fit.cost),
            "nfev": int(geometry_fit.nfev),
            "prior_sigmas": prior_sigmas,
            "ground_sigma_px": float(args.ground_sigma_px),
            "prior_residuals": geometry_prior_residuals(
                geometry, prior_sigmas).tolist(),
        }

    out = {
        "schema_version": 3,
        "source": source_metadata,
        "image_size": [W_img, H_img],
        "landmark_names": [name for name, _ in cm.ALL_LANDMARKS],
        "image_points": image_points,
        "court_geometry_mode": "fixed" if args.fixed_court else "flexible",
        "court_geometry": geometry,
        "court_geometry_fit": geometry_fit_payload,
        "world_points": world_all.tolist(),
        "post_ground_xy": world_all[
            len(cm.GROUND_LANDMARKS):
            len(cm.GROUND_LANDMARKS) + len(cm.POST_GROUND_LANDMARKS), :2
        ].tolist(),
        "net_top_world_points": world_all[-len(cm.NET_TOP_LANDMARKS):].tolist(),
        "net_top_image_points": image_points[-len(cm.NET_TOP_LANDMARKS):],
        "P": P.tolist(),
        "H": H.tolist(),
        "K_decomposed": K.tolist(),
        "R_decomposed": R.tolist(),
        "camera_center_m": C.tolist(),
        "ground_reproj_rms_px": g_rms,
        "ground_reproj_max_px": g_max,
        "nettop_reproj_rms_px": nt_rms,
        "post_ground_reproj_rms_px": pg_rms,
        "all_reproj_rms_px": all_rms,
        "per_point_reproj_px": dict(zip([n for n, _ in cm.ALL_LANDMARKS],
                                        [float(e) for e in all_errs])),
    }
    atomic_write_json(CALIB_PATH, out)

    print("\n=== Calibration result ===")
    print(f"camera center (m): X={C[0]:.2f} Y={C[1]:.2f} Z={C[2]:.2f}  "
          f"(expect Z=several m up, off to one side)")
    print(f"focal (decomposed K): fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
          f"cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    overlay_status = (
        f"-> {CALIBRATION_DATA_DIR}"
        if CALIBRATION_DATA_DIR is not None
        else "(overlays disabled)")
    print(f"ground reproj : RMS={g_rms:.2f}px  max={g_max:.2f}px  "
          f"{overlay_status}")
    print(f"net-top reproj: RMS={nt_rms:.2f}px   "
          f"post-ground RMS={pg_rms:.2f}px   all-pts RMS={all_rms:.2f}px "
          f"{overlay_status}")
    print(
        "court geometry: "
        f"L={geometry['length_m']:.2f}m W={geometry['width_m']:.2f}m "
        f"netX={geometry['center_x_m']:.2f}m "
        f"ssl=({geometry['short_service_left_x_m']:.2f}, "
        f"{geometry['short_service_right_x_m']:.2f})m "
        f"mode={out['court_geometry_mode']}")
    print("\nper-point reprojection error (px):")
    for name, e in zip([n for n, _ in cm.ALL_LANDMARKS], all_errs):
        flag = "  <-- check" if e > 8 else ""
        print(f"  {name:24s} {e:6.2f}{flag}")
    print(f"\nsaved -> {CALIB_PATH}")


if __name__ == "__main__":
    main()

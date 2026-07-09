"""OpenCV interaction and rendering for manual trajectory annotation."""

import json
from pathlib import Path

import cv2
import numpy as np

from realtime.manual.geometry import (
    closest_z_on_vertical,
    intersect_image_ray_with_z_plane,
    project_points,
)
from realtime.manual.fitting import positions_at
from realtime.manual.session import ManualSession
from realtime.render import draw_side, draw_topdown


CONTROL_HEIGHT = 230
TOP_HEIGHT = 235
SIDE_HEIGHT = 235
PANEL_HEIGHT = CONTROL_HEIGHT + TOP_HEIGHT + SIDE_HEIGHT
TIMELINE_HEIGHT = 48
Z_MIN_M = 0.0
Z_MAX_M = 8.0
MANUAL_MARKER_ALPHA = 0.90
MANUAL_MARKER_SCALE = 0.65
AXIS_HIT_TOLERANCE_PX = 14.0
POINT_HIT_TOLERANCE_PX = 18.0
START_COLOR = (0, 210, 255)
END_COLOR = (40, 255, 80)
X_AXIS_COLOR = (80, 90, 255)
Y_AXIS_COLOR = (80, 255, 110)
Z_AXIS_COLOR = (255, 185, 80)
XY_HANDLE_COLOR = (255, 255, 255)
GIZMO_ALPHA = 1.0


def _blend_overlay(image, draw, alpha=MANUAL_MARKER_ALPHA):
    overlay = image.copy()
    draw(overlay)
    cv2.addWeighted(
        overlay, float(alpha), image, 1.0 - float(alpha), 0.0, image)


class ManualController:
    """Own manual session state, canvas controls, and mouse interactions."""

    def __init__(self, video, calibration, fps, width, height, total_frames,
                 P, geometry, session_path, output_dir, panel_width=600,
                 flight_tracker=None):
        self.video = str(video)
        self.calibration = str(calibration)
        self.fps = float(fps)
        self.width = int(width)
        self.height = int(height)
        self.total_frames = int(total_frames)
        self.P = np.asarray(P, float)
        self.geometry = geometry
        self.panel_width = int(panel_width)
        self.output_dir = Path(output_dir)
        self.flight_tracker = flight_tracker
        self.session = ManualSession(
            session_path, video, calibration, fps, width, height, P)
        self.target = "preview"
        self.current_frame = 0
        self.current_filtered_uv = None
        self.display_scale = 1.0
        self.dragging = False
        self.drag_handle = None
        self.drag_offset = None
        self.hover_handle = None
        self.timeline_dragging = False
        self.open_selector = None
        self.status = "Preview mode: select START or END to edit anchors"
        self.status_kind = "info"
        self.redraw_requested = True
        self.requested_seek = None

    @property
    def fit(self):
        return self.session.active_flight.get("fit")

    def close(self):
        if self.session.dirty:
            self.session.save()

    def record_frame(self, frame_idx, detection, filtered_uv=None):
        self.current_frame = int(frame_idx)
        self.current_filtered_uv = (
            None if filtered_uv is None
            else np.asarray(filtered_uv, float).copy())
        self.session.record_auto(frame_idx, detection)

    def set_display_scale(self, scale):
        self.display_scale = max(float(scale), 1e-9)

    def take_seek_request(self):
        requested = self.requested_seek
        self.requested_seek = None
        return requested

    def _buttons(self):
        return [
            ("set_start", "SET START", (8, 46, 108, 78), False),
            ("set_landing", "SET END", (114, 46, 220, 78), False),
            ("calculate", "CALCULATE", (226, 46, 332, 78), False),
            ("save", "SAVE", (338, 46, 412, 78), False),
            ("export", "EXPORT", (418, 46, 506, 78), False),
            ("new", "NEW", (8, 86, 74, 116), False),
            ("previous", "PREV", (80, 86, 150, 116), False),
            ("next", "NEXT", (156, 86, 226, 116), False),
            ("delete", "DELETE", (232, 86, 316, 116), False),
        ]

    @staticmethod
    def _selector_boxes():
        return {"target": (72, 8, 584, 38)}

    def _selector_options(self, selector):
        values = [
            ("preview", "PREVIEW"),
            ("start", "START"),
            ("end", "END"),
        ]
        x1, _, x2, _ = self._selector_boxes()[selector]
        return [
            (value, label, (x1, 40 + index * 30, x2, 68 + index * 30))
            for index, (value, label) in enumerate(values)
        ]

    def _set_status(self, message, kind="info"):
        self.status = str(message)
        self.status_kind = str(kind)
        self.redraw_requested = True

    def _target_role(self):
        if self.target == "start":
            return "start"
        if self.target == "end":
            return "landing"
        return None

    def _set_target(self, target):
        self.target = target
        self.drag_handle = None
        self.drag_offset = None
        self.hover_handle = None
        if target == "preview":
            self.open_selector = None
            self._set_status("Preview mode: video interactions are disabled")
        elif target == "end":
            self._set_status(
                "END: drag X line->Y, Y line->X, XY, or Z marker")
        else:
            self._set_status(
                "START: drag X line->Y, Y line->X, XY, or Z marker")

    def _set_anchor(self, role):
        existing = self.session.active_flight.get(role)
        if existing is not None and \
                int(existing["frame"]) == self.current_frame:
            self.target = "start" if role == "start" else "end"
            xyz_m = existing["xyz_m"]
            label = "START" if role == "start" else "END"
            self._set_status(
                f"{label} already uses f{self.current_frame}; "
                f"preserved custom XYZ=({xyz_m[0]:.2f},"
                f"{xyz_m[1]:.2f},{xyz_m[2]:.2f})")
            return
        z_m = 2.5 if role == "start" else 1.5
        try:
            geometry = self.geometry or {}
            length_m = float(geometry.get("length_m", 13.40))
            width_m = float(geometry.get("width_m", 6.10))
            center_x_m = float(
                geometry.get("center_x_m", length_m / 2.0))
            xyz_m = np.array([
                center_x_m, width_m / 2.0, z_m], float)
            uv_px = project_points(self.P, [xyz_m])[0]
            source = "manual default"
            self.session.set_anchor(
                role, self.current_frame, uv_px, xyz_m)
            self.target = "start" if role == "start" else "end"
            self._set_status(
                f"{role.upper()} set from {source} at f{self.current_frame}; "
                f"XYZ=({xyz_m[0]:.2f},{xyz_m[1]:.2f},{xyz_m[2]:.2f})")
        except Exception as exc:
            self._set_status(str(exc))

    def _tracking_status(self, message):
        print(message, flush=True)
        self._set_status(message)

    def calculate(self):
        try:
            flight = self.session.active_flight
            start = flight.get("start")
            landing = flight.get("landing")
            if start is None or landing is None:
                raise RuntimeError(
                    "set both START and END before calculating")
            if self.flight_tracker is not None:
                print(
                    f"CALCULATE: tracking ball from f{start['frame']} "
                    f"to f{landing['frame']}...", flush=True)
                observations = self.flight_tracker.scan(
                    start["frame"], landing["frame"], start["uv_px"],
                    status=self._tracking_status)
                self.session.replace_auto_observations(
                    start["frame"], landing["frame"], observations)
            fit = self.session.calculate_active()
            rms_px = fit["reprojection_rms_px"]
            rms_text = "n/a" if rms_px is None else f"{rms_px:.1f}px"
            self._set_status(
                f"CALCULATE OK: obs={fit['num_observations']} "
                f"RMS={rms_text}", kind="success")
        except Exception as exc:
            message = f"CALCULATE FAILED: {exc}"
            print(message, flush=True)
            self._set_status(message, kind="error")

    def _activate_button(self, action):
        if action == "set_start":
            self._set_anchor("start")
        elif action == "set_landing":
            self._set_anchor("landing")
        elif action == "calculate":
            self.calculate()
        elif action == "save":
            self.session.save()
            self._set_status(f"Saved {self.session.path}")
        elif action == "export":
            try:
                print(
                    "EXPORTING active flight; this may take a while...",
                    flush=True)
                paths = self.export_active()
                message = (
                    f"EXPORT OK: {paths['video'].name} + "
                    f"{paths['trajectory'].name}")
                print(message)
                print(f"  video: {paths['video']}")
                print(f"  trajectory: {paths['trajectory']}")
                self._set_status(message, kind="success")
            except Exception as exc:
                message = f"EXPORT FAILED: {exc}"
                print(message)
                self._set_status(message, kind="error")
        elif action == "new":
            self.session.new_flight()
            self.target = "preview"
            self._set_status("Created a new empty flight")
        elif action == "previous":
            self.session.previous_flight()
            self._seek_to_active_flight("Selected previous flight")
        elif action == "next":
            self.session.next_flight()
            self._seek_to_active_flight("Selected next flight")
        elif action == "delete":
            self.session.delete_active_flight()
            self.target = "preview"
            self._set_status("Deleted active flight")

    def _seek_to_active_flight(self, message):
        flight = self.session.active_flight
        anchor = flight.get("start") or flight.get("landing")
        if anchor is not None:
            self.requested_seek = int(anchor["frame"])
            self._set_status(f"{message}; seek to f{anchor['frame']}")
        else:
            self._set_status(f"{message}; flight has no anchors")

    def _select_option(self, selector, value):
        self.open_selector = None
        self._set_target(value)

    def _handle_panel_click(self, panel_x, y):
        for selector, (x1, y1, x2, y2) in self._selector_boxes().items():
            if x1 <= panel_x <= x2 and y1 <= y <= y2:
                self.open_selector = (
                    None if self.open_selector == selector else selector)
                self.redraw_requested = True
                return True

        if self.open_selector is not None:
            selector = self.open_selector
            for value, _, (x1, y1, x2, y2) in \
                    self._selector_options(selector):
                if x1 <= panel_x <= x2 and y1 <= y <= y2:
                    self._select_option(selector, value)
                    return True
            self.open_selector = None
            self.redraw_requested = True

        for action, _, (x1, y1, x2, y2), _ in self._buttons():
            if x1 <= panel_x <= x2 and y1 <= y <= y2:
                self._activate_button(action)
                return True
        return False

    def handle_key(self, key):
        if key == ord("1"):
            self._set_target("preview")
        elif key == ord("2"):
            self._set_target("start")
        elif key == ord("3"):
            self._set_target("end")
        elif key == ord("f"):
            self.calculate()
        elif key == ord("s"):
            self.session.save()
            self._set_status(f"Saved {self.session.path}")
        elif key == ord("n"):
            self.session.new_flight()
            self.target = "preview"
            self._set_status("Created a new empty flight")

    def _reference_geometry(self):
        role = self._target_role()
        if role is None:
            return None
        anchor = self.session.active_flight.get(role)
        if anchor is None:
            return None
        xyz_m = np.asarray(anchor["xyz_m"], float)
        geometry = self.geometry or {}
        length_m = float(geometry.get("length_m", 18.0))
        width_m = float(geometry.get("width_m", 9.0))
        try:
            projected = project_points(self.P, [
                [0.0, xyz_m[1], 0.0],
                [length_m, xyz_m[1], 0.0],
                [xyz_m[0], 0.0, 0.0],
                [xyz_m[0], width_m, 0.0],
                [xyz_m[0], xyz_m[1], 0.0],
                [xyz_m[0], xyz_m[1], Z_MAX_M],
                xyz_m,
            ])
        except RuntimeError:
            return None
        return {
            "role": role,
            "xyz_m": xyz_m,
            "x_line": projected[0:2],
            "y_line": projected[2:4],
            "z_line": projected[4:6],
            "xy_point": projected[4],
            "z_point": projected[6],
        }

    @staticmethod
    def _distance_to_segment(point, start, end):
        point = np.asarray(point, float)
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        delta = end - start
        denominator = float(delta @ delta)
        if denominator < 1e-9:
            return float(np.linalg.norm(point - start))
        fraction = float(np.clip(
            ((point - start) @ delta) / denominator, 0.0, 1.0))
        nearest = start + fraction * delta
        return float(np.linalg.norm(point - nearest))

    def _hit_reference_handle(self, uv_px):
        reference = self._reference_geometry()
        if reference is None:
            return None
        point = np.asarray(uv_px, float)
        if self.target in ("start", "end") and \
                np.linalg.norm(point - reference["z_point"]) <= \
                POINT_HIT_TOLERANCE_PX:
            return "z"
        if np.linalg.norm(point - reference["xy_point"]) <= \
                POINT_HIT_TOLERANCE_PX:
            return "xy"
        distances = {
            "x": self._distance_to_segment(
                point, *reference["x_line"]),
            "y": self._distance_to_segment(
                point, *reference["y_line"]),
        }
        handle = min(distances, key=distances.get)
        return (
            handle if distances[handle] <= AXIS_HIT_TOLERANCE_PX
            else None)

    def _set_hover_handle(self, uv_px):
        handle = self._hit_reference_handle(uv_px)
        if handle != self.hover_handle:
            self.hover_handle = handle
            self.redraw_requested = True

    def _begin_axis_drag(self, handle, uv_px):
        role = self._target_role()
        anchor = (
            None if role is None
            else self.session.active_flight.get(role))
        if anchor is None:
            return False
        current_xyz_m = np.asarray(anchor["xyz_m"], float)
        try:
            if handle == "z":
                clicked_z_m = closest_z_on_vertical(
                    self.P, uv_px, current_xyz_m[:2],
                    Z_MIN_M, Z_MAX_M)
                self.drag_offset = float(current_xyz_m[2] - clicked_z_m)
            else:
                clicked_ground_m = intersect_image_ray_with_z_plane(
                    self.P, uv_px, 0.0)
                self.drag_offset = current_xyz_m[:2] - clicked_ground_m[:2]
        except RuntimeError:
            return False
        self.drag_handle = handle
        self.dragging = True
        self.hover_handle = handle
        return True

    def _update_axis_drag(self, uv_px, autosave):
        role = self._target_role()
        handle = self.drag_handle
        if role is None or handle is None:
            return
        anchor = self.session.active_flight.get(role)
        if anchor is None:
            self._set_status(f"Set {role.upper()} before dragging it")
            return
        try:
            xyz_m = np.asarray(anchor["xyz_m"], float).copy()
            if handle == "z":
                z_m = closest_z_on_vertical(
                    self.P, uv_px, xyz_m[:2], Z_MIN_M, Z_MAX_M)
                xyz_m[2] = np.clip(
                    z_m + float(self.drag_offset or 0.0),
                    Z_MIN_M, Z_MAX_M)
            else:
                ground_xyz_m = intersect_image_ray_with_z_plane(
                    self.P, uv_px, 0.0)
                offset_xy_m = np.asarray(
                    self.drag_offset
                    if self.drag_offset is not None else [0.0, 0.0],
                    float)
                if handle in ("y", "xy"):
                    xyz_m[0] = ground_xyz_m[0] + offset_xy_m[0]
                if handle in ("x", "xy"):
                    xyz_m[1] = ground_xyz_m[1] + offset_xy_m[1]
            projected_uv_px = project_points(self.P, [xyz_m])[0]
            self.session.update_anchor_xyz(
                role, xyz_m, projected_uv_px, autosave=autosave)
            self.status = (
                f"drag {handle.upper()}"
                f"{'->Y' if handle == 'x' else '->X' if handle == 'y' else ''}: "
                f"{role.upper()} "
                f"XYZ=({xyz_m[0]:.2f},"
                f"{xyz_m[1]:.2f},{xyz_m[2]:.2f})")
            self.status_kind = "info"
            self.redraw_requested = True
        except Exception as exc:
            self._set_status(str(exc))

    @property
    def content_height(self):
        return max(self.height, PANEL_HEIGHT)

    @property
    def canvas_width(self):
        return self.width + self.panel_width

    def _seek_from_timeline_x(self, x):
        pad = 24
        usable = max(1, self.canvas_width - 2 * pad)
        fraction = float(np.clip((x - pad) / usable, 0.0, 1.0))
        target = int(round(fraction * max(0, self.total_frames - 1)))
        self.requested_seek = target
        self.status = f"Seek to f{target}"
        self.status_kind = "info"
        self.redraw_requested = True

    def handle_mouse(self, event, preview_x, preview_y, flags):
        x = int(round(preview_x / self.display_scale))
        y = int(round(preview_y / self.display_scale))
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.content_height <= y < \
                    self.content_height + TIMELINE_HEIGHT:
                self.timeline_dragging = True
                self._seek_from_timeline_x(x)
                return
            if x >= self.width and y < CONTROL_HEIGHT:
                panel_x = x - self.width
                if self._handle_panel_click(panel_x, y):
                    return
            if 0 <= x < self.width and 0 <= y < self.height:
                if self.target != "preview":
                    handle = self._hit_reference_handle((x, y))
                    if handle is None:
                        self._set_status(
                            "Drag X line->Y, Y line->X, XY diamond, "
                            "or the START Z marker")
                    elif self._begin_axis_drag(handle, (x, y)):
                        self._update_axis_drag((x, y), autosave=False)
        elif event == cv2.EVENT_MOUSEMOVE:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                if self.timeline_dragging:
                    self._seek_from_timeline_x(x)
                elif self.dragging and \
                        0 <= x < self.width and 0 <= y < self.height:
                    self._update_axis_drag((x, y), autosave=False)
            elif 0 <= x < self.width and 0 <= y < self.height:
                self._set_hover_handle((x, y))
            elif self.hover_handle is not None:
                self.hover_handle = None
                self.redraw_requested = True
        elif event == cv2.EVENT_LBUTTONUP:
            if self.timeline_dragging:
                self.timeline_dragging = False
                self._seek_from_timeline_x(x)
            elif self.dragging:
                self.dragging = False
                if 0 <= x < self.width and 0 <= y < self.height:
                    self._update_axis_drag((x, y), autosave=True)
                    self.hover_handle = self._hit_reference_handle((x, y))
                elif self.session.dirty:
                    self.session.save()
                self.drag_handle = None
                self.drag_offset = None

    @staticmethod
    def _draw_curve(frame, dense_uv_px):
        if not dense_uv_px:
            return
        points = np.asarray(dense_uv_px, float)
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) < 2:
            return
        points = np.clip(np.round(points), -100000, 100000).astype(np.int32)
        cv2.polylines(
            frame, [points.reshape(-1, 1, 2)], False,
            (255, 120, 60), 3, cv2.LINE_AA)

    def _draw_anchor(self, frame, role, color, label=None):
        anchor = self.session.active_flight.get(role)
        if anchor is None:
            return
        label = label or role.upper()
        uv_px = tuple(np.round(anchor["uv_px"]).astype(int))

        def draw(overlay):
            cv2.drawMarker(
                overlay, uv_px, color,
                cv2.MARKER_TILTED_CROSS, 12, 1)
            cv2.putText(
                overlay, f"{label} f{anchor['frame']}",
                (uv_px[0] + 7, uv_px[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        _blend_overlay(frame, draw)

    def _draw_reference_axes(self, frame):
        reference = self._reference_geometry()
        if reference is None:
            return
        xy_point = np.asarray(reference["xy_point"], float)
        axes = [
            ("x", "X", X_AXIS_COLOR, reference["x_line"], False),
            ("y", "Y", Y_AXIS_COLOR, reference["y_line"], False),
            (
                "z", "Z", Z_AXIS_COLOR, reference["z_line"],
                False),
        ]
        for handle, label, color, endpoints, locked in axes:
            endpoints = np.clip(
                np.round(endpoints), -100000, 100000).astype(int)
            a, b = [tuple(point) for point in endpoints]
            active = handle in (self.hover_handle, self.drag_handle)
            direction = np.asarray(b, float) - xy_point
            if np.linalg.norm(direction) < 8.0:
                direction = xy_point - np.asarray(a, float)
            direction /= max(np.linalg.norm(direction), 1e-6)
            label_point = tuple(np.round(
                xy_point + direction * 28.0).astype(int))

            def draw_axis(overlay, point_a=a, point_b=b,
                          axis_color=color, axis_label=label,
                          text_point=label_point, highlighted=active,
                          is_locked=locked):
                draw_color = (
                    (125, 125, 125) if is_locked else axis_color)
                cv2.line(
                    overlay, point_a, point_b, draw_color,
                    2 if highlighted else 1, cv2.LINE_AA)
                cv2.putText(
                    overlay,
                    f"{axis_label}{' LOCK' if is_locked else ''}",
                    (text_point[0] + 3, text_point[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    draw_color, 1)

            _blend_overlay(
                frame, draw_axis,
                alpha=0.78 if locked else GIZMO_ALPHA)

        xy_int = tuple(np.round(reference["xy_point"]).astype(int))
        xy_active = "xy" in (self.hover_handle, self.drag_handle)

        def draw_xy_handle(overlay):
            cv2.drawMarker(
                overlay, xy_int, XY_HANDLE_COLOR,
                cv2.MARKER_DIAMOND, 14 if xy_active else 11,
                2 if xy_active else 1)

        _blend_overlay(
            frame, draw_xy_handle,
            alpha=GIZMO_ALPHA)

        z_point = tuple(np.round(reference["z_point"]).astype(int))
        z_active = "z" in (self.hover_handle, self.drag_handle)
        ball_color = (
            START_COLOR if self.target == "start" else END_COLOR)

        def draw_height_handle(overlay):
            marker_size = 16 if z_active else 12
            cv2.drawMarker(
                overlay, z_point, ball_color,
                cv2.MARKER_TILTED_CROSS, marker_size,
                2 if z_active else 1)
            cv2.putText(
                overlay,
                f"{self.target.upper()}"
                f"{' Z LOCKED' if self.target == 'end' else ''}",
                (z_point[0] + marker_size // 2 + 4, z_point[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, ball_color, 1)

        _blend_overlay(
            frame, draw_height_handle,
            alpha=GIZMO_ALPHA)

    def _draw_endpoint_frame_border(self, frame):
        flight = self.session.active_flight
        matches = []
        start = flight.get("start")
        end = flight.get("landing")
        if start is not None and int(start["frame"]) == self.current_frame:
            matches.append(START_COLOR)
        if end is not None and int(end["frame"]) == self.current_frame:
            matches.append(END_COLOR)
        height, width = frame.shape[:2]
        for index, color in enumerate(matches):
            inset = 2 + index * 5
            cv2.rectangle(
                frame, (inset, inset),
                (width - 1 - inset, height - 1 - inset),
                color, 3, cv2.LINE_AA)

    def _draw_controls(self):
        panel = np.full(
            (CONTROL_HEIGHT, self.panel_width, 3), 28, np.uint8)
        cv2.putText(
            panel, "Mode", (8, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1)
        selector_values = {"target": self.target.upper()}
        for selector, (x1, y1, x2, y2) in self._selector_boxes().items():
            cv2.rectangle(panel, (x1, y1), (x2, y2), (62, 62, 62), -1)
            cv2.rectangle(panel, (x1, y1), (x2, y2), (155, 155, 155), 1)
            cv2.putText(
                panel, selector_values[selector], (x1 + 8, y1 + 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1)
            cv2.putText(
                panel, "v", (x2 - 18, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)
        for _, label, (x1, y1, x2, y2), active in self._buttons():
            color = (70, 150, 220) if active else (72, 72, 72)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(panel, (x1, y1), (x2, y2), (150, 150, 150), 1)
            cv2.putText(
                panel, label, (x1 + 6, y1 + 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)

        flight = self.session.active_flight
        start = flight.get("start")
        landing = flight.get("landing")
        cv2.putText(
            panel,
            f"flight {self.session.active_index + 1}/"
            f"{self.session.flight_count}  id={flight['id']}  "
            f"current=f{self.current_frame}",
            (8, 137), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
            (220, 220, 220), 1)
        frames = (
            f"start={start['frame'] if start else '-'}  "
            f"end={landing['frame'] if landing else '-'}")
        cv2.putText(
            panel, frames, (8, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
            (0, 200, 255), 1)
        selected_role = self._target_role()
        selected_anchor = (
            None if selected_role is None else flight.get(selected_role))
        if selected_anchor is not None:
            x_m, y_m, z_m = selected_anchor["xyz_m"]
            selection_text = (
                f"{self.target.upper()} XYZ=({x_m:.2f},"
                f"{y_m:.2f},{z_m:.2f})m")
        elif self.target == "preview":
            selection_text = "PREVIEW: no editing on the video"
        else:
            selection_text = f"{self.target.upper()} has no XYZ anchor"
        cv2.putText(
            panel, selection_text, (8, 175),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 190, 90), 1)
        fit = flight.get("fit")
        if fit is not None:
            rms = fit["reprojection_rms_px"]
            rms_text = "n/a" if rms is None else f"{rms:.1f}px"
            terminal_velocity = fit.get("terminal_velocity_mps")
            terminal_text = (
                "" if terminal_velocity is None
                else f"  VT={terminal_velocity:.2f}m/s")
            summary = (
                f"LOW  obs={fit['num_observations']}  RMS={rms_text}  "
                f"apex={fit['apex_m']:.2f}m  "
                f"v0={fit['speed_start_mps']:.1f}m/s"
                f"{terminal_text}")
            cv2.putText(
                panel, summary, (8, 194), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (0, 100, 255), 1)
            warning = (
                fit["warnings"][0] if fit.get("warnings")
                else "No fit warnings beyond global LOW confidence")
            cv2.putText(
                panel, warning[:88], (8, 212),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 140, 255), 1)
        status_colors = {
            "success": ((25, 95, 35), (120, 255, 145)),
            "error": ((55, 35, 120), (120, 160, 255)),
            "info": ((45, 45, 45), (205, 205, 205)),
        }
        status_fill, status_text = status_colors.get(
            self.status_kind, status_colors["info"])
        cv2.rectangle(panel, (0, 215), (self.panel_width - 1, 229),
                      status_fill, -1)
        cv2.putText(
            panel, self.status[:88], (8, 227),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, status_text, 1)

        if self.open_selector is not None:
            for value, label, (x1, y1, x2, y2) in \
                    self._selector_options(self.open_selector):
                selected = (
                    value == self.target)
                fill = (70, 145, 210) if selected else (48, 48, 48)
                cv2.rectangle(panel, (x1, y1), (x2, y2), fill, -1)
                cv2.rectangle(
                    panel, (x1, y1), (x2, y2), (165, 165, 165), 1)
                cv2.putText(
                    panel, label, (x1 + 8, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (245, 245, 245), 1)
        return panel

    @staticmethod
    def _format_time(seconds):
        seconds = max(0.0, float(seconds))
        minutes = int(seconds // 60)
        remainder = seconds - minutes * 60
        return f"{minutes:02d}:{remainder:05.2f}"

    def _draw_timeline(self):
        panel = np.full(
            (TIMELINE_HEIGHT, self.canvas_width, 3), 22, np.uint8)
        pad = 24
        y = 18
        x1 = pad
        x2 = self.canvas_width - pad
        cv2.line(panel, (x1, y), (x2, y), (75, 75, 75), 6)
        denominator = max(1, self.total_frames - 1)

        def frame_x(frame_idx):
            fraction = float(np.clip(frame_idx / denominator, 0.0, 1.0))
            return int(round(x1 + fraction * (x2 - x1)))

        current_x = frame_x(self.current_frame)
        cv2.line(panel, (x1, y), (current_x, y), (70, 155, 225), 6)
        flight = self.session.active_flight
        for role, color in (
                ("start", START_COLOR),
                ("landing", END_COLOR)):
            anchor = flight.get(role)
            if anchor is None:
                continue
            marker_x = frame_x(int(anchor["frame"]))
            points = np.array([
                [marker_x, 3],
                [marker_x - 4, 9],
                [marker_x + 4, 9],
            ], np.int32)
            _blend_overlay(
                panel,
                lambda overlay, polygon=points, marker_color=color:
                cv2.fillConvexPoly(overlay, polygon, marker_color))
        _blend_overlay(
            panel,
            lambda overlay: cv2.circle(
                overlay, (current_x, y), 5, (240, 240, 240), -1))
        _blend_overlay(
            panel,
            lambda overlay: cv2.circle(
                overlay, (current_x, y), 5, (50, 110, 190), 1))
        current_s = self.current_frame / self.fps
        total_s = max(0, self.total_frames - 1) / self.fps
        text = (
            f"f{self.current_frame}/{max(0, self.total_frames - 1)}  "
            f"{self._format_time(current_s)} / {self._format_time(total_s)}")
        cv2.putText(
            panel, text, (pad, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (205, 205, 205), 1)
        cv2.putText(
            panel, "drag timeline to seek", (self.canvas_width - 190, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (145, 145, 145), 1)
        return panel

    def compose_frame(self, frame, player_snapshot, selected, filtered_uv,
                      last_event, timing):
        self.current_frame = int(timing["frame_idx"])
        annotated = frame.copy()

        fit = self.fit
        if fit is not None:
            self._draw_curve(annotated, fit["dense_uv_px"])

        uv_px, source = self.session.effective_observation(self.current_frame)
        if uv_px is not None:
            point = tuple(np.round(uv_px).astype(int))
            _blend_overlay(
                annotated,
                lambda overlay: cv2.circle(
                    overlay, point, 4, (0, 255, 255), 1))
        elif filtered_uv is not None:
            point = tuple(np.round(filtered_uv).astype(int))
            _blend_overlay(
                annotated,
                lambda overlay: cv2.drawMarker(
                    overlay, point, (255, 80, 50),
                    cv2.MARKER_CROSS, 8, 1))

        if self.target != "start":
            self._draw_anchor(annotated, "start", START_COLOR, "START")
        if self.target != "end":
            self._draw_anchor(
                annotated, "landing", END_COLOR, "END")
        self._draw_reference_axes(annotated)

        if last_event is not None and \
                self.current_frame - last_event["frame"] <= 14:
            event_uv = tuple(np.round(last_event["ball_uv"]).astype(int))

            def draw_event(overlay):
                cv2.circle(overlay, event_uv, 8, (0, 0, 255), 1)
                cv2.putText(
                    overlay,
                    f"AUTO HINT {last_event['kind'].upper()} "
                    f"f{last_event['frame']}",
                    (event_uv[0] + 9, event_uv[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)

            _blend_overlay(annotated, draw_event)

        cv2.putText(
            annotated,
            f"f{self.current_frame} MANUAL  "
            f"proc={timing['elapsed_ms']:.0f}ms "
            f"({timing['effective_fps']:.1f}fps)",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 0, 255) if timing["degraded"] else (0, 220, 0), 2)
        interaction_text = (
            "NO EDIT" if self.target == "preview"
            else "DIRECT XY (Z LOCKED)" if self.target == "end"
            else "DIRECT XYZ")
        cv2.putText(
            annotated,
            f"mode={self.target.upper()}  handles={interaction_text}  "
            f"3D={'LOW' if fit is not None else 'UNINITIALIZED'}",
            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
            (0, 80, 255), 2)
        self._draw_endpoint_frame_border(annotated)

        dense_xyz_m = [] if fit is None else fit["dense_xyz_m"]
        top_trail = [point[:2] for point in dense_xyz_m]
        flight = self.session.active_flight
        start = flight.get("start")
        landing = flight.get("landing")
        top_panel = draw_topdown(
            player_snapshot, None, top_trail,
            self.panel_width, TOP_HEIGHT, self.geometry,
            landing_xy=None if landing is None else landing["xyz_m"][:2],
            start_xy=None if start is None else start["xyz_m"][:2],
            landing_label="END",
            marker_scale=MANUAL_MARKER_SCALE,
            marker_alpha=MANUAL_MARKER_ALPHA)
        side_panel = draw_side(
            dense_xyz_m, self.panel_width, SIDE_HEIGHT, self.geometry,
            start_xyz=None if start is None else start["xyz_m"],
            landing_xyz=None if landing is None else landing["xyz_m"],
            marker_scale=MANUAL_MARKER_SCALE,
            marker_alpha=MANUAL_MARKER_ALPHA)
        controls = self._draw_controls()

        canvas_h = self.content_height + TIMELINE_HEIGHT
        canvas = np.zeros(
            (canvas_h, self.width + self.panel_width, 3), np.uint8)
        canvas[:self.height, :self.width] = annotated
        canvas[:CONTROL_HEIGHT, self.width:] = controls
        canvas[
            CONTROL_HEIGHT:CONTROL_HEIGHT + TOP_HEIGHT,
            self.width:] = top_panel
        canvas[
            CONTROL_HEIGHT + TOP_HEIGHT:PANEL_HEIGHT,
            self.width:] = side_panel
        canvas[self.content_height:, :] = self._draw_timeline()
        self.redraw_requested = False
        return canvas

    def _trajectory_export_payload(self, flight, fit):
        start_frame = int(fit["start_frame"])
        end_frame = int(fit["end_frame"])
        frame_indices = np.arange(start_frame, end_frame + 1, dtype=int)
        trajectory_times_s = (frame_indices - start_frame) / self.fps
        xyz_m = positions_at(
            fit["start_xyz_m"], fit["velocity_start_mps"],
            trajectory_times_s,
            fit.get("acceleration_mps2"),
            terminal_velocity_mps=fit.get("terminal_velocity_mps"))
        uv_px = project_points(self.P, xyz_m)

        observations = {
            int(item["frame"]): item
            for item in self.session.accepted_observations(
                start_frame, end_frame)
        }
        samples = []
        for index, frame_idx in enumerate(frame_indices):
            observation = observations.get(int(frame_idx))
            observed_uv_px = (
                None if observation is None
                else list(map(float, observation["uv_px"])))
            residual_px = None
            if observed_uv_px is not None:
                residual_px = float(np.linalg.norm(
                    uv_px[index] - np.asarray(observed_uv_px, float)))
            samples.append({
                "frame": int(frame_idx),
                "video_time_s": float(frame_idx / self.fps),
                "trajectory_time_s": float(trajectory_times_s[index]),
                "xyz_m": xyz_m[index].tolist(),
                "projected_uv_px": uv_px[index].tolist(),
                "observed_uv_px": observed_uv_px,
                "observation_source": (
                    None if observation is None
                    else observation["source"]),
                "reprojection_error_px": residual_px,
            })

        return {
            "schema_version": 1,
            "flight_id": int(flight["id"]),
            "source_video": str(Path(self.video).resolve()),
            "calibration": str(Path(self.calibration).resolve()),
            "fps": float(self.fps),
            "confidence": fit["confidence"],
            "model": fit["model"],
            "start_anchor": flight["start"],
            "end_anchor": flight["landing"],
            "duration_s": float(fit["duration_s"]),
            "terminal_velocity_mps": fit.get("terminal_velocity_mps"),
            "drag_per_m": fit.get("drag_per_m"),
            "hard_endpoint_error_m": fit.get("hard_endpoint_error_m"),
            "velocity_start_mps": fit["velocity_start_mps"],
            "velocity_end_mps": fit["velocity_end_mps"],
            "speed_start_mps": float(fit["speed_start_mps"]),
            "speed_end_mps": float(fit["speed_end_mps"]),
            "apex_m": float(fit["apex_m"]),
            "apex_time_s": float(fit["apex_time_s"]),
            "num_observations": int(fit["num_observations"]),
            "reprojection_rms_px": fit["reprojection_rms_px"],
            "warnings": fit["warnings"],
            "samples": samples,
        }

    @staticmethod
    def _write_json_atomic(path, payload):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8")
        temporary.replace(path)

    def export_active(self):
        fit = self.fit
        if fit is None:
            raise RuntimeError("calculate the active flight before exporting")
        self.session.save()
        flight = self.session.active_flight
        start_frame = int(flight["start"]["frame"])
        end_frame = int(flight["landing"]["frame"])
        clip_start = max(0, start_frame - int(round(self.fps)))
        clip_end = min(
            self.total_frames - 1, end_frame + int(round(self.fps)))
        clips_dir = self.output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        output_path = clips_dir / (
            f"flight_{flight['id']:04d}_f{start_frame:06d}-"
            f"f{end_frame:06d}.mp4")
        trajectory_path = output_path.with_suffix(".trajectory.json")

        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot reopen {self.video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
            (self.canvas_width, self.content_height + TIMELINE_HEIGHT))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"cannot create {output_path}")

        frame_idx = clip_start
        try:
            while frame_idx <= clip_end:
                ok, frame = cap.read()
                if not ok:
                    break
                canvas = self.compose_frame(
                    frame, [], None, None, None,
                    {
                        "frame_idx": frame_idx,
                        "elapsed_ms": 0.0,
                        "effective_fps": 0.0,
                        "degraded": False,
                    })
                writer.write(canvas)
                frame_idx += 1
        finally:
            writer.release()
            cap.release()
        if frame_idx <= clip_end:
            raise RuntimeError("source video ended during export")
        payload = self._trajectory_export_payload(flight, fit)
        self._write_json_atomic(trajectory_path, payload)
        return {
            "video": output_path,
            "trajectory": trajectory_path,
        }

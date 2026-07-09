"""Realtime visualization rendering."""
import cv2
import numpy as np

import court_model as cm


def _blend_marker(panel, alpha, draw):
    overlay = panel.copy()
    draw(overlay)
    cv2.addWeighted(
        overlay, float(alpha), panel, 1.0 - float(alpha), 0.0, panel)


def draw_topdown(players, ball_xy, trail, width=600, height=350,
                 geometry=None, landing_xy=None, start_xy=None,
                 landing_label="LANDING", marker_scale=1.0,
                 marker_alpha=1.0):
    geometry = cm.geometry_from_dict(geometry)
    panel = np.full((height, width, 3), 32, np.uint8)
    pad = 32
    world_margin_m = 3.0
    sx = (width - 2 * pad) / (
        geometry["length_m"] + 2 * world_margin_m)
    sy = (height - 2 * pad) / (
        geometry["width_m"] + 2 * world_margin_m)

    def pt(xy):
        # OpenCV image Y already grows downward, so world Y=9 (near camera)
        # naturally appears at the bottom, matching the broadcast view.
        return (
            int(pad + (xy[0] + world_margin_m) * sx),
            int(pad + (xy[1] + world_margin_m) * sy),
        )

    cv2.rectangle(
        panel, pt((0, 0)),
        pt((geometry["length_m"], geometry["width_m"])), (190, 190, 190), 2)
    cv2.line(
        panel, pt((geometry["center_x_m"], 0)),
        pt((geometry["center_x_m"], geometry["width_m"])), (190, 190, 190), 2)
    cv2.line(
        panel, pt((geometry["short_service_left_x_m"], 0)),
        pt((geometry["short_service_left_x_m"], geometry["width_m"])),
        (90, 90, 90), 1)
    cv2.line(
        panel, pt((geometry["short_service_right_x_m"], 0)),
        pt((geometry["short_service_right_x_m"], geometry["width_m"])),
        (90, 90, 90), 1)
    for player in players:
        p = pt(player["court"])
        radius = max(2, int(round(6 * marker_scale)))

        def draw_player(overlay, point=p, player_id=player["id"]):
            cv2.circle(overlay, point, radius, (80, 210, 255), -1)
            cv2.putText(
                overlay, str(player_id), (point[0] + radius + 2,
                                         point[1] - radius),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 230, 230), 1)

        _blend_marker(panel, marker_alpha, draw_player)
    valid = [p for p in trail if p is not None]
    for a, b in zip(valid, valid[1:]):
        cv2.line(panel, pt(a), pt(b), (255, 120, 60), 2)
    if len(valid) >= 2:
        cv2.arrowedLine(panel, pt(valid[-2]), pt(valid[-1]),
                        (255, 120, 60), 2, tipLength=0.35)
    if ball_xy is not None:
        ball_point = pt(ball_xy)
        marker_thickness = max(1, int(round(2 * marker_scale)))
        _blend_marker(
            panel, marker_alpha,
            lambda overlay: cv2.circle(
                overlay, ball_point,
                max(3, int(round(7 * marker_scale))),
                (0, 255, 255), marker_thickness))
    if landing_xy is not None:
        landing_point = pt(landing_xy)

        def draw_landing(overlay):
            marker_size = max(8, int(round(16 * marker_scale)))
            marker_thickness = max(1, int(round(2 * marker_scale)))
            cv2.drawMarker(
                overlay, landing_point, (40, 255, 80),
                cv2.MARKER_TILTED_CROSS, marker_size, marker_thickness)
            cv2.putText(
                overlay, landing_label,
                (landing_point[0] + marker_size // 2,
                 landing_point[1] - marker_size // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 255, 80), 1)

        _blend_marker(panel, marker_alpha, draw_landing)
    if start_xy is not None:
        start_point = pt(start_xy)

        def draw_start(overlay):
            marker_size = max(8, int(round(16 * marker_scale)))
            marker_thickness = max(1, int(round(2 * marker_scale)))
            cv2.drawMarker(
                overlay, start_point, (0, 210, 255),
                cv2.MARKER_TILTED_CROSS, marker_size, marker_thickness)
            cv2.putText(
                overlay, "START",
                (start_point[0] + marker_size // 2,
                 start_point[1] - marker_size // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 210, 255), 1)

        _blend_marker(panel, marker_alpha, draw_start)
    cv2.putText(panel, "top-down (video orientation)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)
    return panel


def draw_side(trail, width=600, height=350, geometry=None,
              start_xyz=None, landing_xyz=None, marker_scale=1.0,
              marker_alpha=1.0):
    geometry = cm.geometry_from_dict(geometry)
    panel = np.full((height, width, 3), 32, np.uint8)
    pad = 32
    world_margin_m = 3.0

    def pt(xz):
        x = int(
            pad + (xz[0] + world_margin_m) /
            (geometry["length_m"] + 2 * world_margin_m) *
            (width - 2 * pad))
        z = int(height - pad - xz[1] / 8.0 * (height - 2 * pad))
        return x, z

    cv2.line(
        panel, pt((-world_margin_m, 0)),
        pt((geometry["length_m"] + world_margin_m, 0)),
        (90, 90, 90), 1)
    cv2.line(
        panel, pt((0, 0)), pt((geometry["length_m"], 0)),
        (180, 180, 180), 1)
    cv2.line(
        panel, pt((geometry["center_x_m"], 0)),
        pt((geometry["center_x_m"], geometry["net_height_m"])),
        (180, 180, 180), 2)
    valid = [p for p in trail if p is not None and -1 <= p[2] <= 12]
    for a, b in zip(valid, valid[1:]):
        cv2.line(panel, pt((a[0], a[2])), pt((b[0], b[2])),
                 (255, 120, 60), 2)
    if valid:
        ball_point = pt((valid[-1][0], valid[-1][2]))
        marker_thickness = max(1, int(round(2 * marker_scale)))
        _blend_marker(
            panel, marker_alpha,
            lambda overlay: cv2.circle(
                overlay, ball_point,
                max(3, int(round(7 * marker_scale))),
                (0, 255, 255), marker_thickness))
    if start_xyz is not None:
        start_point = pt((start_xyz[0], start_xyz[2]))
        _blend_marker(
            panel, marker_alpha,
            lambda overlay: cv2.drawMarker(
                overlay, start_point, (0, 210, 255),
                cv2.MARKER_TILTED_CROSS,
                max(8, int(round(16 * marker_scale))),
                max(1, int(round(2 * marker_scale)))))
    if landing_xyz is not None:
        landing_point = pt((landing_xyz[0], landing_xyz[2]))
        _blend_marker(
            panel, marker_alpha,
            lambda overlay: cv2.drawMarker(
                overlay, landing_point, (40, 255, 80),
                cv2.MARKER_TILTED_CROSS,
                max(8, int(round(16 * marker_scale))),
                max(1, int(round(2 * marker_scale)))))
    cv2.putText(panel, "experimental 3D side view: LOW", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 1)
    return panel


def draw_smooth_uv_trail(frame, trail):
    """Draw the display-only smoothed image-space flight trail."""
    valid = [
        tuple(np.round(point).astype(int))
        for point in trail
        if point is not None and np.all(np.isfinite(point))
    ]
    if len(valid) < 2:
        return
    for a, b in zip(valid, valid[1:]):
        cv2.line(frame, a, b, (210, 80, 255), 2)
    cv2.circle(frame, valid[-1], 5, (210, 80, 255), 1)
    cv2.putText(frame, "smooth 2D flight", (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 80, 255), 2)


def compose_frame(frame, player_snapshot, selected, filtered_uv,
                  last_event, state, timing, xyz, trails,
                  geometry, panel_width):
    annotated = frame.copy()
    for player in player_snapshot:
        x1, y1, x2, y2 = map(int, player["box"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (80, 210, 255), 1)
        cv2.putText(annotated, f"P{player['id']}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 210, 255), 1)
    draw_smooth_uv_trail(annotated, trails.get("smooth_uv", []))
    if selected is not None:
        point = (int(selected["u"]), int(selected["v"]))
        cv2.circle(annotated, point, 6, (0, 255, 255), 2)
    if filtered_uv is not None:
        point = tuple(np.round(filtered_uv).astype(int))
        cv2.drawMarker(annotated, point, (255, 80, 50),
                       cv2.MARKER_CROSS, 12, 2)
    if last_event is not None and \
            timing["frame_idx"] - last_event["frame"] <= 14:
        uv = tuple(np.round(last_event["ball_uv"]).astype(int))
        cv2.circle(annotated, uv, 12, (0, 0, 255), 2)
        cv2.putText(annotated,
                    f"{last_event['kind'].upper()} f{last_event['frame']}",
                    (uv[0] + 12, uv[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 255), 2)

    status = f"f{timing['frame_idx']} {state}  " \
             f"proc={timing['elapsed_ms']:.0f}ms " \
             f"({timing['effective_fps']:.1f}fps)"
    cv2.putText(annotated, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 255) if timing["degraded"] else (0, 220, 0), 2)
    fit_note = trails.get("fit_note")
    confidence = "UNINITIALIZED" if xyz is None and not fit_note else "LOW"
    text3d = f"3D={confidence}"
    if xyz is not None:
        text3d += f" XYZ=({xyz[0]:.1f},{xyz[1]:.1f},{xyz[2]:.1f})"
    cv2.putText(annotated, text3d, (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)
    if fit_note:
        cv2.putText(annotated, fit_note, (10, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

    height, width = frame.shape[:2]
    top_panel = draw_topdown(
        player_snapshot, None if xyz is None else xyz[:2],
        trails["top"], panel_width, 350, geometry,
        landing_xy=trails.get("landing"))
    side_panel = draw_side(trails["side"], panel_width, 350, geometry)
    canvas_h = max(height, 700)
    canvas = np.zeros((canvas_h, width + panel_width, 3), np.uint8)
    canvas[:height, :width] = annotated
    canvas[:350, width:] = top_panel
    canvas[350:700, width:] = side_panel
    return canvas

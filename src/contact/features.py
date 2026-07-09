"""Shared online contact-detection features and classification helpers."""

import cv2
import numpy as np

import court_model as cm


ANGLE_DEG = 35.0      # turning angle that counts as a kink
SPEED_MIN = 10.0      # px/frame; at least one side must move this

# contact classification
PLAYER_STRONG_PX = 25.0
PLAYER_PX = 50.0
PLAYER_LOWER_BODY_REL_Y = 0.72
PLAYER_UPPER_BODY_REL_Y = 0.65
NET_PAD = 25.0
DECEL = 0.6
FLOOR_MARGIN = 3.0
FLOOR_SPEED_GAIN = 1.15

def project(P, pts3d):
    pts = np.atleast_2d(np.asarray(pts3d, float))
    homo = np.hstack([pts, np.ones((len(pts), 1))])
    pr = (P @ homo.T).T
    return pr[:, :2] / pr[:, 2:3]


def net_polygon(P, geometry=None):
    """Projected net quad from fitted calibration geometry."""
    g = cm.geometry_from_dict(geometry)
    net_x = g["center_x_m"]
    width = g["width_m"]
    net_height = g["net_height_m"]
    ys = np.linspace(0, width, 10)
    top = project(P, [(net_x, y, net_height) for y in ys])
    bot = project(P, [(net_x, y, 0.0) for y in ys])
    return np.vstack([top, bot[::-1]]).astype(np.int32)


def box_dist(u, v, box):
    x1, y1, x2, y2 = box
    dx = max(x1 - u, 0, u - x2)
    dy = max(y1 - v, 0, v - y2)
    return float(np.hypot(dx, dy))


def player_box_relative_y(ball, player):
    """Return ball y position within a player box, clamped to [0, 1]."""
    if player is None:
        return None
    _x1, y1, _x2, y2 = map(float, player["box"])
    height = max(y2 - y1, 1e-6)
    rel_y = (float(ball[1]) - y1) / height
    return float(np.clip(rel_y, 0.0, 1.0))


def contact_features_from_vectors(ball, assoc_px, ground_xy, v_in, v_out,
                                  net_poly, geometry=None,
                                  active_flight=False, player=None):
    speed_in = np.linalg.norm(v_in)
    speed_out = np.linalg.norm(v_out)
    speed_ratio = float(speed_out / max(speed_in, 1e-6))
    descending = v_in[1] > 2.0
    rising_after = v_out[1] < -2.0
    same_horizontal = v_in[0] * v_out[0] > 0
    passive = speed_out <= FLOOR_SPEED_GAIN * max(speed_in, 1e-6)
    decel = speed_out < DECEL * max(speed_in, 1e-6)

    x, y = ground_xy
    geom = cm.geometry_from_dict(geometry)
    in_floor_area = (
        -FLOOR_MARGIN <= x <= geom["length_m"] + FLOOR_MARGIN and
        -FLOOR_MARGIN <= y <= geom["width_m"] + FLOOR_MARGIN)

    net_distance = cv2.pointPolygonTest(
        net_poly, (float(ball[0]), float(ball[1])), True)
    near_net = net_distance > -NET_PAD
    near_player = assoc_px is not None and assoc_px <= PLAYER_PX
    strong_near_player = (
        assoc_px is not None and assoc_px <= PLAYER_STRONG_PX)
    rel_y = player_box_relative_y(ball, player)
    lower_body = (
        rel_y is not None and rel_y >= PLAYER_LOWER_BODY_REL_Y and near_player)
    upper_body = (
        rel_y is not None and rel_y <= PLAYER_UPPER_BODY_REL_Y and near_player)
    bounce_signature = (
        descending and rising_after and same_horizontal and in_floor_area)
    floor_bounce = bounce_signature and passive
    weak_floor_bounce = (
        bounce_signature and active_flight and
        not (strong_near_player and not lower_body))

    return {
        "speed_in_px": float(speed_in),
        "speed_out_px": float(speed_out),
        "speed_ratio": speed_ratio,
        "descending": bool(descending),
        "rising_after": bool(rising_after),
        "same_horizontal": bool(same_horizontal),
        "passive": bool(passive),
        "decel": bool(decel),
        "floor_area": bool(in_floor_area),
        "bounce_signature": bool(bounce_signature),
        "floor_bounce": bool(floor_bounce),
        "weak_floor_bounce": bool(weak_floor_bounce),
        "near_net": bool(near_net),
        "net_distance_px": float(net_distance),
        "near_player": bool(near_player),
        "strong_near_player": bool(strong_near_player),
        "player_box_rel_y": rel_y,
        "near_player_lower_body": bool(lower_body),
        "near_player_upper_body": bool(upper_body),
        "assoc_px": None if assoc_px is None else float(assoc_px),
        "active_flight": bool(active_flight),
    }


def classify_from_features(features):
    if features["near_net"] and features["decel"]:
        return "net"
    if features["strong_near_player"] and \
            not features["near_player_lower_body"]:
        return "player"
    if features["floor_bounce"]:
        if features["near_player_upper_body"] and not features["passive"]:
            return "player"
        return "floor"
    if features["weak_floor_bounce"]:
        return "floor"
    if features["near_player"]:
        if features["near_player_lower_body"]:
            return "unknown"
        return "player"
    return "unknown"

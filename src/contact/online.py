"""Online streaming contact detector."""
from collections import deque
import math

import cv2
import numpy as np

import court_model as cm
from contact.features import (ANGLE_DEG, SPEED_MIN, box_dist,
                              classify_from_features,
                              contact_features_from_vectors)


CONTACT_NMS_FRAMES = 5


class OnlineContactDetector:
    """Local-maximum kink detector with delayed confirmation."""

    def __init__(self, Hinv, net_poly, geometry=None):
        self.Hinv = Hinv
        self.net_poly = net_poly
        self.geometry = cm.geometry_from_dict(geometry)
        self.history = deque(maxlen=7)
        self.last_contact_frame = -1000

    def add(self, frame, uv, players, ball_nis, active_flight=False):
        if uv is None:
            return None, False
        self.history.append({
            "frame": frame,
            "uv": np.asarray(uv, float),
            "players": players,
            "nis": ball_nis,
        })
        pending = self._pending_turn()
        if len(self.history) < 7:
            return None, pending

        samples = list(self.history)[-7:]
        neighbor_before = self._turn_at(samples, 2)
        angle = self._turn_at(samples, 3)
        neighbor_after = self._turn_at(samples, 4)
        before, center, after = samples[1], samples[3], samples[5]
        v_in = center["uv"] - before["uv"]
        v_out = after["uv"] - center["uv"]
        speed_in = np.linalg.norm(v_in)
        speed_out = np.linalg.norm(v_out)
        if min(speed_in, speed_out) < 1e-6 or \
                max(speed_in, speed_out) < SPEED_MIN:
            return None, pending
        if angle < ANGLE_DEG or angle < neighbor_before or \
                angle < neighbor_after or \
                center["frame"] - self.last_contact_frame <= CONTACT_NMS_FRAMES:
            return None, pending

        event = self._classify_event(
            center, v_in, v_out, speed_in, speed_out, angle, active_flight)
        self.last_contact_frame = center["frame"]
        return event, False

    def _pending_turn(self):
        if len(self.history) < 3:
            return False
        recent = list(self.history)[-3:]
        incoming = recent[1]["uv"] - recent[0]["uv"]
        outgoing = recent[2]["uv"] - recent[1]["uv"]
        if np.linalg.norm(incoming) <= 2 or np.linalg.norm(outgoing) <= 2:
            return False
        cosine = np.dot(incoming, outgoing) / (
            np.linalg.norm(incoming) * np.linalg.norm(outgoing))
        return math.degrees(math.acos(float(np.clip(cosine, -1, 1)))) > 20

    @staticmethod
    def _turn_at(samples, index):
        incoming = samples[index]["uv"] - samples[index - 2]["uv"]
        outgoing = samples[index + 2]["uv"] - samples[index]["uv"]
        speed_in = np.linalg.norm(incoming)
        speed_out = np.linalg.norm(outgoing)
        if min(speed_in, speed_out) < 1e-6:
            return 0.0
        cosine = np.dot(incoming, outgoing) / (speed_in * speed_out)
        return math.degrees(math.acos(float(np.clip(cosine, -1, 1))))

    def _classify_event(self, center, v_in, v_out, speed_in, speed_out,
                        angle, active_flight):
        uv_center = center["uv"]
        ground = self.Hinv @ np.array([uv_center[0], uv_center[1], 1.0])
        ground_xy = ground[:2] / ground[2]
        nearest = None
        assoc_px = None
        if center["players"]:
            nearest = min(center["players"],
                          key=lambda p: box_dist(*uv_center, p["box"]))
            assoc_px = box_dist(*uv_center, nearest["box"])

        features = contact_features_from_vectors(
            uv_center, assoc_px, ground_xy, v_in, v_out, self.net_poly,
            self.geometry, active_flight=active_flight, player=nearest)
        kind = classify_from_features(features)

        if kind == "net":
            kind = "net"
            anchor = [float(self.geometry["center_x_m"]), float(ground_xy[1])]
        elif kind == "floor":
            kind = "floor"
            anchor = ground_xy.astype(float).tolist()
        elif kind == "player" and nearest is not None:
            kind = "player"
            anchor = list(nearest["court"])
        else:
            kind = "unknown"
            anchor = None

        return {
            "frame": int(center["frame"]),
            "kind": kind,
            "ball_uv": uv_center.astype(float).tolist(),
            "anchor_xy": anchor,
            "player_id": int(nearest["id"])
            if kind == "player" and nearest is not None else None,
            "assoc_px": None if assoc_px is None else float(assoc_px),
            "angle_deg": float(angle),
            "features": features,
            "confidence": "online_delayed_low",
        }

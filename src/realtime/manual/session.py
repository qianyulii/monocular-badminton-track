"""Persistent annotations and flights for the manual trajectory editor."""

import json
from pathlib import Path

import numpy as np

from realtime.manual.fitting import MODEL_NAME, calculate_trajectory


SESSION_VERSION = 1


def _normalise_path(path):
    return str(Path(path).resolve())


class ManualSession:
    """Store detector observations, sparse edits, anchors, and fit results."""

    def __init__(self, path, video, calibration, fps, width, height, P):
        self.path = Path(path)
        self.P = np.asarray(P, float)
        self.dirty = False
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self._validate(video, calibration, fps, width, height, P)
            removed_legacy_points = self._remove_legacy_intermediate_points()
            outdated_fits = self._has_outdated_fits()
            if removed_legacy_points or outdated_fits:
                self._recalculate_existing_fits()
                self.dirty = True
                self.save()
        else:
            self.data = {
                "version": SESSION_VERSION,
                "video": _normalise_path(video),
                "calibration": _normalise_path(calibration),
                "projection_matrix": np.asarray(P, float).tolist(),
                "fps": float(fps),
                "frame_size": [int(width), int(height)],
                "active_flight_index": 0,
                "observations": {},
                "flights": [self._empty_flight(1)],
            }
            self.dirty = True
            self.save()

    def _remove_legacy_intermediate_points(self):
        """Drop obsolete per-frame manual overrides from older sessions."""
        changed = False
        observations = self.data.setdefault("observations", {})
        for key in list(observations):
            record = observations[key]
            if record.get("disabled") is True:
                del observations[key]
                changed = True
                continue
            for field in ("manual_uv_px", "disabled"):
                if field in record:
                    del record[field]
                    changed = True
            if not record:
                del observations[key]
        return changed

    def _recalculate_existing_fits(self):
        """Refresh cached fits after data or trajectory-model migrations."""
        for flight in self.data.get("flights", []):
            if flight.get("fit") is None or \
                    flight.get("start") is None or \
                    flight.get("landing") is None:
                continue
            observations = self.accepted_observations(
                flight["start"]["frame"], flight["landing"]["frame"])
            flight["fit"] = calculate_trajectory(
                flight["start"], flight["landing"], self.data["fps"],
                observations, self.P)

    def _has_outdated_fits(self):
        return any(
            flight.get("fit") is not None
            and flight["fit"].get("model") != MODEL_NAME
            for flight in self.data.get("flights", [])
        )

    @staticmethod
    def _empty_flight(flight_id):
        return {
            "id": int(flight_id),
            "start": None,
            "landing": None,
            "fit": None,
        }

    def _validate(self, video, calibration, fps, width, height, P):
        if int(self.data.get("version", -1)) != SESSION_VERSION:
            raise RuntimeError("unsupported manual session version")
        if self.data.get("video") != _normalise_path(video):
            raise RuntimeError("manual session belongs to a different video")
        if self.data.get("calibration") != _normalise_path(calibration):
            raise RuntimeError(
                "manual session belongs to a different calibration")
        saved_P = np.asarray(self.data.get("projection_matrix"), float)
        if saved_P.shape != (3, 4) or \
                not np.allclose(saved_P, np.asarray(P, float), atol=1e-8):
            raise RuntimeError(
                "manual session projection matrix no longer matches calibration")
        if self.data.get("frame_size") != [int(width), int(height)]:
            raise RuntimeError("manual session frame size does not match video")
        if abs(float(self.data.get("fps", 0.0)) - float(fps)) > 1e-3:
            raise RuntimeError("manual session FPS does not match video")
        if not self.data.get("flights"):
            self.data["flights"] = [self._empty_flight(1)]
        self.data["active_flight_index"] = int(np.clip(
            self.data.get("active_flight_index", 0),
            0, len(self.data["flights"]) - 1))

    @property
    def active_index(self):
        return int(self.data["active_flight_index"])

    @property
    def active_flight(self):
        return self.data["flights"][self.active_index]

    @property
    def flight_count(self):
        return len(self.data["flights"])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.data, indent=2, ensure_ascii=False),
            encoding="utf-8")
        temporary.replace(self.path)
        self.dirty = False

    def record_auto(self, frame_idx, detection):
        if detection is None:
            return
        key = str(int(frame_idx))
        record = self.data["observations"].setdefault(key, {})
        record["auto_uv_px"] = [
            float(detection["u"]), float(detection["v"])]
        record["confidence"] = float(detection.get("conf", 0.0))
        record["source"] = str(detection.get("source", "auto"))
        self.dirty = True

    def replace_auto_observations(
            self, start_frame, end_frame, observations):
        """Replace detector results in a flight while preserving manual edits."""
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        for frame_idx in range(start_frame, end_frame + 1):
            record = self.data["observations"].get(str(frame_idx))
            if record is None:
                continue
            record.pop("auto_uv_px", None)
            record.pop("confidence", None)
            record.pop("source", None)
            if not record:
                del self.data["observations"][str(frame_idx)]
        for item in observations:
            self.record_auto(int(item["frame"]), {
                "u": item["u"],
                "v": item["v"],
                "conf": item.get("confidence", 0.0),
                "source": item.get("source", "auto"),
            })
        self.active_flight["fit"] = None
        self.dirty = True

    def observation(self, frame_idx):
        return self.data["observations"].get(str(int(frame_idx)), {})

    def effective_observation(self, frame_idx):
        record = self.observation(frame_idx)
        if record.get("auto_uv_px") is not None:
            return (
                list(map(float, record["auto_uv_px"])),
                str(record.get("source", "auto")),
            )
        return None, "missing"

    def set_anchor(self, role, frame_idx, uv_px, xyz_m):
        if role not in ("start", "landing"):
            raise ValueError(f"unknown anchor role: {role}")
        anchor = {
            "frame": int(frame_idx),
            "uv_px": list(map(float, uv_px)),
            "xyz_m": list(map(float, xyz_m)),
        }
        self.active_flight[role] = anchor
        self.active_flight["fit"] = None
        self.dirty = True
        self.save()

    def update_anchor_xyz(self, role, xyz_m, uv_px, autosave=True):
        anchor = self.active_flight.get(role)
        if anchor is None:
            raise RuntimeError(f"{role} anchor is not set")
        anchor["xyz_m"] = list(map(float, xyz_m))
        anchor["uv_px"] = list(map(float, uv_px))
        self.active_flight["fit"] = None
        self.dirty = True
        if autosave:
            self.save()

    def accepted_observations(self, start_frame, end_frame):
        observations = []
        for frame_idx in range(int(start_frame), int(end_frame) + 1):
            uv_px, source = self.effective_observation(frame_idx)
            if uv_px is not None:
                record = self.observation(frame_idx)
                observations.append({
                    "frame": frame_idx,
                    "uv_px": uv_px,
                    "source": source,
                    "confidence": float(record.get("confidence", 1.0)),
                })
        return observations

    def calculate_active(self):
        flight = self.active_flight
        if flight.get("start") is None or flight.get("landing") is None:
            raise RuntimeError("set both START and LANDING before calculating")
        observations = self.accepted_observations(
            flight["start"]["frame"], flight["landing"]["frame"])
        flight["fit"] = calculate_trajectory(
            flight["start"], flight["landing"], self.data["fps"],
            observations, self.P)
        self.save()
        return flight["fit"]

    def new_flight(self):
        next_id = max(item["id"] for item in self.data["flights"]) + 1
        self.data["flights"].append(self._empty_flight(next_id))
        self.data["active_flight_index"] = len(self.data["flights"]) - 1
        self.save()

    def previous_flight(self):
        self.data["active_flight_index"] = max(0, self.active_index - 1)
        self.save()

    def next_flight(self):
        self.data["active_flight_index"] = min(
            self.flight_count - 1, self.active_index + 1)
        self.save()

    def delete_active_flight(self):
        if self.flight_count == 1:
            self.data["flights"][0] = self._empty_flight(1)
            self.data["active_flight_index"] = 0
        else:
            del self.data["flights"][self.active_index]
            self.data["active_flight_index"] = min(
                self.active_index, self.flight_count - 1)
        self.save()

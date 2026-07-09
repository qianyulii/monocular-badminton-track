"""Court-space player tracking for the realtime pipeline."""
import numpy as np


PLAYER_GAP_FRAMES = 9
PLAYER_GATE_M = 2.2
COURT_BOUNDS = (-2.5, 20.5, -1.5, 10.5)


class PlayerTracker:
    """Reduced-rate detection and constant-velocity court-space tracking."""

    def __init__(self, Hinv):
        self.Hinv = Hinv
        self.tracks = {}
        self.next_id = 0

    def predict(self, dt):
        for track in self.tracks.values():
            track["court"] = track["court"] + track["velocity"] * dt
            track["missed"] += 1
        self._expire()

    def _expire(self):
        dead = [tid for tid, t in self.tracks.items()
                if t["missed"] > PLAYER_GAP_FRAMES]
        for tid in dead:
            del self.tracks[tid]

    def update(self, boxes, dt):
        observations = []
        xmin, xmax, ymin, ymax = COURT_BOUNDS
        for x1, y1, x2, y2, confidence in boxes:
            feet = np.array([(x1 + x2) / 2.0, y2], float)
            ground = self.Hinv @ np.array([feet[0], feet[1], 1.0])
            court = ground[:2] / ground[2]
            if xmin <= court[0] <= xmax and ymin <= court[1] <= ymax:
                observations.append({
                    "court": court, "box": np.array([x1, y1, x2, y2]),
                    "feet": feet, "conf": confidence,
                })

        candidates = []
        tids = list(self.tracks)
        for ti, tid in enumerate(tids):
            for oi, obs in enumerate(observations):
                distance = np.linalg.norm(
                    self.tracks[tid]["court"] - obs["court"])
                if distance <= PLAYER_GATE_M:
                    candidates.append((distance, ti, oi))
        candidates.sort()
        used_tracks, used_obs = set(), set()
        for _, ti, oi in candidates:
            if ti in used_tracks or oi in used_obs:
                continue
            used_tracks.add(ti)
            used_obs.add(oi)
            track = self.tracks[tids[ti]]
            obs = observations[oi]
            old = track["court"].copy()
            track["court"] = obs["court"]
            track["velocity"] = 0.65 * track["velocity"] + \
                0.35 * ((obs["court"] - old) / max(dt, 1e-6))
            track["box"] = obs["box"]
            track["feet"] = obs["feet"]
            track["missed"] = 0

        for oi, obs in enumerate(observations):
            if oi in used_obs:
                continue
            self.tracks[self.next_id] = {
                "id": self.next_id, "court": obs["court"],
                "velocity": np.zeros(2), "box": obs["box"],
                "feet": obs["feet"], "missed": 0,
            }
            self.next_id += 1
        self._expire()

    def snapshot(self):
        return [{
            "id": int(tid),
            "court": track["court"].astype(float).tolist(),
            "box": track["box"].astype(float).tolist(),
            "feet": track["feet"].astype(float).tolist(),
        } for tid, track in sorted(self.tracks.items())]


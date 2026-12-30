"""From BEV probability maps to tracked agents the planner can use.

Detection: threshold each class map, find connected blobs, and fit a box to each blob
(centre from the blob, heading from its principal axis, size from a class prior).
Tracking: greedy nearest-neighbour association across frames in the world frame,
velocity from smoothed displacement, heading from velocity once the object moves
(which also settles the 180 degree ambiguity of the blob axis).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from avstack.geometry import wrap_angle
from avstack.perception.render import BEVGrid
from avstack.types import Agent

PRIOR = {"vehicle": (4.6, 1.9), "pedestrian": (0.6, 0.6)}
MAX_SPEED = {"pedestrian": 3.0}  # m/s, a brisk run
ACCEL_STD = {"pedestrian": 1.5}  # people change pace gently; their direction is another matter


@dataclass
class Detection:
    kind: str
    x: float  # world frame
    y: float
    yaw: float
    score: float
    std: float = 0.0  # expected position error, m (0 = use the tracker's default)
    cov: Optional[np.ndarray] = None  # full 2x2 position covariance (radar: tight in range, loose across)
    los: Optional[Tuple[float, float, float]] = None  # radar: unit line of sight (ux, uy) and the
    # target's measured velocity along it, m/s


def detect(probs: np.ndarray, grid: BEVGrid, ego_x: float, ego_y: float, ego_yaw: float,
           thr=(0.5, 0.4), min_cells=(3, 1)) -> List[Detection]:
    """probs: (3, nx, ny) sigmoid maps in the ego frame."""
    centers = grid.cell_centers()
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    out = []
    for ci, kind in enumerate(("vehicle", "pedestrian")):
        mask = probs[ci] > thr[ci]
        lab, n = ndimage.label(mask)
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < min_cells[ci]:
                continue
            w = probs[ci][cells[:, 0], cells[:, 1]]
            pts = centers[cells[:, 0], cells[:, 1]]
            ex, ey = (pts * w[:, None]).sum(0) / w.sum()
            yaw_e = 0.0
            if len(cells) >= 4:
                cov = np.cov((pts - [ex, ey]).T, aweights=w)
                evals, evecs = np.linalg.eigh(cov)
                major = evecs[:, np.argmax(evals)]
                yaw_e = float(np.arctan2(major[1], major[0]))
            # Camera depth gets worse with distance, so far detections count for less, and the
            # error is mostly along the line of sight (depth), not across it (bearing).
            r = float(np.hypot(ex, ey))
            std = 0.4 + 0.04 * r
            cov = None
            if r > 1.0:
                ux, uy = (c * ex - s * ey) / r, (s * ex + c * ey) / r
                rot = np.array([[ux, -uy], [uy, ux]])
                cov = rot @ np.diag([(0.4 + 0.06 * r) ** 2, (0.3 + 0.015 * r) ** 2]) @ rot.T
            out.append(Detection(kind, ego_x + c * ex - s * ey, ego_y + s * ex + c * ey,
                                 wrap_angle(yaw_e + ego_yaw), float(w.max()), std, cov=cov))
    return out


class Track:
    """Constant-velocity Kalman filter on [x, y, vx, vy] in the world frame."""

    def __init__(self, id: int, kind: str, x: float, y: float, yaw: float, t: float,
                 pos_std: float, accel_std: float):
        self.id, self.kind, self.yaw = id, kind, yaw
        self.state = np.array([x, y, 0.0, 0.0])
        v0 = 2.0 if kind == "pedestrian" else 25.0  # people start from a walk, not from anything
        self.P = np.diag([pos_std ** 2, pos_std ** 2, v0, v0])
        self.max_speed = MAX_SPEED.get(kind, 60.0)
        self.R = np.eye(2) * pos_std ** 2
        self.q = accel_std ** 2
        self.hits, self.misses, self.last_t = 1, 0, t

    def predict(self, t: float):
        dt = max(t - self.last_t, 0.0)
        self.last_t = t
        if dt == 0.0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + G @ G.T * self.q

    def correct(self, x: float, y: float, std: float = 0.0, cov=None, los=None):
        """Position update; with ``los`` (radar) also the velocity along the line of sight."""
        if cov is not None:
            R = np.asarray(cov, dtype=float)
        else:
            if std > 0:
                self.R = np.eye(2) * std ** 2
            R = self.R
        Hm = np.zeros((2, 4))
        Hm[0, 0] = Hm[1, 1] = 1.0
        z = [x, y]
        if los is not None:
            ux, uy, v = los
            Hm = np.vstack([Hm, [0.0, 0.0, ux, uy]])
            z = [x, y, v]
            R = np.block([[R, np.zeros((2, 1))], [np.zeros((1, 2)), np.array([[0.3 ** 2]])]])
        innov = np.array(z) - Hm @ self.state
        S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.state = self.state + K @ innov
        self.P = (np.eye(4) - K @ Hm) @ self.P
        v = float(np.hypot(self.state[2], self.state[3]))
        if v > self.max_speed:  # depth noise can't make a pedestrian sprint at 7 m/s
            self.state[2:] *= self.max_speed / v

    @property
    def x(self):
        return float(self.state[0])

    @property
    def y(self):
        return float(self.state[1])

    @property
    def speed(self):
        return float(np.hypot(self.state[2], self.state[3]))


@dataclass
class Tracker:
    gate: float = 3.0  # metres
    confirm_hits: int = 2
    max_misses: int = 10
    pos_std: float = 0.5  # expected detection position error, m
    accel_std: float = 3.0  # how hard tracked objects may manoeuvre, m/s^2
    tracks: Dict[int, Track] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, t: float, dets: List[Detection], count_misses: bool = True,
               spawn_beyond: float = 0.0, origin=(0.0, 0.0)) -> None:
        """One frame of detections. A second sensor in the same frame (radar after the cameras)
        calls this again with ``count_misses=False``, so tracks it can't see (pedestrians, cars
        behind us) are not punished, and with ``spawn_beyond`` so it only starts new tracks
        where the cameras can't see (farther than that from ``origin``)."""
        for tr in self.tracks.values():
            tr.predict(t)
        pairs = []
        near_track = set()  # detections inside some track's gate
        for ti, tr in self.tracks.items():
            for di, d in enumerate(dets):
                if d.kind != tr.kind:
                    continue
                dist = np.hypot(d.x - tr.x, d.y - tr.y)
                spread = float(np.sqrt(np.max(np.linalg.eigvalsh(d.cov)))) if d.cov is not None else d.std
                if dist < max(self.gate, 2.5 * spread):  # far, coarse detections get a wider gate
                    pairs.append((dist, ti, di))
                    near_track.add(di)
        used_t, used_d = set(), set()
        for dist, ti, di in sorted(pairs):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, d = self.tracks[ti], dets[di]
            tr.correct(d.x, d.y, d.std, d.cov, d.los)
            if tr.speed > (0.3 if tr.kind == "pedestrian" else 1.5):  # a person's blob has no useful axis
                tr.yaw = float(np.arctan2(tr.state[3], tr.state[2]))
            else:  # blob axis, flipped to stay near the last heading
                tr.yaw = d.yaw if abs(wrap_angle(d.yaw - tr.yaw)) < np.pi / 2 else wrap_angle(d.yaw + np.pi)
            tr.hits += 1
            tr.misses = 0
        for ti, tr in list(self.tracks.items()):
            if ti not in used_t and count_misses:
                tr.misses += 1
                if tr.misses > self.max_misses:
                    del self.tracks[ti]
        for di, d in enumerate(dets):
            if di not in used_d:
                if di in near_track:
                    continue  # a second return from an object we already track, not a new object
                if spawn_beyond and np.hypot(d.x - origin[0], d.y - origin[1]) < spawn_beyond:
                    continue
                tr = Track(self._next_id, d.kind, d.x, d.y, d.yaw, t, d.std or self.pos_std,
                           ACCEL_STD.get(d.kind, self.accel_std))
                if d.los is not None:  # start with the measured closing speed instead of zero
                    ux, uy, v = d.los
                    tr.state[2:] = [v * ux, v * uy]
                    tr.P[2, 2] = tr.P[3, 3] = 4.0
                self.tracks[self._next_id] = tr
                self._next_id += 1

    def agents(self) -> List[Agent]:
        out = []
        for tr in self.tracks.values():
            if tr.hits < self.confirm_hits:
                continue
            length, width = PRIOR[tr.kind]
            speed = tr.speed if tr.speed > 0.7 else 0.0
            out.append(Agent(tr.id, tr.kind, tr.x, tr.y, tr.yaw, speed, length, width))
        return out

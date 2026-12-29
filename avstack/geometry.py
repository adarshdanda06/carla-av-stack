"""Polyline routes and oriented-box geometry."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class Polyline:
    """A densely sampled path with arc length. Used for routes and lanes."""

    def __init__(self, xy: np.ndarray, spacing: float = 0.5):
        xy = np.asarray(xy, dtype=float)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(int(s[-1] / spacing) + 1, 2)
        s_new = np.linspace(0.0, s[-1], n)
        self.xy = np.stack([np.interp(s_new, s, xy[:, 0]), np.interp(s_new, s, xy[:, 1])], axis=1)
        self.s = s_new
        d = np.gradient(self.xy, axis=0)
        self.yaw = np.arctan2(d[:, 1], d[:, 0])
        self.length = float(s_new[-1])

    def project(self, x: float, y: float, hint: int = None, window: int = 200) -> Tuple[float, float, int]:
        """Return (arc length s, signed lateral offset d, index). d > 0 is left of the path."""
        if hint is None:
            lo, hi = 0, len(self.xy)
        else:
            lo, hi = max(hint - window // 4, 0), min(hint + window, len(self.xy))
        pts = self.xy[lo:hi]
        i = lo + int(np.argmin(np.sum((pts - [x, y]) ** 2, axis=1)))
        dx, dy = x - self.xy[i, 0], y - self.xy[i, 1]
        c, s_ = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        along = dx * c + dy * s_
        lat = -dx * s_ + dy * c
        s_val = float(np.clip(self.s[i] + along, 0.0, self.length))
        return s_val, float(lat), i

    def point_at(self, s: float) -> Tuple[float, float, float]:
        s = float(np.clip(s, 0.0, self.length))
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        i = min(int(np.searchsorted(self.s, s)), len(self.s) - 1)
        return float(x), float(y), float(self.yaw[i])

    def offset(self, d: float) -> np.ndarray:
        """Points shifted d metres to the left (a parallel lane)."""
        n = np.stack([-np.sin(self.yaw), np.cos(self.yaw)], axis=1)
        return self.xy + d * n

    def slice(self, s0: float, s1: float) -> np.ndarray:
        mask = (self.s >= s0) & (self.s <= s1)
        pts = self.xy[mask]
        if len(pts) < 2:
            a, b = self.point_at(s0), self.point_at(s1)
            pts = np.array([a[:2], b[:2]])
        return pts


def box_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2, width / 2
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + [x, y]


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test for two convex quads (4x2 corner arrays)."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True

"""Forward radar: a simulated sensor and the code that turns its points into detections.

Cameras alone see about 45 m in this stack, but turning across or passing through an
oncoming lane needs 70 to 150 m of view. Production cars cover that with radar, which
measures range and closing speed well and bearing poorly. CARLA has the same sensor
(`sensor.other.radar`): each point is (depth, azimuth, altitude, velocity), where velocity
is the speed toward or away from the sensor.

`RadarSim` makes those points from the toy world: a few returns per vehicle, misses that
get likelier with range, nearer cars hiding farther ones on the same bearing, and roadside
clutter. `radar_detections` is what the stack runs, here and in CARLA: cluster the points,
drop returns that are off the road, and hand the tracker one detection per cluster with a
range/bearing error ellipse and a measured closing speed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from avstack.geometry import Polyline
from avstack.perception.bev_perception import Detection


@dataclass
class RadarConfig:
    range_m: float = 150.0
    half_fov: float = np.radians(22.5)  # CARLA horizontal_fov = 45
    range_std: float = 0.3  # m
    az_std: float = np.radians(0.8)
    vel_std: float = 0.15  # m/s, radial
    p_detect_near: float = 0.95  # chance a vehicle returns at least one point, near and far
    p_detect_far: float = 0.75


@dataclass
class RadarPoint:
    depth: float
    azimuth: float  # rad, + to the left of the sensor axis
    velocity: float  # m/s along the line of sight, negative = closing


class RadarSim:
    """Points from ground-truth vehicles, the way a front bumper radar would see them."""

    def __init__(self, cfg: RadarConfig = None, seed: int = 0, roadside: np.ndarray = None):
        """``roadside``: (N, 2) world positions of fixed objects beside the road (poles, signs,
        guard rail posts). They return like any stationary target and must be rejected as
        clutter by the receiving side."""
        self.cfg = cfg or RadarConfig()
        self.rng = np.random.default_rng(seed + 4242)
        self.roadside = np.zeros((0, 2)) if roadside is None else np.asarray(roadside, dtype=float)

    def scan(self, ego, agents) -> List[RadarPoint]:
        c, rng = self.cfg, self.rng
        cy, sy = np.cos(ego.yaw), np.sin(ego.yaw)
        evx, evy = ego.speed * cy, ego.speed * sy
        targets = []
        for a in agents:
            if a.kind == "pedestrian":
                continue  # weak return; the cameras handle pedestrians
            dx, dy = a.x - ego.x, a.y - ego.y
            fx, fy = cy * dx + sy * dy, -sy * dx + cy * dy  # ego frame
            r = float(np.hypot(fx, fy))
            az = float(np.arctan2(fy, fx))
            if r < 1.0 or r > c.range_m or abs(az) > c.half_fov:
                continue
            half_width = 0.5 * max(a.width, 1.5) / r  # angular half size
            targets.append((r, az, half_width, a))
        targets.sort(key=lambda t: t[0])
        pts: List[RadarPoint] = []
        shadows = []  # (az, half_width) of nearer targets
        for r, az, hw, a in targets:
            if any(abs(az - saz) < 0.7 * shw for saz, shw in shadows):
                shadows.append((az, hw))
                continue  # mostly hidden behind a nearer car
            shadows.append((az, hw))
            p = c.p_detect_near + (c.p_detect_far - c.p_detect_near) * r / c.range_m
            if rng.random() > p:
                continue
            ux, uy = (a.x - ego.x) / r, (a.y - ego.y) / r
            vr = (a.speed * np.cos(a.yaw) - evx) * ux + (a.speed * np.sin(a.yaw) - evy) * uy
            for _ in range(int(rng.integers(1, 4))):  # a few returns spread over the body
                pts.append(RadarPoint(r + rng.normal(0, c.range_std) + rng.uniform(-0.5, 1.5),
                                      az + rng.normal(0, c.az_std) + rng.uniform(-hw, hw) * 0.6,
                                      float(vr + rng.normal(0, c.vel_std))))
        for px, py in self.roadside:
            dx, dy = px - ego.x, py - ego.y
            fx, fy = cy * dx + sy * dy, -sy * dx + cy * dy
            r, az = float(np.hypot(fx, fy)), float(np.arctan2(fy, fx))
            if r < 2.0 or r > c.range_m or abs(az) > c.half_fov or rng.random() > 0.5:
                continue
            vr = -(evx * dx + evy * dy) / r  # stationary: closing at the ego's speed along the line of sight
            pts.append(RadarPoint(r + rng.normal(0, c.range_std), az + rng.normal(0, c.az_std),
                                  float(vr + rng.normal(0, c.vel_std))))
        return pts


def road_points(route: Polyline, lane_offsets: Sequence[float], extra: Sequence[Polyline] = (),
                spacing: float = 1.0) -> np.ndarray:
    """Centre-line points of every lane the stack knows about, for the off-road clutter test.
    In CARLA the same list comes from the map's waypoints."""
    step = max(int(round(spacing / 0.5)), 1)
    pts = [route.offset(d)[::step] for d in lane_offsets]
    pts += [r.xy[::step] for r in extra]
    return np.vstack(pts)


def _cluster(points: Sequence[RadarPoint], eps_r=2.5, eps_az=np.radians(2.0), eps_v=1.0):
    """Greedy clustering on (range, bearing, speed); returns lists of point indices."""
    order = sorted(range(len(points)), key=lambda i: points[i].depth)
    clusters: List[List[int]] = []
    for i in order:
        p = points[i]
        for cl in clusters:
            q = points[cl[0]]
            if abs(p.depth - q.depth) < eps_r and abs(p.azimuth - q.azimuth) < max(eps_az, 2.0 / max(q.depth, 1.0)) \
                    and abs(p.velocity - q.velocity) < eps_v:
                cl.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def radar_detections(points: Sequence[RadarPoint], ego, road_pts: np.ndarray, cfg: RadarConfig = None,
                     max_offroad: float = 2.5, min_range: float = 0.0) -> List[Detection]:
    """Cluster radar points into vehicle detections in the world frame.

    ``road_pts`` (N, 2) are points along the lane centre lines (the route, its neighbour lanes
    and any crossing roads, see ``road_points``); clusters farther than ``max_offroad`` from all of them are treated as clutter. Each
    detection carries a 2x2 position covariance (tight in range, loose across) and the
    target's velocity along the line of sight, which the tracker fuses directly, so a far
    car's closing speed is known within a few frames instead of being differentiated out of
    noisy positions.
    """
    cfg = cfg or RadarConfig()
    cy, sy = np.cos(ego.yaw), np.sin(ego.yaw)
    out: List[Detection] = []
    for cl in _cluster(points):
        r = float(np.mean([points[i].depth for i in cl]))
        az = float(np.mean([points[i].azimuth for i in cl]))
        vr = float(np.mean([points[i].velocity for i in cl]))
        if r < min_range:
            continue
        fx, fy = r * np.cos(az), r * np.sin(az)
        wx, wy = ego.x + cy * fx - sy * fy, ego.y + sy * fx + cy * fy
        if np.min(np.hypot(road_pts[:, 0] - wx, road_pts[:, 1] - wy)) > max_offroad:
            continue
        ux, uy = (wx - ego.x) / r, (wy - ego.y) / r
        # error ellipse: range_std along the line of sight, r*az_std across it
        sr = cfg.range_std + 0.5
        sa = r * cfg.az_std * 1.5 + 0.3
        rot = np.array([[ux, -uy], [uy, ux]])
        cov = rot @ np.diag([sr ** 2, sa ** 2]) @ rot.T
        # the target's own velocity along the line of sight (add back the ego's share)
        v_along = vr + ego.speed * (cy * ux + sy * uy)
        yaw = float(np.arctan2(uy, ux)) if v_along >= 0 else float(np.arctan2(-uy, -ux))
        out.append(Detection("vehicle", wx, wy, yaw, 0.9, std=float(np.sqrt(max(sr, sa) * min(sr, sa))),
                             cov=cov, los=(ux, uy, v_along)))
    return out

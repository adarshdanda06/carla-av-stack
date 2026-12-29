"""Leaderboard-style scoring for closed-loop runs.

Follows the CARLA Leaderboard 2.0 rules: driving score = route completion x infraction
penalty, where each infraction multiplies the penalty by its coefficient, and driving
off-road removes that share of the route from completion. Bench2Drive uses the same
driving score, plus success rate, efficiency and comfort.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from avstack.geometry import box_corners, boxes_overlap

PENALTY = {
    "collision_pedestrian": 0.50,
    "collision_vehicle": 0.60,
    "collision_static": 0.65,
    "red_light": 0.70,
    "stop_sign": 0.80,
    "scenario_timeout": 0.70,
}


@dataclass
class InfractionMonitor:
    route_length: float
    road_left: float
    road_right: float
    blocked_after: float = 30.0  # s at a standstill before the run is ended (CARLA uses 180)
    infractions: List[Dict] = field(default_factory=list)
    _hit_ids: Set[int] = field(default_factory=set)
    _lights_run: Set[int] = field(default_factory=set)
    max_s: float = 0.0
    offroad_dist: float = 0.0
    _last_s: float = None
    _still_since: float = None
    blocked: bool = False
    goal_tolerance: float = 5.0  # the route counts as done this close to its end, m

    @property
    def goal_s(self) -> float:
        return self.route_length - self.goal_tolerance

    def update(self, t: float, ego, ego_s: float, ego_d: float, agents, lights) -> None:
        if self._last_s is not None and ego_s > self._last_s:
            ds = ego_s - self._last_s
            if ego_d > self.road_left or ego_d < -self.road_right:
                self.offroad_dist += ds
        self.max_s = max(self.max_s, ego_s)
        prev_nose = None if self._last_s is None else self._last_s + ego.length / 2
        self._last_s = ego_s

        ec = box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)
        for a in agents:
            if a.id in self._hit_ids:
                continue
            if boxes_overlap(ec, box_corners(a.x, a.y, a.yaw, a.length, a.width)):
                self._hit_ids.add(a.id)
                kind = {"pedestrian": "collision_pedestrian", "static": "collision_static"}.get(a.kind, "collision_vehicle")
                self.infractions.append({"t": round(t, 2), "type": kind, "agent": a.id, "ego_speed": round(ego.speed, 2)})

        nose = ego_s + ego.length / 2
        for i, l in enumerate(lights):
            if i in self._lights_run or prev_nose is None:
                continue
            if l.state == "red" and prev_nose < l.stop_s <= nose:
                self._lights_run.add(i)
                self.infractions.append({"t": round(t, 2), "type": "red_light", "light": i})

        if ego.speed < 0.1:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since > self.blocked_after:
                self.blocked = True
        else:
            self._still_since = None

    def score(self) -> Dict:
        rc = 100.0 * min(self.max_s / self.goal_s, 1.0)
        rc_eff = max(0.0, rc - 100.0 * self.offroad_dist / self.goal_s)
        penalty = 1.0
        for inf in self.infractions:
            penalty *= PENALTY.get(inf["type"], 1.0)
        return {
            "route_completion": round(rc, 2),
            "route_completion_offroad_adjusted": round(rc_eff, 2),
            "infraction_penalty": round(penalty, 4),
            "driving_score": round(rc_eff * penalty, 2),
            "success": bool(rc >= 99.0 and not self.infractions),
            "infractions": list(self.infractions),
            "offroad_m": round(self.offroad_dist, 2),
            "blocked": self.blocked,
        }


def comfort_stats(speeds: np.ndarray, yaws: np.ndarray, dt: float) -> Dict:
    """Max |jerk|, max lateral acceleration and mean speed of the ego."""
    if len(speeds) < 4:
        return {"max_jerk": 0.0, "max_lat_accel": 0.0, "mean_speed": float(np.mean(speeds) if len(speeds) else 0)}
    acc = np.gradient(speeds, dt)
    acc = np.convolve(acc, np.ones(5) / 5, mode="same")  # 0.25 s smoothing, like an IMU filter
    jerk = np.gradient(acc, dt)
    yaw_rate = np.gradient(np.unwrap(yaws), dt)
    lat = speeds * yaw_rate
    return {
        "max_jerk": round(float(np.max(np.abs(jerk[2:-2]))), 2),
        "max_lat_accel": round(float(np.max(np.abs(lat))), 2),
        "mean_speed": round(float(np.mean(speeds)), 2),
    }

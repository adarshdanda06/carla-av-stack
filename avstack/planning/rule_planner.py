"""Rule-based planner: follow the route, keep a safe gap, obey lights, slow for curves.

This is the baseline that learned and optimisation-based planners get compared against.
Speed comes from the Intelligent Driver Model (IDM) with the nearest conflicting object
as the "lead". An object counts as conflicting if its predicted trajectory enters the
ego's corridor before the ego would have driven past that spot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from avstack.geometry import Polyline, wrap_angle
from avstack.types import EgoState, Observation, Plan, PredictedTrajectory


@dataclass
class IDMParams:
    a_max: float = 2.0  # comfortable acceleration, m/s^2
    b_comf: float = 3.0  # comfortable braking, m/s^2
    b_max: float = 8.0  # emergency braking limit, m/s^2
    s0: float = 3.0  # standstill gap, m
    T: float = 1.4  # time headway, s
    delta: float = 4.0


def idm_accel(v: float, v0: float, gap: Optional[float], v_lead: float, p: IDMParams) -> float:
    v0 = max(v0, 0.1)
    free = 1.0 - (v / v0) ** p.delta
    if gap is None:
        return float(np.clip(p.a_max * free, -p.b_max, p.a_max))
    s_star = p.s0 + max(0.0, v * p.T + v * (v - v_lead) / (2 * np.sqrt(p.a_max * p.b_comf)))
    gap = max(gap, 0.1)
    a = p.a_max * (free - (s_star / gap) ** 2)
    return float(np.clip(a, -p.b_max, p.a_max))


@dataclass
class PlannerConfig:
    lookahead: float = 40.0  # path length handed to the controller, m
    curve_lookahead: float = 50.0
    a_lat_max: float = 2.5  # lateral acceleration limit for curve speed, m/s^2
    corridor_margin: float = 0.4  # extra half-width around the ego's footprint, m
    conflict_buffer: float = 6.0  # m beyond the ego's nose that still counts as a conflict
    min_rollout_speed: float = 3.0  # ego speed assumed when checking future conflicts
    use_prediction: bool = True  # False: only objects already in the corridor count
    ped_caution_dist: float = 35.0  # look this far ahead for pedestrians near the road, m
    ped_caution_lat: float = 5.5  # ... within this lateral distance of the route centre, m
    ped_caution_speed: float = 7.0  # and pass them no faster than this, m/s


class RulePlanner:
    def __init__(self, route: Polyline, cfg: PlannerConfig = None, idm: IDMParams = None):
        self.route = route
        self.cfg = cfg or PlannerConfig()
        self.idm = idm or IDMParams()
        self._hint = 0
        self._curve_speed = self._precompute_curve_speed()

    def _precompute_curve_speed(self) -> np.ndarray:
        dyaw = np.gradient(np.unwrap(self.route.yaw))
        ds = np.gradient(self.route.s)
        kappa = np.abs(dyaw / np.maximum(ds, 1e-6))
        kappa = np.convolve(kappa, np.ones(5) / 5, mode="same")  # light smoothing
        return np.sqrt(self.cfg.a_lat_max / np.maximum(kappa, 1e-4))

    # ---- speed limits -------------------------------------------------------
    def _speed_cap(self, s_ego: float, limit: float) -> float:
        """Highest speed that still lets us slow down in time for curves ahead."""
        mask = (self.route.s >= s_ego) & (self.route.s <= s_ego + self.cfg.curve_lookahead)
        if not np.any(mask):
            return limit
        v_curve = np.minimum(self._curve_speed[mask], limit)
        dist = self.route.s[mask] - s_ego
        reachable = np.sqrt(v_curve ** 2 + 2 * self.idm.b_comf * dist)
        return float(min(limit, reachable.min()))

    def _pedestrian_cap(self, obs: Observation, s_ego: float) -> float:
        """Slow down near pedestrians who are close to the road, even if not on a collision
        course yet: people change direction faster than any prediction can follow."""
        cap = float("inf")
        for a in obs.agents:
            if a.kind != "pedestrian":
                continue
            s, d, _ = self.route.project(a.x, a.y, hint=self._hint, window=400)
            ahead = s - s_ego
            if 0.0 < ahead < self.cfg.ped_caution_dist and abs(d) < self.cfg.ped_caution_lat:
                # comfortable deceleration down to the caution speed at the pedestrian
                reach = np.sqrt(self.cfg.ped_caution_speed ** 2 + 2 * self.idm.b_comf * max(ahead - 5.0, 0.0))
                cap = min(cap, reach)
        return cap

    # ---- conflicts with other agents ---------------------------------------
    def _lead_from_predictions(self, ego: EgoState, s_ego: float, preds: List[PredictedTrajectory],
                               path: Polyline = None) -> Tuple[Optional[float], float, Optional[int]]:
        """Nearest conflicting object along ``path`` (the route if None): gap, speed along path, id."""
        path = path or self.route
        hint = self._hint if path is self.route else None
        best_gap, best_v, best_id = None, 0.0, None
        half_corr = ego.width / 2 + self.cfg.corridor_margin
        v_roll = max(ego.speed, self.cfg.min_rollout_speed)
        for p in preds:
            a = p.agent
            if self._already_in_path(ego, a):
                continue  # stopping here would block its lane: keep going and clear it
            times = np.concatenate([[0.0], p.times]) if self.cfg.use_prediction else np.array([0.0])
            xy = np.vstack([[a.x, a.y], p.xy]) if self.cfg.use_prediction else np.array([[a.x, a.y]])
            yaws = np.concatenate([[a.yaw], p.yaw]) if self.cfg.use_prediction else np.array([a.yaw])
            for t, (x, y), yaw in zip(times, xy, yaws):
                s, d, _ = path.project(x, y, hint=hint, window=400)
                if s <= s_ego or s > s_ego + 80.0 or s >= path.length - 0.01:
                    continue
                _, _, ryaw = path.point_at(s)
                rel = wrap_angle(yaw - ryaw)
                half_lat = 0.5 * (abs(a.width * np.cos(rel)) + abs(a.length * np.sin(rel)))
                half_lon = 0.5 * (abs(a.length * np.cos(rel)) + abs(a.width * np.sin(rel)))
                if abs(d) > half_corr + half_lat:
                    continue
                # A future intrusion only matters if we would be there by then.
                if t > 0.0 and s_ego + v_roll * t + ego.length / 2 + self.cfg.conflict_buffer < s - half_lon:
                    continue
                gap = s - s_ego - ego.length / 2 - half_lon
                v_along = max(0.0, a.speed * np.cos(rel))
                if best_gap is None or gap < best_gap:
                    best_gap, best_v, best_id = gap, v_along, a.id
                break  # earliest conflict of this agent is enough
        return best_gap, best_v, best_id

    @staticmethod
    def _already_in_path(ego: EgoState, a) -> bool:
        """True if the ego already sits in the lane of a crossing agent that is heading at it.
        Once committed to a crossing, the safe move is to clear the lane, not to stop in it."""
        if a.kind == "pedestrian" or a.speed < 1.0:
            return False
        if abs(wrap_angle(a.yaw - ego.yaw)) < np.radians(35):
            return False  # same direction: an ordinary lead or follower
        c, s = np.cos(a.yaw), np.sin(a.yaw)
        dx, dy = ego.x - a.x, ego.y - a.y
        ahead, side = c * dx + s * dy, -s * dx + c * dy
        return ahead > 0 and abs(side) < (a.width / 2 + ego.width / 2 + 0.3) and ego.speed > 0.5

    def _lead_from_lights(self, obs: Observation, s_ego: float) -> Optional[float]:
        nose = s_ego + obs.ego.length / 2
        best = None
        for light in obs.lights:
            dist = light.stop_s - nose
            if dist < -0.5:
                continue  # already past this stop line
            must_stop = light.state == "red"
            if light.state == "yellow":
                # Stop for yellow only if we can do it comfortably.
                must_stop = obs.ego.speed ** 2 / (2 * max(dist, 0.1)) < self.idm.b_comf
            if must_stop and (best is None or dist < best):
                best = max(dist, 0.0)
        return best

    # ---- main entry ---------------------------------------------------------
    def plan(self, obs: Observation, preds: List[PredictedTrajectory], dt: float) -> Plan:
        ego = obs.ego
        s_ego, _, self._hint = self.route.project(ego.x, ego.y, hint=self._hint)
        v_ped = self._pedestrian_cap(obs, s_ego)
        v_cap = min(self._speed_cap(s_ego, obs.speed_limit), v_ped)

        gap, v_lead, lead_id = self._lead_from_predictions(ego, s_ego, preds)
        reason = "cruise" if v_cap >= obs.speed_limit - 0.1 else ("pedestrian_caution" if v_cap == v_ped else "curve")
        light_gap = self._lead_from_lights(obs, s_ego)
        if light_gap is not None and (gap is None or light_gap < gap):
            gap, v_lead, reason = light_gap + self.idm.s0 * 0.5, 0.0, "red_light"
        elif gap is not None:
            reason = f"yield_to_{lead_id}"

        a = idm_accel(ego.speed, v_cap, gap, v_lead, self.idm)
        target_speed = max(0.0, min(v_cap, ego.speed + a * 0.3))
        path = self.route.slice(max(s_ego - 2.0, 0.0), s_ego + self.cfg.lookahead)
        return Plan(path_xy=path, target_speed=target_speed, target_accel=a, reason=reason, lead_gap=gap)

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

from avstack.geometry import Polyline, box_corners, wrap_angle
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
    crossing_margin: float = 0.6  # extra lateral clearance from a crossing car's lane, m
    crossing_time_margin: float = 2.0  # we must clear its lane this long before it arrives, s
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
        self.crossing_lanes = []  # Polylines of crossing lanes from the map, in their driving direction
        self.sensor_range = float("inf")  # how far perception can see, m
        self.radar_cone = None  # (range m, half angle rad) of a forward radar, if fitted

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
            if self._is_crossing(ego, a):
                continue  # handled by gap acceptance in _crossing_gap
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
    def _is_crossing(ego: EgoState, a) -> bool:
        """A moving vehicle whose heading cuts across ours (junction traffic)."""
        return a.kind != "pedestrian" and a.speed >= 1.0 and abs(wrap_angle(a.yaw - ego.yaw)) >= np.radians(35)

    @staticmethod
    def _time_to_cover(dist: float, v0: float, v_max: float, a: float) -> float:
        """Seconds to drive ``dist`` starting at v0, accelerating at ``a`` up to v_max."""
        if dist <= 0:
            return 0.0
        v_max = max(v_max, 0.5)
        if v0 >= v_max:
            return dist / v_max
        d_acc = (v_max ** 2 - v0 ** 2) / (2 * a)
        if dist <= d_acc:
            return (-v0 + np.sqrt(v0 ** 2 + 2 * a * dist)) / a
        return (v_max - v0) / a + (dist - d_acc) / v_max

    def _phantoms(self, ego: EgoState, speed: float):
        """Occlusion-aware gap acceptance: on each crossing lane, assume an unseen car just
        beyond what our sensors can see, driving at the speed limit toward our path. With
        ground truth (infinite range) there are none; with a short-range camera the car waits."""
        if not np.isfinite(self.sensor_range):
            return []
        from avstack.types import Agent
        out = []
        for k, lane in enumerate(self.crossing_lanes):
            dist = np.hypot(lane.xy[:, 0] - ego.x, lane.xy[:, 1] - ego.y)
            i_near = int(np.argmin(dist))
            if dist[i_near] > 40.0:
                continue  # this crossing is not close yet
            seen = dist < self.sensor_range
            if self.radar_cone is not None:
                rr, half = self.radar_cone
                bearing = np.arctan2(lane.xy[:, 1] - ego.y, lane.xy[:, 0] - ego.x) - ego.yaw
                bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
                seen |= (dist < rr) & (np.abs(bearing) < half)
            upstream = np.where((np.arange(len(dist)) < i_near) & ~seen)[0]
            if len(upstream) == 0:
                continue  # we can see the whole approach
            i = int(upstream[-1])
            out.append(Agent(-1000 - k, "vehicle", float(lane.xy[i, 0]), float(lane.xy[i, 1]),
                             float(lane.yaw[i]), max(speed, 8.0), 4.6, 1.9))
        return out

    def _snap_to_lane(self, a):
        """Map matching: put a crossing vehicle on the centre of the crossing lane it is in.

        Far tracks (radar at 80 m and more) can be a metre or more off sideways. Without this,
        that noise moves where its lane seems to start, and a car stopped 2 m short of the
        lane can suddenly look like it is already inside it and drive on."""
        if a.kind == "pedestrian" or not self.crossing_lanes:
            return a
        best = None
        for lane in self.crossing_lanes:
            d = np.hypot(lane.xy[:, 0] - a.x, lane.xy[:, 1] - a.y)
            i = int(np.argmin(d))
            if d[i] < 3.0 and (best is None or d[i] < best[0]):
                best = (d[i], lane, i)
        if best is None:
            return a
        _, lane, i = best
        yaw = float(lane.yaw[i])
        if np.cos(a.yaw - yaw) < 0 and a.speed > 1.0:
            return a  # going against the lane's direction; leave it as tracked
        from dataclasses import replace
        return replace(a, x=float(lane.xy[i, 0]), y=float(lane.xy[i, 1]), yaw=yaw)

    def _crossing_gap(self, ego: EgoState, s_ego: float, agents, v_cap: float) -> Optional[float]:
        """Gap acceptance for crossing traffic.

        For each crossing vehicle, find the stretch of our route [s_in, s_out] where our body
        would overlap its lane. If we are already inside that stretch we keep going and clear it.
        Otherwise we go only if we can clear it with a safety margin before the vehicle arrives,
        or if it will be gone before we get there; if not, we stop short of s_in.
        Returns the gap to the nearest stopping point, or None.
        """
        best = None
        agents = [self._snap_to_lane(a) for a in agents] + self._phantoms(ego, v_cap)
        sl = slice(max(self._hint - 10, 0), min(self._hint + 200, len(self.route.s)))
        pts, ss, yaws = self.route.xy[sl], self.route.s[sl], self.route.yaw[sl]
        nose = s_ego + ego.length / 2
        for a in agents:
            if not self._is_crossing(ego, a):
                continue
            c, s = np.cos(a.yaw), np.sin(a.yaw)
            rel = np.abs(np.sin(yaws - a.yaw))
            reach = 0.5 * (ego.length * rel + ego.width * np.sqrt(1 - rel ** 2))
            side = -s * (pts[:, 0] - a.x) + c * (pts[:, 1] - a.y)
            inside = np.abs(side) < a.width / 2 + reach + self.cfg.crossing_margin
            if not inside.any():
                continue
            idx = np.where(inside)[0]
            s_in, s_out = ss[idx[0]], ss[idx[-1]]
            along = c * (pts[idx, 0] - a.x) + s * (pts[idx, 1] - a.y)
            if along.max() < -a.length:
                continue  # it has already crossed our path
            if nose >= s_in - 0.5 and s_ego - ego.length / 2 <= s_out:
                continue  # committed: clear the lane
            v_a = max(a.speed, 0.1)
            t_arrive = max(along.min(), 0.0) / v_a
            t_gone = (along.max() + a.length) / v_a
            t_clear = self._time_to_cover(s_out + ego.length / 2 - s_ego, ego.speed, v_cap, self.idm.a_max)
            t_reach = self._time_to_cover(s_in - nose, ego.speed, v_cap, self.idm.a_max)
            if t_clear + self.cfg.crossing_time_margin < t_arrive or t_gone + 0.5 < t_reach:
                continue  # safe gap, or it will be gone before we get there
            gap = s_in - nose - 2.0  # stop 2 m short of its lane
            if best is None or gap < best:
                best = gap
        ped = self._pedestrian_yield(ego, s_ego, agents) if self.cfg.use_prediction else None  # extrapolates motion
        if ped is not None and (best is None or ped < best):
            best = ped
        return best

    def _pedestrian_yield(self, ego: EgoState, s_ego: float, agents) -> Optional[float]:
        """Gap acceptance for people stepping into the road.

        Uses only the sideways part of a pedestrian's motion relative to the route. Camera depth
        drift shows up as fake motion along the line of sight, which for a person ahead is
        along the road, so the track's heading can say "walking along the kerb" while the person
        is in fact crossing. The sideways part is measured well. Anyone moving toward our path
        who would be in it when we get there makes us stop short of them."""
        best = None
        nose = s_ego + ego.length / 2
        half = ego.width / 2 + 1.0  # our corridor plus a metre
        for a in agents:
            if a.kind != "pedestrian":
                continue
            s, d, i = self.route.project(a.x, a.y, hint=self._hint, window=400)
            ahead = s - nose
            if not (-1.0 < ahead < 45.0) or abs(d) > self.cfg.ped_caution_lat + 1.0:
                continue
            ryaw = float(self.route.yaw[i])
            vd = a.speed * np.sin(a.yaw - ryaw)  # + = moving left
            inside = abs(d) < half
            toward = d * vd < 0 and abs(vd) > 0.4
            if not inside and not toward:
                continue
            if inside:
                t_in, t_out = 0.0, (half + abs(d)) / max(abs(vd), 0.5)
            else:
                t_in = (abs(d) - half) / abs(vd)
                t_out = (abs(d) + half) / abs(vd)
            v = max(ego.speed, 0.5)
            t_front = max(ahead, 0.0) / v  # our nose reaches them
            t_tail = (ahead + ego.length) / v  # our tail is past them
            if t_tail + 1.0 < t_in or t_front > t_out + 1.0:
                continue  # we are past before they arrive, or they are across before we get there
            gap = ahead - 3.0
            if best is None or gap < best:
                best = gap
        return best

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
        cross = self._crossing_gap(ego, s_ego, obs.agents, v_cap)
        if cross is not None and (gap is None or cross < gap):
            gap, v_lead, lead_id = cross + self.idm.s0, 0.0, "crossing"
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

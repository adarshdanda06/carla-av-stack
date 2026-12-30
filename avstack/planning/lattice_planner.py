"""Lattice planner: picks a lane and a lane-change shape, then reuses the rule planner's
speed logic along that path.

Each tick it samples candidate paths in Frenet coordinates (arc length s along the
route, lateral offset d): for every drivable lane offset and a few lane-change lengths,
a quintic d(s) joins the ego's current offset and heading to the target lane. Every
candidate is checked for collisions against predicted agents with a short constant-speed
rollout, then scored on expected progress, distance from the route's own lane, lane
changes and clearance. Hysteresis stops it from flipping between lanes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from avstack.geometry import Polyline, box_corners, boxes_overlap, wrap_angle
from avstack.planning.rule_planner import IDMParams, PlannerConfig, RulePlanner, idm_accel
from avstack.types import EgoState, Observation, Plan, PredictedTrajectory


@dataclass
class LatticeConfig:
    lane_offsets: Sequence[float] = (0.0,)  # drivable lane centres, metres left of the route
    change_lengths: Sequence[float] = (10.0, 18.0, 28.0)
    pass_ready_gap: float = 6.0  # stop this much further back from a stopped car, leaving room to pull out
    path_length: float = 70.0
    rollout_horizon: float = 4.0
    rollout_dt: float = 0.2
    safety_inflate: float = 0.6  # metres added to every box in the rollout check
    w_progress: float = 1.0
    w_offset: float = 1.0  # per metre away from the route's lane, so the car returns after passing
    w_change: float = 1.5  # for switching the committed lane
    w_clearance: float = 2.0
    switch_margin: float = 1.0  # new lane must beat the current one by this much
    min_hold: float = 2.0  # s between lane decisions
    opposing_lanes: Sequence[float] = ()  # lane offsets whose traffic drives toward us
    sensor_range: float = float("inf")  # how far ahead perception can see, m
    pass_time: float = 5.0  # s an overtake may spend in an opposing lane


def quintic_offset(u: np.ndarray, d0: float, d0p: float, dT: float, L: float) -> np.ndarray:
    """d(u) on [0, L] with d(0)=d0, d'(0)=d0p, d''(0)=0, d(L)=dT, d'(L)=0, d''(L)=0; flat after L."""
    A = np.array([[L ** 3, L ** 4, L ** 5], [3 * L ** 2, 4 * L ** 3, 5 * L ** 4], [6 * L, 12 * L ** 2, 20 * L ** 3]])
    a3, a4, a5 = np.linalg.solve(A, [dT - d0 - d0p * L, -d0p, 0.0])
    uu = np.clip(u, 0, L)
    d = d0 + d0p * uu + a3 * uu ** 3 + a4 * uu ** 4 + a5 * uu ** 5
    return np.where(u > L, dT, d)


@dataclass
class Candidate:
    target_d: float
    length: float
    path: Polyline
    feasible: bool = True
    min_clear: float = 99.0
    gap: Optional[float] = None
    v_lead: float = 0.0
    cost: float = 0.0
    notes: List[str] = field(default_factory=list)


class LatticePlanner(RulePlanner):
    def __init__(self, route: Polyline, cfg: PlannerConfig = None, idm: IDMParams = None,
                 lattice: LatticeConfig = None):
        super().__init__(route, cfg, idm)
        self.lat = lattice or LatticeConfig()
        self.sensor_range = self.lat.sensor_range
        self.committed_d = 0.0
        self._last_switch_t = -1e9
        self.last_candidates: List[Candidate] = []

    # ---- candidate generation -----------------------------------------------
    def _frenet_path(self, s_ego: float, d0: float, d0p: float, dT: float, L: float) -> Polyline:
        s = np.arange(0.0, self.lat.path_length, 1.0)
        d = quintic_offset(s, d0, d0p, dT, L) if abs(dT - d0) > 0.05 else np.full_like(s, dT)
        pts = []
        for si, di in zip(s_ego + s, d):
            x, y, yaw = self.route.point_at(si)
            pts.append((x - di * np.sin(yaw), y + di * np.cos(yaw)))
        return Polyline(np.array(pts), spacing=0.5)

    def _candidates(self, ego: EgoState, s_ego: float, d_ego: float) -> List[Candidate]:
        _, _, ryaw = self.route.point_at(s_ego)
        d0p = float(np.tan(np.clip(wrap_angle(ego.yaw - ryaw), -0.5, 0.5)))
        out = []
        for dT in self.lat.lane_offsets:
            if abs(dT - d_ego) < 0.3:
                out.append(Candidate(dT, 0.0, self._frenet_path(s_ego, d_ego, d0p, dT, 10.0)))
                continue
            lengths = list(self.lat.change_lengths)
            if ego.speed < 3.0:
                # Crawling: allow a tight swerve. After an aborted pass the car can end up close
                # behind the obstacle, half out of its lane, where every 10 m path still clips the
                # obstacle's corner and the planner would wait forever.
                lengths = [5.0, 7.0] + lengths
            for L in lengths:
                L = max(L, 1.5 * ego.speed)  # lane changes stretch out with speed
                out.append(Candidate(dT, L, self._frenet_path(s_ego, d_ego, d0p, dT, L)))
        return out

    @staticmethod
    def _moving_near(ego: EgoState, preds, radius: float) -> bool:
        """Any moving vehicle within ``radius`` of the ego now or along its prediction."""
        for p in preds:
            a = p.agent
            if a.kind == "pedestrian" or a.speed < 1.0:
                continue
            pts = np.vstack([[a.x, a.y], p.xy])
            if np.min(np.hypot(pts[:, 0] - ego.x, pts[:, 1] - ego.y)) < radius:
                return True
        return False

    # ---- evaluation -----------------------------------------------------------
    def _rollout_check(self, c: Candidate, ego: EgoState, v_cap: float, preds: List[PredictedTrajectory]):
        """Drive the candidate with IDM behind its own lead and look for overlaps with predictions."""
        inf = self.lat.safety_inflate
        h = self.lat.rollout_dt
        ts = np.arange(h, self.lat.rollout_horizon + 1e-9, h)
        s_e, _, _ = c.path.project(ego.x, ego.y)
        v = ego.speed
        gap = c.gap
        for t in ts:
            a = idm_accel(v, v_cap, gap, c.v_lead, self.idm)
            v_new = max(0.0, v + a * h)
            s_e += 0.5 * (v + v_new) * h
            if gap is not None:
                gap += (c.v_lead - 0.5 * (v + v_new)) * h
            v = v_new
            x, y, yaw = c.path.point_at(s_e)
            eb = box_corners(x, y, yaw, ego.length + inf, ego.width + inf)
            for p in preds:
                k = min(int(round(t / (p.times[1] - p.times[0]))) - 1, len(p.times) - 1) if len(p.times) > 1 else 0
                ax, ay = p.xy[k]
                dist = float(np.hypot(ax - x, ay - y))
                c.min_clear = min(c.min_clear, dist)
                if dist > 12.0:
                    continue
                if p.agent.speed < 0.5:
                    # a parked car can't swerve into us: keep only a small margin, or a car
                    # squeezing past one could find every path "unsafe" and stop beside it
                    eb_s = box_corners(x, y, yaw, ego.length + 0.5, ego.width + 0.5)
                    ab = box_corners(ax, ay, p.yaw[k], p.agent.length, p.agent.width)
                    hit = boxes_overlap(eb_s, ab)
                else:
                    ab = box_corners(ax, ay, p.yaw[k], p.agent.length + inf, p.agent.width + inf)
                    hit = boxes_overlap(eb, ab)
                if hit:
                    c.feasible = False
                    c.notes.append(f"hits {p.agent.id} at t={t:.1f}")
                    return

    def _lead_and_progress(self, c: Candidate, ego: EgoState, v_cap: float, preds) -> None:
        s0, _, _ = c.path.project(ego.x, ego.y)
        c.gap, c.v_lead, _ = self._lead_from_predictions(ego, s0, preds, path=c.path)
        if c.gap is None or c.gap > 60:
            v_exp = v_cap
        else:
            v_exp = min(v_cap, c.v_lead + max(0.0, c.gap - 8.0) / 3.0)
        c.cost = self.lat.w_progress * (v_cap - v_exp) / max(v_cap, 1.0) * 10.0

    def _finish_cost(self, c: Candidate) -> None:
        c.cost += (self.lat.w_offset * abs(c.target_d)
                  + self.lat.w_change * (abs(c.target_d - self.committed_d) > 0.3)
                  + self.lat.w_clearance / max(c.min_clear, 0.5)
                  + 0.01 * c.length)  # mild preference for the shorter, decisive change

    # ---- main entry -------------------------------------------------------------
    def plan(self, obs: Observation, preds: List[PredictedTrajectory], dt: float) -> Plan:
        ego = obs.ego
        s_ego, d_ego, self._hint = self.route.project(ego.x, ego.y, hint=self._hint)
        v_ped = self._pedestrian_cap(obs, s_ego)
        v_cap = min(self._speed_cap(s_ego, obs.speed_limit), v_ped)

        cands = self._candidates(ego, s_ego, d_ego)
        # Only pull into an opposing lane if we could see oncoming traffic far enough ahead
        # to finish the pass: both cars may close at the speed limit for pass_time seconds.
        need_view = 2.0 * obs.speed_limit * self.lat.pass_time
        for c in cands:
            if any(abs(c.target_d - o) < 0.3 for o in self.lat.opposing_lanes) and \
                    abs(c.target_d - d_ego) > 0.3 and self.lat.sensor_range < need_view:
                c.feasible = False
                c.notes.append("cannot see far enough to pass")
            self._lead_and_progress(c, ego, v_cap, preds)
            if any(abs(c.target_d - o) < 0.3 for o in self.lat.opposing_lanes) and \
                    abs(c.target_d - d_ego) > 0.3 and c.gap is not None and c.v_lead < 0.5 and c.gap < c.length:
                # this pass path still runs into the stopped car it is meant to pass; following it
                # would only park us half in the oncoming lane
                c.feasible = False
                c.notes.append("pass path still blocked")
            self._rollout_check(c, ego, v_cap, preds)
            if c.feasible and 0.0 < c.length < 10.0 and abs(c.target_d) > abs(d_ego) and \
                    self._moving_near(ego, preds, 25.0):
                # A tight swerve out of our lane from a crawl swings the nose out faster than the
                # path's centre line shows, so only take it when no moving car is close. Tight
                # swerves back toward our own lane are always allowed.
                c.feasible = False
                c.notes.append("tight swerve with traffic near")
            self._finish_cost(c)
        self.last_candidates = cands
        feasible = [c for c in cands if c.feasible]

        current = [c for c in feasible if abs(c.target_d - self.committed_d) < 0.3]
        best_cur = min(current, key=lambda c: c.cost) if current else None
        best = min(feasible, key=lambda c: c.cost) if feasible else None
        can_switch = obs.t - self._last_switch_t >= self.lat.min_hold
        if best_cur is None and best is not None:
            can_switch = True  # the committed lane became unsafe: abort or change at once
        chosen = best_cur
        if best is not None and abs(best.target_d - self.committed_d) > 0.3 and can_switch:
            if best_cur is None or best.cost < best_cur.cost - self.lat.switch_margin:
                chosen = best
                self.committed_d = best.target_d
                self._last_switch_t = obs.t
        hold = False
        if chosen is None:
            # Nothing is safe: hold the committed lane and let the speed logic brake. If a moving
            # car is close (say one passing us while we sit half in its lane), stop outright:
            # the speed logic only brakes for things on our path, not for a car alongside.
            chosen = min(cands, key=lambda c: (abs(c.target_d - self.committed_d), c.length))
            hold = self._moving_near(ego, preds, 25.0)

        gap, v_lead, lead_id = self._lead_from_predictions(ego, chosen.path.project(ego.x, ego.y)[0],
                                                           preds, path=chosen.path)
        cross = self._crossing_gap(ego, s_ego, obs.agents, v_cap)
        if cross is not None and (gap is None or cross + self.idm.s0 < gap):
            gap, v_lead, lead_id = cross + self.idm.s0, 0.0, "crossing"
        elif gap is not None and v_lead < 0.5 and len(self.lat.lane_offsets) > 1:
            gap = gap - self.lat.pass_ready_gap  # stay far enough back from a stopped car to pull out
        reason = "cruise" if v_cap >= obs.speed_limit - 0.1 else ("pedestrian_caution" if v_cap == v_ped else "curve")
        light_gap = self._lead_from_lights(obs, s_ego)
        if light_gap is not None and (gap is None or light_gap < gap):
            gap, v_lead, reason = light_gap + self.idm.s0 * 0.5, 0.0, "red_light"
        elif gap is not None:
            reason = f"yield_to_{lead_id}"
        if abs(chosen.target_d - d_ego) > 0.3:
            reason = f"lane_change_to_{chosen.target_d:+.1f}|" + reason

        a = idm_accel(ego.speed, v_cap, gap, v_lead, self.idm)
        if hold:
            a, reason = -2.0 * self.idm.b_comf, "hold|" + reason
        target_speed = max(0.0, min(v_cap, ego.speed + a * 0.3))
        s_path, _, _ = chosen.path.project(ego.x, ego.y)
        path = chosen.path.slice(max(s_path - 2.0, 0.0), s_path + self.cfg.lookahead)
        return Plan(path_xy=path, target_speed=target_speed, target_accel=a, reason=reason, lead_gap=gap)

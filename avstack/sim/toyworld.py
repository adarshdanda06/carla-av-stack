"""A tiny 2D driving world for closed-loop tests without CARLA.

The ego is a kinematic bicycle with steering lag and pedal limits, stepped at 20 Hz
(the CARLA leaderboard rate). Other road users are scripted and react to the ego's
position, the way CARLA scenario triggers do. The world only exposes the same
``Observation`` the stack will get from CARLA, so the stack cannot cheat.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from avstack.geometry import Polyline, box_corners
from avstack.types import Agent, Control, EgoState, Observation, TrafficLight


@dataclass
class EgoDynamics:
    max_steer: float = 0.6  # rad
    steer_tau: float = 0.15  # s, first-order steering lag
    max_steer_rate: float = 1.0  # rad/s
    accel_per_throttle: float = 3.0
    decel_per_brake: float = 8.0
    drag: float = 0.02
    accel_tau: float = 0.25  # s, powertrain and brake lag


def step_ego(ego: EgoState, u: Control, dt: float, p: EgoDynamics) -> EgoState:
    target = float(np.clip(u.steer, -1, 1)) * p.max_steer
    d_delta = (target - ego.steer) * min(1.0, dt / p.steer_tau)
    d_delta = float(np.clip(d_delta, -p.max_steer_rate * dt, p.max_steer_rate * dt))
    delta = ego.steer + d_delta
    a_cmd = p.accel_per_throttle * np.clip(u.throttle, 0, 1) - p.decel_per_brake * np.clip(u.brake, 0, 1)
    a = ego.accel + (a_cmd - ego.accel) * min(1.0, dt / p.accel_tau)
    v = max(0.0, ego.speed + (a - p.drag * ego.speed) * dt)
    if v == 0.0:
        a = min(a, 0.0) if a_cmd <= 0 else a
    beta = np.arctan(0.5 * np.tan(delta))
    x = ego.x + v * np.cos(ego.yaw + beta) * dt
    y = ego.y + v * np.sin(ego.yaw + beta) * dt
    yaw = ego.yaw + v / (ego.wheelbase / 2) * np.sin(beta) * dt
    return EgoState(x=x, y=y, yaw=yaw, speed=v, steer=delta, accel=float(a), length=ego.length,
                    width=ego.width, wheelbase=ego.wheelbase)


@dataclass
class WorldView:
    """What scripted agents may look at when deciding what to do."""
    t: float
    ego_s: float
    ego_speed: float


class FrenetAgent:
    """A vehicle (or parked object) that moves along the route at a lateral offset d."""

    def __init__(self, id: int, route: Polyline, s: float, d: float, speed: float,
                 behavior: Callable[["FrenetAgent", WorldView], None] = None,
                 kind: str = "vehicle", length: float = 4.6, width: float = 1.9, direction: int = 1):
        self.id, self.route, self.kind = id, route, kind
        self.direction = direction  # -1 drives against the route (oncoming traffic)
        self.s, self.d, self.speed = s, d, speed
        self.target_speed, self.target_d = speed, d
        self.max_accel, self.max_decel, self.lat_speed = 3.0, 7.0, 1.0
        self.behavior = behavior
        self.length, self.width = length, width
        self.state: Dict[str, float] = {}
        self._d_dot = 0.0

    def step(self, view: WorldView, dt: float):
        if self.behavior is not None:
            self.behavior(self, view)
        dv = np.clip(self.target_speed - self.speed, -self.max_decel * dt, self.max_accel * dt)
        self.speed = max(0.0, self.speed + dv)
        dd = np.clip(self.target_d - self.d, -self.lat_speed * dt, self.lat_speed * dt)
        self._d_dot = dd / dt
        self.d += dd
        self.s += self.direction * self.speed * dt

    def as_agent(self) -> Agent:
        x, y, yaw = self.route.point_at(self.s)
        x -= self.d * np.sin(yaw)
        y += self.d * np.cos(yaw)
        heading = yaw + np.arctan2(self._d_dot, max(self.speed, 0.5))
        if self.direction < 0:
            heading = yaw + np.pi
        return Agent(self.id, self.kind, x, y, heading, self.speed, self.length, self.width)


class Walker:
    """A pedestrian walking a straight line once triggered."""

    def __init__(self, id: int, start, goal, speed: float, trigger: Callable[[WorldView], bool]):
        self.id = id
        self.pos = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.walk_speed = speed
        self.trigger = trigger
        self.active = False
        diff = self.goal - self.pos
        self.yaw = float(np.arctan2(diff[1], diff[0]))
        self.speed = 0.0

    def step(self, view: WorldView, dt: float):
        if not self.active and self.trigger(view):
            self.active = True
        diff = self.goal - self.pos
        dist = float(np.linalg.norm(diff))
        if self.active and dist > 0.05:
            self.speed = self.walk_speed
            self.pos += diff / dist * min(self.speed * dt, dist)
        else:
            self.speed = 0.0

    def as_agent(self) -> Agent:
        return Agent(self.id, "pedestrian", float(self.pos[0]), float(self.pos[1]), self.yaw,
                     self.speed, 0.6, 0.6)


@dataclass
class LightSchedule:
    stop_s: float
    state_fn: Callable[[float], str]


@dataclass
class Scenario:
    name: str
    ability: str  # which Bench2Drive ability this mirrors
    route: Polyline
    agents: list
    lights: List[LightSchedule] = field(default_factory=list)
    speed_limit: float = 13.9
    ego_start_s: float = 5.0
    road_left: float = 1.75  # drivable area, metres left of the route centre line
    road_right: float = 1.75
    lanes: tuple = (0.0,)  # lane centres the ego may use, metres left of the route (from the map)
    opposing_lanes: tuple = ()  # lanes whose traffic drives toward the ego
    extra_roads: tuple = ()  # (Polyline, left, right) roads other traffic uses, for drawing
    time_limit: Optional[float] = None


class ToyWorld:
    def __init__(self, scenario: Scenario, dt: float = 0.05, dyn: EgoDynamics = None):
        self.sc = scenario
        self.dt = dt
        self.dyn = dyn or EgoDynamics()
        self.t = 0.0
        x, y, yaw = scenario.route.point_at(scenario.ego_start_s)
        self.ego = EgoState(x=x, y=y, yaw=yaw, speed=0.0)
        self._hint = 0

    def ego_s(self) -> float:
        s, _, self._hint = self.sc.route.project(self.ego.x, self.ego.y, hint=self._hint)
        return s

    def observe(self) -> Observation:
        lights = [TrafficLight(stop_s=l.stop_s, state=l.state_fn(self.t)) for l in self.sc.lights]
        return Observation(t=self.t, ego=self.ego, agents=self.visible_agents(),
                           lights=lights, speed_limit=self.sc.speed_limit)

    def visible_agents(self):
        """Agents still on the map. Vehicles that drive past the route end despawn, as in CARLA."""
        return [a.as_agent() for a in self.sc.agents
                if not (isinstance(a, FrenetAgent) and (a.s > a.route.length or a.s < 0))]

    def step(self, u: Control):
        view = WorldView(t=self.t, ego_s=self.ego_s(), ego_speed=self.ego.speed)
        for a in self.sc.agents:
            a.step(view, self.dt)
        self.ego = step_ego(self.ego, u, self.dt, self.dyn)
        self.t += self.dt

    def ego_corners(self) -> np.ndarray:
        e = self.ego
        return box_corners(e.x, e.y, e.yaw, e.length, e.width)

"""Scenarios for the toy world, modelled on Bench2Drive's ability groups.

Each builder takes a numpy Generator so every scenario can be run over several seeds
with jittered speeds, distances and timings.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from avstack.geometry import Polyline
from avstack.sim.toyworld import FrenetAgent, LightSchedule, Scenario, Walker, WorldView

LANE = 3.5


def straight(length: float) -> Polyline:
    return Polyline(np.array([[0.0, 0.0], [length, 0.0]]))


def curvy(length: float = 260.0, amp: float = 7.0, period: float = 90.0, turn_radius: float = 15.0) -> Polyline:
    x = np.linspace(0, length, 600)
    y = amp * np.sin(2 * np.pi * x / period) * np.clip(x / 30.0, 0, 1)  # ease into the curves
    pts = np.stack([x, y], axis=1)
    # then a 90 degree left turn and a short straight
    cx, cy = pts[-1, 0], pts[-1, 1] + turn_radius
    th = np.linspace(-np.pi / 2, 0, 60)
    arc = np.stack([cx + turn_radius * np.cos(th), cy + turn_radius * np.sin(th)], axis=1)
    tail = np.stack([np.full(40, arc[-1, 0]), np.linspace(arc[-1, 1], arc[-1, 1] + 40, 40)], axis=1)
    return Polyline(np.vstack([pts, arc[1:], tail[1:]]))


def lane_follow_curves(rng: np.random.Generator) -> Scenario:
    route = curvy(amp=float(rng.uniform(5, 9)), period=float(rng.uniform(80, 110)))
    return Scenario("lane_follow_curves", "lane_keeping", route, agents=[], time_limit=80)


def emergency_brake(rng: np.random.Generator) -> Scenario:
    route = straight(260)
    brake_t = float(rng.uniform(10, 14))
    cruise = float(rng.uniform(9, 12))

    def lead(a: FrenetAgent, v: WorldView):
        if v.t < brake_t:
            a.target_speed = cruise
        elif v.t < brake_t + 6:
            a.max_decel = 7.0
            a.target_speed = 0.0
        else:
            a.target_speed = cruise

    car = FrenetAgent(1, route, s=float(rng.uniform(30, 40)), d=0.0, speed=0.0, behavior=lead)
    return Scenario("emergency_brake", "emergency_brake", route, agents=[car], time_limit=70)


def cut_in(rng: np.random.Generator) -> Scenario:
    route = straight(280)
    trigger_gap = float(rng.uniform(5.5, 8.0))  # centre-to-centre gap when it cuts in
    slow_to = float(rng.uniform(6, 9))

    def cutter(a: FrenetAgent, v: WorldView):
        if not a.state.get("cut"):
            a.target_speed = v.ego_speed + 3.0
            if v.t > 5.0 and a.s - v.ego_s > trigger_gap:
                a.state["cut"] = 1.0
                a.target_d, a.lat_speed = 0.0, 1.4
        else:
            a.target_speed = slow_to

    car = FrenetAgent(1, route, s=0.0, d=LANE, speed=0.0, behavior=cutter)
    return Scenario("cut_in", "merging", route, agents=[car], road_left=LANE + 1.75, time_limit=70)


def red_light(rng: np.random.Generator) -> Scenario:
    route = straight(220)
    green_at = float(rng.uniform(13, 18))
    lights = [LightSchedule(stop_s=float(rng.uniform(85, 100)), state_fn=lambda t: "red" if t < green_at else "green"),
              LightSchedule(stop_s=170.0, state_fn=lambda t: "green")]
    return Scenario("red_light", "traffic_signs", route, agents=[], lights=lights, time_limit=70)


def pedestrian_crossing(rng: np.random.Generator) -> Scenario:
    route = straight(220)
    s_cross = float(rng.uniform(65, 80))
    trigger_dist = float(rng.uniform(25, 35))
    walker = Walker(1, start=(s_cross, -5.0), goal=(s_cross, 6.0), speed=float(rng.uniform(1.2, 1.8)),
                    trigger=lambda v: v.ego_s > s_cross - trigger_dist)
    return Scenario("pedestrian_crossing", "emergency_brake", route, agents=[walker], time_limit=70)


def parked_car(rng: np.random.Generator) -> Scenario:
    """A parked car blocks the lane. Passing it needs a lane change (milestone 3)."""
    route = straight(220)
    car = FrenetAgent(1, route, s=float(rng.uniform(70, 90)), d=0.0, speed=0.0)
    return Scenario("parked_car", "overtaking", route, agents=[car], road_left=LANE + 1.75, time_limit=60)


def stop_and_go(rng: np.random.Generator) -> Scenario:
    route = straight(300)
    period = float(rng.uniform(10, 16))

    def lead(a: FrenetAgent, v: WorldView):
        a.target_speed = 7.0 + 5.0 * np.sin(2 * np.pi * v.t / period)
        a.max_accel = 2.5

    car = FrenetAgent(1, route, s=25.0, d=0.0, speed=5.0, behavior=lead)
    return Scenario("stop_and_go", "give_way", route, agents=[car], time_limit=70)


SCENARIOS: Dict[str, Callable[[np.random.Generator], Scenario]] = {
    f.__name__: f for f in (lane_follow_curves, emergency_brake, cut_in, red_light,
                            pedestrian_crossing, parked_car, stop_and_go)
}

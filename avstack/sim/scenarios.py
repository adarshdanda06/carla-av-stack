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
    return Scenario("cut_in", "merging", route, agents=[car], road_left=LANE + 1.75,
                    lanes=(0.0, LANE), time_limit=70)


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
    """A parked car blocks the lane. Passing it needs a lane change."""
    route = straight(220)
    car = FrenetAgent(1, route, s=float(rng.uniform(70, 90)), d=0.0, speed=0.0)
    return Scenario("parked_car", "overtaking", route, agents=[car], road_left=LANE + 1.75,
                    lanes=(0.0, LANE), time_limit=60)


def parked_car_oncoming(rng: np.random.Generator) -> Scenario:
    """Pass a parked car using the oncoming lane, but only once the oncoming cars have gone by."""
    route = straight(240)
    s_park = float(rng.uniform(70, 85))
    parked = FrenetAgent(1, route, s=s_park, d=0.0, speed=0.0)
    first = float(rng.uniform(150, 190))
    oncoming = [FrenetAgent(10 + k, route, s=first + k * float(rng.uniform(25, 40)), d=LANE,
                            speed=float(rng.uniform(9, 12)), direction=-1) for k in range(3)]
    return Scenario("parked_car_oncoming", "overtaking", route, agents=[parked] + oncoming,
                    road_left=LANE + 1.75, lanes=(0.0, LANE), opposing_lanes=(LANE,), time_limit=70)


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
                            pedestrian_crossing, parked_car, parked_car_oncoming, stop_and_go)
}


def random_traffic(rng: np.random.Generator) -> Scenario:
    """Busy road for perception data: parked and moving cars in both lanes, walkers.

    Not part of the benchmark (scripted cars here don't react to the ego).
    """
    route = curvy(amp=float(rng.uniform(0, 8)), period=float(rng.uniform(80, 140))) if rng.random() < 0.5 \
        else straight(280)
    agents = []
    for k in range(int(rng.integers(4, 10))):
        lane = float(rng.choice([0.0, LANE]))
        direction = 1 if (lane == 0.0 or rng.random() < 0.4) else -1
        parked = rng.random() < 0.25
        speed = 0.0 if parked else float(rng.uniform(4, 12))
        s = float(rng.uniform(25, 230))
        if lane == 0.0 and not parked:
            s = float(rng.uniform(30, 120))
        agents.append(FrenetAgent(k + 1, route, s=s, d=lane + float(rng.normal(0, 0.2)), speed=speed,
                                  direction=direction, length=float(rng.uniform(4.0, 5.2)),
                                  width=float(rng.uniform(1.7, 2.1))))
    for k in range(int(rng.integers(1, 7))):
        s_c = float(rng.uniform(30, 200))
        x, y, yaw = route.point_at(s_c)
        side = rng.choice([-1, 1])
        nx, ny = -np.sin(yaw), np.cos(yaw)
        tx, ty = np.cos(yaw), np.sin(yaw)
        trig = float(rng.uniform(15, 60))
        if rng.random() < 0.5:  # crossing
            start = (x + side * 7 * nx, y + side * 7 * ny)
            goal = (x - side * 9 * nx, y - side * 9 * ny)
        else:  # walking along the roadside
            off = side * float(rng.uniform(2.6, 6.0)) + (LANE if side > 0 else 0.0)
            along = float(rng.choice([-1, 1])) * float(rng.uniform(10, 30))
            start = (x + off * nx, y + off * ny)
            goal = (start[0] + along * tx, start[1] + along * ty)
        agents.append(Walker(100 + k, start, goal, float(rng.uniform(0.8, 1.8)),
                             trigger=lambda v, s_c=s_c, trig=trig: v.ego_s > s_c - trig))
    return Scenario("random_traffic", "data", route, agents=agents, road_left=LANE + 1.75,
                    lanes=(0.0, LANE), time_limit=45)


def unprotected_left(rng: np.random.Generator) -> Scenario:
    """Turn left across a stream of oncoming cars and take a safe gap (Bench2Drive's give-way
    and junction cases). Oncoming cars drive their own road and don't react to the ego."""
    r = 12.0
    straight_in = np.stack([np.linspace(0, 60, 61), np.zeros(61)], axis=1)
    th = np.linspace(0, np.pi / 2, 40)
    arc = np.stack([60 + r * np.sin(th), r - r * np.cos(th)], axis=1)
    out = np.stack([np.full(60, 72.0), np.linspace(12, 90, 60)], axis=1)
    route = Polyline(np.vstack([straight_in, arc[1:], out[1:]]))
    oncoming_road = Polyline(np.array([[180.0, LANE], [-60.0, LANE]]))
    gaps = rng.uniform(1.5, 4.5, size=8)  # seconds between oncoming cars
    gaps[int(rng.integers(3, 7))] = float(rng.uniform(7, 9))  # one gap big enough to turn
    speed = float(rng.uniform(9, 12))
    crossing_s = 180.0 - 68.5  # where the oncoming lane meets the ego's turn
    s_lead = crossing_s - speed * float(rng.uniform(2, 6))  # first car reaches it in 2 to 6 s
    cars = []
    for k in range(len(gaps)):
        s_k = s_lead - speed * float(gaps[:k].sum())  # negative = not on the map yet
        cars.append(FrenetAgent(20 + k, oncoming_road, s=s_k, d=0.0, speed=speed))
    return Scenario("unprotected_left", "give_way", route, agents=cars,
                    extra_roads=((oncoming_road, 1.75, 1.75 + LANE),), time_limit=70)


SCENARIOS["unprotected_left"] = unprotected_left


def light_cycle(green: float, yellow: float, red: float, phase: float) -> Callable[[float], str]:
    period = green + yellow + red

    def state(t: float) -> str:
        u = (t + phase) % period
        return "green" if u < green else ("yellow" if u < green + yellow else "red")
    return state


def light_course(rng: np.random.Generator) -> Scenario:
    """Several signalised stop lines with random cycles, plus some traffic. Data only."""
    base = random_traffic(rng)
    stops = np.sort(rng.uniform(40, base.route.length - 30, size=int(rng.integers(2, 5))))
    keep = [stops[0]] + [s for a, s in zip(stops[:-1], stops[1:]) if s - a > 35]
    lights = [LightSchedule(stop_s=float(s), state_fn=light_cycle(float(rng.uniform(5, 12)), 3.0,
                                                                   float(rng.uniform(5, 12)), float(rng.uniform(0, 30))))
              for s in keep]
    # keep cars out of the ego lane near stop lines so the ego actually reaches them
    agents = [a for a in base.agents if not (hasattr(a, "d") and abs(a.d) < 1.0 and a.speed == 0.0)]
    return Scenario("light_course", "data", base.route, agents=agents, lights=lights,
                    road_left=base.road_left, lanes=base.lanes, time_limit=60)


DATA_SCENARIOS: Dict[str, Callable[[np.random.Generator], Scenario]] = dict(
    SCENARIOS, random_traffic=random_traffic, light_course=light_course)

"""Run the stack in the toy world and score each episode."""
from __future__ import annotations

from typing import Dict

import numpy as np

from avstack.eval.metrics import InfractionMonitor, comfort_stats
from avstack.sim.scenarios import SCENARIOS
from avstack.sim.toyworld import ToyWorld
from avstack.stack import DrivingStack, StackConfig


def run_episode(scenario_name: str, seed: int, cfg: StackConfig, dt: float = 0.05,
                keep_trace: bool = False) -> Dict:
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario_name](rng)
    world = ToyWorld(sc, dt=dt)
    stack = DrivingStack(sc.route, cfg, seed=seed, lanes=sc.lanes)
    mon = InfractionMonitor(route_length=sc.route.length, road_left=sc.road_left, road_right=sc.road_right)
    time_limit = sc.time_limit or (sc.route.length / 2.0 + 30.0)

    speeds, yaws, lat_err, trace = [], [], [], []
    end_reason = "time_limit"
    while world.t < time_limit:
        obs = world.observe()
        u = stack.step(obs, dt)
        world.step(u)
        s, d, _ = sc.route.project(world.ego.x, world.ego.y, hint=world._hint)
        mon.update(world.t, world.ego, s, d, world.visible_agents(), obs.lights)
        speeds.append(world.ego.speed)
        yaws.append(world.ego.yaw)
        lat_err.append(abs(d))
        if keep_trace:
            trace.append({"t": round(world.t, 2), "x": world.ego.x, "y": world.ego.y, "v": world.ego.speed,
                          "d": d, "reason": stack.last_plan.reason,
                          "agents": [(a.x, a.y, a.yaw, a.length, a.width, a.kind) for a in world.visible_agents()]})
        if s >= mon.goal_s:
            end_reason = "route_done"
            break
        if mon.blocked:
            end_reason = "agent_blocked"
            break

    result = {"scenario": scenario_name, "ability": sc.ability, "seed": seed,
              "sim_time": round(world.t, 2), "end_reason": end_reason}
    result.update(mon.score())
    result.update(comfort_stats(np.array(speeds), np.array(yaws), dt))
    result["max_lat_error"] = round(float(np.max(lat_err)), 3) if lat_err else 0.0
    result["mean_lat_error"] = round(float(np.mean(lat_err)), 3) if lat_err else 0.0
    if keep_trace:
        result["trace"] = trace
        result["route_xy"] = sc.route.xy.tolist()
    return result

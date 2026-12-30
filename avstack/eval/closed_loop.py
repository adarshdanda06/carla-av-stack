"""Run the stack in the toy world and score each episode."""
from __future__ import annotations

from typing import Dict

import numpy as np

from dataclasses import replace

from avstack.eval.metrics import InfractionMonitor, comfort_stats
from avstack.sim.scenarios import SCENARIOS
from avstack.sim.toyworld import ToyWorld
from avstack.stack import DrivingStack, StackConfig


def _in_bev(ego, a, grid) -> bool:
    c, s = np.cos(ego.yaw), np.sin(ego.yaw)
    dx, dy = a.x - ego.x, a.y - ego.y
    ex, ey = c * dx + s * dy, -s * dx + c * dy
    return grid.x_min < ex < grid.x_max and grid.y_min < ey < grid.y_max


def _match(gt, est, gate=2.0):
    """Greedy matching by distance. Returns true positives, misses, false alarms, position errors."""
    pairs = sorted((np.hypot(g.x - e.x, g.y - e.y), i, j) for i, g in enumerate(gt) for j, e in enumerate(est)
                   if (g.kind == "pedestrian") == (e.kind == "pedestrian"))
    ug, ue, errs = set(), set(), []
    for d, i, j in pairs:
        if d > gate or i in ug or j in ue:
            continue
        ug.add(i)
        ue.add(j)
        errs.append(d)
    return len(errs), len(gt) - len(ug), len(est) - len(ue), errs


def run_episode(scenario_name: str, seed: int, cfg: StackConfig, dt: float = 0.05,
                keep_trace: bool = False, perception_every: int = 2) -> Dict:
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario_name](rng)
    world = ToyWorld(sc, dt=dt)
    stack = DrivingStack(sc.route, cfg, seed=seed, lanes=sc.lanes, opposing_lanes=sc.opposing_lanes,
                         crossing_lanes=[r[0] for r in sc.extra_roads])
    mon = InfractionMonitor(route_length=sc.route.length, road_left=sc.road_left, road_right=sc.road_right)
    time_limit = sc.time_limit or (sc.route.length / 2.0 + 30.0)

    camera = cfg.perception == "camera"
    if camera:
        from avstack.perception.render import BEVGrid, MapRaster, SurroundRenderer, light_props, tele_camera
        raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes, [l.stop_s for l in sc.lights],
                           extra_roads=sc.extra_roads)
        renderer = SurroundRenderer(raster)
        tele = SurroundRenderer(raster, cams=[tele_camera()]) if (cfg.light_model_path or cfg.longrange_model_path) else None
        grid = BEVGrid()
        cam_rng = np.random.default_rng(seed + 777)
        radar_sim = None
        if cfg.radar:
            from avstack.perception.radar import RadarSim
            # a pole or sign every 15 m on both sides, 2 m off the road edge
            step = 30  # route points are 0.5 m apart
            poles = np.vstack([sc.route.offset(sc.road_left + 2.0)[::step],
                               sc.route.offset(-(sc.road_right + 2.0))[::step]])
            radar_sim = RadarSim(seed=seed, roadside=poles)
        det = {"tp": 0, "fn": 0, "fp": 0, "err": []}

    speeds, yaws, lat_err, trace = [], [], [], []
    end_reason = "time_limit"
    tick = 0
    while world.t < time_limit:
        obs = world.observe()
        if camera and tick % perception_every == 0:
            e = world.ego
            obs = replace(obs, images=renderer.render(e.x, e.y, e.yaw, obs.agents, cam_rng))
            if tele is not None:
                props = [p for l in obs.lights for p in light_props(sc.route, l.stop_s, l.state, sc.road_right)]
                obs = replace(obs, tele_image=tele.render(e.x, e.y, e.yaw, obs.agents, cam_rng, props=props)[0])
            if radar_sim is not None:
                obs = replace(obs, radar=radar_sim.scan(e, obs.agents))
        u = stack.step(obs, dt)
        if camera and tick % perception_every == 0:
            gt = [a for a in obs.agents if _in_bev(obs.ego, a, grid)]
            est = [a for a in stack.tracker.agents() if _in_bev(obs.ego, a, grid)]
            tp, fn, fp, errs = _match(gt, est)
            det["tp"] += tp
            det["fn"] += fn
            det["fp"] += fp
            det["err"] += errs
        tick += 1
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
    if camera:
        result["det_recall"] = round(det["tp"] / max(det["tp"] + det["fn"], 1), 3)
        result["det_precision"] = round(det["tp"] / max(det["tp"] + det["fp"], 1), 3)
        result["det_pos_error"] = round(float(np.mean(det["err"])), 3) if det["err"] else None
    result["max_lat_error"] = round(float(np.max(lat_err)), 3) if lat_err else 0.0
    result["mean_lat_error"] = round(float(np.mean(lat_err)), 3) if lat_err else 0.0
    if keep_trace:
        result["trace"] = trace
        result["route_xy"] = sc.route.xy.tolist()
    return result

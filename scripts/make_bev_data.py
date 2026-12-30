"""Record surround-camera images and BEV labels from the toy world for the camera model.

The ego drives with ground-truth perception; one frame is kept every --every ticks.
Seeds are split so validation scenes never appear in training.

  python3 scripts/make_bev_data.py --episodes 120 --out data/bev_v1.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.perception.render import BEVGrid, MapRaster, SurroundRenderer, bev_labels, light_props  # noqa: E402
from avstack.sim.scenarios import DATA_SCENARIOS  # noqa: E402
from avstack.sim.toyworld import ToyWorld  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402


def record(name: str, seed: int, every: int, grid: BEVGrid):
    rng = np.random.default_rng(seed)
    sc = DATA_SCENARIOS[name](rng)
    raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes, [l.stop_s for l in sc.lights],
                       extra_roads=sc.extra_roads)
    renderer = SurroundRenderer(raster)
    world = ToyWorld(sc)
    stack = DrivingStack(sc.route, StackConfig(), seed=seed, lanes=sc.lanes)
    imgs, labels, k = [], [], 0
    limit = sc.time_limit or 60
    while world.t < limit:
        obs = world.observe()
        world.step(stack.step(obs, world.dt))
        k += 1
        if k % every == 0:
            ag = world.visible_agents()
            e = world.ego
            props = [p for l in obs.lights for p in light_props(sc.route, l.stop_s, l.state, sc.road_right)]
            imgs.append(renderer.render(e.x, e.y, e.yaw, ag, rng, props=props))
            labels.append(bev_labels(grid, raster, e.x, e.y, e.yaw, ag))
        if world.ego_s() >= sc.route.length - 6:
            break
    return imgs, labels


def _job(a):
    name, seed, every = a
    return record(name, seed, every, BEVGrid())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "bev_v1.npz"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    grid = BEVGrid()
    names = list(DATA_SCENARIOS)
    weights = np.array([{"random_traffic": 4.0, "pedestrian_crossing": 2.0, "light_course": 2.0,
                         "unprotected_left": 4.0}.get(n, 1.0) for n in names])
    weights /= weights.sum()
    pick = np.random.default_rng(args.seed).choice(len(names), size=args.episodes, p=weights)
    t0 = time.time()
    X, Y, split, scen = [], [], [], []
    jobs = [(names[ni], 1000 + 10000 * args.seed + ep, args.every) for ep, ni in enumerate(pick)]
    with mp.Pool(args.workers) as pool:
        results = pool.map(_job, jobs)
    for ep, (ni, (imgs, labels)) in enumerate(zip(pick, results)):
        is_val = ep < int(args.val_frac * args.episodes)
        X += imgs
        Y += labels
        split += [is_val] * len(imgs)
        scen += [names[ni]] * len(imgs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, images=np.stack(X), labels=np.stack(Y), is_val=np.array(split),
                        scenario=np.array(scen))
    print(f"{len(X)} frames ({sum(split)} val) from {args.episodes} episodes in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

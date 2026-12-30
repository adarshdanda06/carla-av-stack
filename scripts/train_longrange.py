"""Record tele-camera frames with lane-occupancy labels out to 160 m, train the long-range
model, and report hit rates on held-out drives.

  python3 scripts/train_longrange.py --episodes 160 --epochs 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.perception.longrange import BIN, LANES, MIN_RANGE, N_BINS, LongRangeNet, lane_labels  # noqa: E402
from avstack.perception.render import MapRaster, SurroundRenderer, light_props, tele_camera  # noqa: E402
from avstack.sim.scenarios import DATA_SCENARIOS  # noqa: E402
from avstack.sim.toyworld import ToyWorld  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402


def record(args):
    name, seed, every = args
    rng = np.random.default_rng(seed)
    sc = DATA_SCENARIOS[name](rng)
    raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes, [l.stop_s for l in sc.lights],
                       extra_roads=sc.extra_roads)
    tele = SurroundRenderer(raster, cams=[tele_camera()])
    world = ToyWorld(sc)
    stack = DrivingStack(sc.route, StackConfig(), seed=seed, lanes=sc.lanes, opposing_lanes=sc.opposing_lanes)
    X, Y, k = [], [], 0
    while world.t < (sc.time_limit or 60) and world.ego_s() < sc.route.length - 6:
        obs = world.observe()
        world.step(stack.step(obs, world.dt))
        k += 1
        if k % every:
            continue
        e, ag = world.ego, world.visible_agents()
        props = [p for l in obs.lights for p in light_props(sc.route, l.stop_s, l.state, sc.road_right)]
        X.append(tele.render(e.x, e.y, e.yaw, ag, rng, props=props)[0])
        Y.append(lane_labels(sc.route, world.ego_s(), ag, e))
    return X, Y


def to_tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)


def score(p, y, tol=2):
    """Hit rate and false-alarm rate beyond MIN_RANGE, allowing +-tol bins (10 m) of slack,
    since a car 100 m away is only a few pixels tall and its range is uncertain."""
    first = int(MIN_RANGE // BIN)
    pred = p[..., first:] > 0.5
    true = y[..., first:].astype(bool)
    pad = lambda m: np.pad(m, ((0, 0), (0, 0), (tol, tol)))
    near = lambda m: np.max(np.stack([pad(m)[..., i:i + m.shape[-1]] for i in range(2 * tol + 1)]), axis=0)
    hit = (true & near(pred)).sum() / max(true.sum(), 1)
    false = (pred & ~near(true)).sum() / max(pred.sum(), 1)
    return round(float(hit), 4), round(float(false), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    weights = {"random_traffic": 3.0, "parked_car_oncoming": 2.0, "unprotected_left": 2.0, "cut_in": 1.0,
               "emergency_brake": 1.0, "stop_and_go": 1.0, "light_course": 1.0, "parked_car": 1.0}
    names = list(weights)
    w = np.array([weights[n] for n in names])
    pick = np.random.default_rng(3).choice(len(names), size=args.episodes, p=w / w.sum())
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        res = pool.map(record, [(names[i], 12000 + k, args.every) for k, i in enumerate(pick)])
    n_val = int(0.15 * len(res))
    Xtr = np.stack([x for r in res[n_val:] for x in r[0]])
    Ytr = np.stack([y for r in res[n_val:] for y in r[1]])
    Xva = np.stack([x for r in res[:n_val] for x in r[0]])
    Yva = np.stack([y for r in res[:n_val] for y in r[1]])
    print(f"{len(Xtr)} train / {len(Xva)} val frames in {time.time() - t0:.0f}s, "
          f"positive bins {Ytr.mean():.4f}", flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-longrange-{hashlib.sha1(stamp.encode()).hexdigest()[:6]}"
    out = os.path.join(args.out, run_id)
    os.makedirs(out, exist_ok=True)
    net = LongRangeNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    best, best_rec = -1.0, None
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            logits = net(to_tensor(Xtr[b]))
            loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(Ytr[b]).float(),
                                                      pos_weight=torch.tensor(8.0))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(to_tensor(Xva[i:i + 128])).sigmoid() for i in range(0, len(Xva), 128)]).numpy()
        rec = {"epoch": ep + 1}
        for li, lane in enumerate(LANES):
            rec[f"lane_{lane:+.1f}_hit_false"] = score(p[:, li:li + 1], Yva[:, li:li + 1])
        rec["all_hit_false"] = score(p, Yva)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        hit, false = rec["all_hit_false"]
        if hit - false > best:
            best, best_rec = hit - false, rec
            torch.save(net.state_dict(), os.path.join(out, "longrange.pt"))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"run_id": run_id, "train_frames": int(len(Xtr)), "val_frames": int(len(Xva)),
                   "bins": f"{N_BINS} x {BIN} m", "scored_beyond_m": MIN_RANGE, "best": best_rec}, f, indent=2)
    with open(os.path.join(args.out, "index.jsonl"), "a") as f:
        f.write(json.dumps({"run_id": run_id, "kind": "longrange_train", "best": best_rec}) + "\n")
    print("saved", os.path.join(out, "longrange.pt"))


if __name__ == "__main__":
    main()

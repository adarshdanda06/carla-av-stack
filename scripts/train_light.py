"""Record tele-camera frames with traffic-light labels, train the light classifier, and
report accuracy and the confusion matrix on held-out drives.

  python3 scripts/train_light.py --episodes 160 --epochs 15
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

from avstack.perception.light_model import STATES, LightNet, relevant_light  # noqa: E402
from avstack.perception.render import MapRaster, SurroundRenderer, light_props, tele_camera  # noqa: E402
from avstack.sim.scenarios import DATA_SCENARIOS  # noqa: E402
from avstack.sim.toyworld import ToyWorld  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402


def scene_props(sc, lights):
    props = []
    for l in lights:
        props += light_props(sc.route, l.stop_s, l.state, sc.road_right)
    return props


def record(args):
    name, seed, every = args
    rng = np.random.default_rng(seed)
    sc = DATA_SCENARIOS[name](rng)
    raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes, [l.stop_s for l in sc.lights])
    tele = SurroundRenderer(raster, cams=[tele_camera()])
    world = ToyWorld(sc)
    stack = DrivingStack(sc.route, StackConfig(), seed=seed, lanes=sc.lanes)
    X, Y, k = [], [], 0
    while world.t < (sc.time_limit or 60) and world.ego_s() < sc.route.length - 6:
        obs = world.observe()
        world.step(stack.step(obs, world.dt))
        k += 1
        if k % every:
            continue
        e = world.ego
        nose = world.ego_s() + e.length / 2
        i = relevant_light(obs.lights, nose)
        label = 0 if i is None else STATES.index(obs.lights[i].state)
        X.append(tele.render(e.x, e.y, e.yaw, world.visible_agents(), rng, props=scene_props(sc, obs.lights))[0])
        Y.append(label)
    return X, Y


def to_tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    names = ["light_course", "red_light", "random_traffic", "lane_follow_curves"]
    w = np.array([6.0, 2.0, 1.0, 1.0])
    pick = np.random.default_rng(2).choice(len(names), size=args.episodes, p=w / w.sum())
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        res = pool.map(record, [(names[i], 9000 + k, args.every) for k, i in enumerate(pick)])
    n_val = int(0.15 * len(res))
    Xtr = np.stack([x for r in res[n_val:] for x in r[0]])
    Ytr = np.array([y for r in res[n_val:] for y in r[1]])
    Xva = np.stack([x for r in res[:n_val] for x in r[0]])
    Yva = np.array([y for r in res[:n_val] for y in r[1]])
    counts = {s: int((Ytr == i).sum()) for i, s in enumerate(STATES)}
    print(f"{len(Xtr)} train / {len(Xva)} val frames in {time.time() - t0:.0f}s, train classes {counts}", flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-light-{hashlib.sha1(stamp.encode()).hexdigest()[:6]}"
    out = os.path.join(args.out, run_id)
    os.makedirs(out, exist_ok=True)
    net = LightNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    freq = np.bincount(Ytr, minlength=len(STATES)) + 1
    cw = torch.tensor((freq.sum() / freq) / (freq.sum() / freq).mean(), dtype=torch.float32)
    rng = np.random.default_rng(0)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    best = -1.0
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            loss = F.cross_entropy(net(to_tensor(Xtr[b])), torch.from_numpy(Ytr[b]), weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(to_tensor(Xva[i:i + 128])).argmax(-1) for i in range(0, len(Xva), 128)]).numpy()
        acc = float((pred == Yva).mean())
        conf = np.zeros((len(STATES), len(STATES)), dtype=int)
        for a, p in zip(Yva, pred):
            conf[a, p] += 1
        rec = {"epoch": ep + 1, "val_acc": round(acc, 4), "confusion_true_rows": conf.tolist()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if acc > best:
            best = acc
            torch.save(net.state_dict(), os.path.join(out, "light.pt"))
            best_rec = rec
    summary = {"run_id": run_id, "train_frames": int(len(Xtr)), "val_frames": int(len(Xva)), "classes": STATES,
               "train_class_counts": counts, "best": best_rec}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "index.jsonl"), "a") as f:
        f.write(json.dumps({"run_id": run_id, "kind": "light_train", "best_val_acc": round(best, 4)}) + "\n")
    print("saved", os.path.join(out, "light.pt"))


if __name__ == "__main__":
    main()

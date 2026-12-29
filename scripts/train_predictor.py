"""Record agent trajectories from the toy world, train the learned predictor, and compare
it with constant velocity and constant turn rate on held-out drives (ADE / FDE).

  python3 scripts/train_predictor.py --episodes 300 --epochs 30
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.prediction.kinematic import KinematicPredictor  # noqa: E402
from avstack.prediction.learned import FUT, FUT_DT, HIST, HIST_DT, PredictorNet, agent_frame, features  # noqa: E402
from avstack.sim.scenarios import DATA_SCENARIOS  # noqa: E402
from avstack.sim.toyworld import ToyWorld  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402
from avstack.types import Agent  # noqa: E402


def record(args):
    name, seed = args
    rng = np.random.default_rng(seed)
    sc = DATA_SCENARIOS[name](rng)
    world = ToyWorld(sc)
    stack = DrivingStack(sc.route, StackConfig(), seed=seed, lanes=sc.lanes)
    log = []  # per tick: t, ego, {id: agent}
    while world.t < (sc.time_limit or 60) and world.ego_s() < sc.route.length - 6:
        obs = world.observe()
        log.append((world.t, obs.ego, {a.id: a for a in obs.agents}))
        world.step(stack.step(obs, world.dt))
    dt = world.dt
    h_step, f_step = int(round(HIST_DT / dt)), int(round(FUT_DT / dt))
    X, Y, cv_err, ctrv_err = [], [], [], []
    for k in range(HIST * h_step, len(log) - FUT * f_step, 10):
        t, ego, agents = log[k]
        for aid, a in agents.items():
            if a.kind == "static":
                continue
            hist_idx = [k - h_step * j for j in range(HIST - 1, -1, -1)]
            fut_idx = [k + f_step * j for j in range(1, FUT + 1)]
            if not all(aid in log[i][2] for i in hist_idx + fut_idx):
                continue
            hist = np.array([[log[i][2][aid].x, log[i][2][aid].y] for i in hist_idx])
            fut = np.array([[log[i][2][aid].x, log[i][2][aid].y] for i in fut_idx])
            fx, fy = agent_frame(fut[:, 0] - a.x, fut[:, 1] - a.y, a.yaw)
            X.append(features(hist, a, sc.route, ego))
            Y.append(np.stack([fx, fy], axis=1).astype(np.float32))
            # baselines: constant velocity, and turn rate from the 1 s history
            T = np.arange(1, FUT + 1) * FUT_DT
            cv = np.stack([a.x + a.speed * T * np.cos(a.yaw), a.y + a.speed * T * np.sin(a.yaw)], axis=1)
            cv_err.append(np.linalg.norm(cv - fut, axis=1))
            kp = KinematicPredictor("ctrv", horizon=FUT * FUT_DT, dt=FUT_DT, history=HIST)
            for i in hist_idx:
                b = log[i][2][aid]
                kp.predict(log[i][0], [Agent(aid, b.kind, b.x, b.y, b.yaw, b.speed, b.length, b.width)])
            ctrv = kp.predict(t + 1e-6, [a])[0].xy
            ctrv_err.append(np.linalg.norm(ctrv - fut, axis=1))
    return name, X, Y, cv_err, ctrv_err


def ade_fde(err):
    e = np.array(err)
    return round(float(e.mean()), 3), round(float(e[:, -1].mean()), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()
    torch.manual_seed(0)
    names = list(DATA_SCENARIOS)
    w = np.array([3.0 if n in ("random_traffic", "cut_in") else 1.0 for n in names])
    pick = np.random.default_rng(1).choice(len(names), size=args.episodes, p=w / w.sum())
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        res = pool.map(record, [(names[i], 5000 + k) for k, i in enumerate(pick)])
    n_val = int(0.15 * len(res))
    def stack(part, j):
        rows = [r for rr in part for r in rr[j]]
        return np.stack(rows) if rows else np.zeros((0,))
    tr, va = res[n_val:], res[:n_val]
    Xtr, Ytr, Xva, Yva = stack(tr, 1), stack(tr, 2), stack(va, 1), stack(va, 2)
    cv_va = [e for r in va for e in r[3]]
    ctrv_va = [e for r in va for e in r[4]]
    print(f"{len(Xtr)} train / {len(Xva)} val samples in {time.time() - t0:.0f}s")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-pred-{hashlib.sha1(stamp.encode()).hexdigest()[:6]}"
    out = os.path.join(args.out, run_id)
    os.makedirs(out, exist_ok=True)
    net = PredictorNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    best = 1e9
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = (net(Xt[b]) - Yt[b]).norm(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = (net(Xv) - Yv).norm(dim=-1)
            ade, fde = float(err.mean()), float(err[:, -1].mean())
        log.write(json.dumps({"epoch": ep + 1, "val_ade": round(ade, 3), "val_fde": round(fde, 3)}) + "\n")
        if ade < best:
            best = ade
            torch.save(net.state_dict(), os.path.join(out, "predictor.pt"))
    with torch.no_grad():
        net.load_state_dict(torch.load(os.path.join(out, "predictor.pt")))
        err = (net(Xv) - Yv).norm(dim=-1).numpy()
    by_scen = {}
    for name in sorted(set(r[0] for r in va)):
        rows = [k for k, r in enumerate(r for r in va for _ in r[1]) if r[0] == name]
        if rows:
            by_scen[name] = {"samples": len(rows), "learned": ade_fde(err[rows]),
                             "cv": ade_fde([cv_va[k] for k in rows]), "ctrv": ade_fde([ctrv_va[k] for k in rows])}
    summary = {"run_id": run_id, "train_samples": int(len(Xtr)), "val_samples": int(len(Xva)),
               "ade_fde_m": {"learned": ade_fde(err), "constant_velocity": ade_fde(cv_va),
                             "constant_turn_rate": ade_fde(ctrv_va)}, "by_scenario": by_scen}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "index.jsonl"), "a") as f:
        f.write(json.dumps({"run_id": run_id, "kind": "predictor_train", "ade_fde_m": summary["ade_fde_m"]}) + "\n")
    print(json.dumps(summary["ade_fde_m"]), "->", os.path.join(out, "predictor.pt"))


if __name__ == "__main__":
    main()

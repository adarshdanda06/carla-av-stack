"""Run every scenario over several seeds for one or more stack configs, and log it all.

Each call makes runs/<timestamp>-bench-<hash>/ with:
  run.json       the exact configs, seeds and code version
  episodes.jsonl one line per episode
  summary.csv    mean scores per config and scenario
  summary.json   overall scores per config
and appends one line to runs/index.jsonl.

Example:
  python3 scripts/run_benchmark.py --seeds 10 --ablation
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.eval.closed_loop import run_episode  # noqa: E402
from avstack.sim.scenarios import SCENARIOS  # noqa: E402
from avstack.stack import StackConfig  # noqa: E402

ABLATIONS = {
    "baseline": StackConfig(),  # lattice planner, pure pursuit, constant-velocity prediction
    "rule_planner": StackConfig(planner="rule"),
    "stanley": StackConfig(lateral="stanley"),
    "lqr": StackConfig(lateral="lqr"),
    "mpc": StackConfig(lateral="mpc"),
    "ctrv_prediction": StackConfig(prediction="ctrv"),
    "no_prediction": StackConfig(use_prediction=False),
    "noisy_perception": StackConfig(pos_noise=0.5, yaw_noise=0.15, miss_rate=0.1),
    "noisy_perception_no_tracker": StackConfig(pos_noise=0.5, yaw_noise=0.15, miss_rate=0.1, track=False),
    "noisy_perception_ctrv": StackConfig(prediction="ctrv", pos_noise=0.5, yaw_noise=0.15, miss_rate=0.1),
}


def code_hash() -> str:
    h = hashlib.sha1()
    for d, _, files in sorted(os.walk(os.path.join(ROOT, "avstack"))):
        for f in sorted(files):
            if f.endswith(".py"):
                with open(os.path.join(d, f), "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()[:10]


def _job(args):
    name, cfg, sc, seed = args
    r = run_episode(sc, seed, cfg)
    r["config"] = name
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--ablation", action="store_true", help="run every config in ABLATIONS")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--configs", nargs="*", help="subset of ABLATIONS to run (default: baseline, or all with --ablation)")
    ap.add_argument("--bev-model", help="weights for the camera-to-BEV model; adds the camera_bev config")
    ap.add_argument("--predictor", help="weights for the learned predictor; adds learned_prediction configs")
    ap.add_argument("--light-model", help="traffic-light classifier; with --bev-model and --predictor adds camera_full")
    ap.add_argument("--longrange-model", help="tele lane-occupancy model; added to camera_full")
    args = ap.parse_args()

    if args.bev_model:
        ABLATIONS["camera_bev"] = StackConfig(perception="camera", model_path=os.path.abspath(args.bev_model))
    if args.predictor:
        pp = os.path.abspath(args.predictor)
        ABLATIONS["learned_prediction"] = StackConfig(prediction="learned", predictor_path=pp)
        ABLATIONS["noisy_perception_learned"] = StackConfig(prediction="learned", predictor_path=pp, pos_noise=0.5,
                                                            yaw_noise=0.15, miss_rate=0.1)
        if args.bev_model:
            ABLATIONS["camera_bev_learned"] = StackConfig(perception="camera", model_path=os.path.abspath(args.bev_model),
                                                          prediction="learned", predictor_path=pp)
    if args.light_model and args.bev_model and args.predictor:
        ABLATIONS["camera_full"] = StackConfig(perception="camera", model_path=os.path.abspath(args.bev_model),
                                               prediction="learned", predictor_path=os.path.abspath(args.predictor),
                                               light_model_path=os.path.abspath(args.light_model),
                                               longrange_model_path=os.path.abspath(args.longrange_model)
                                               if args.longrange_model else "")
        if args.longrange_model:
            ABLATIONS["camera_full_trust_longrange"] = replace(ABLATIONS["camera_full"], trust_longrange=True)
        # forward radar instead of the long-range camera model
        ABLATIONS["camera_full_radar"] = replace(ABLATIONS["camera_full"], longrange_model_path="", radar=True)
    if args.configs:
        configs = {k: ABLATIONS[k] for k in args.configs}
    else:
        configs = ABLATIONS if args.ablation else {"baseline": ABLATIONS["baseline"]}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    chash = code_hash()
    run_id = f"{stamp}-bench-{hashlib.sha1((stamp + chash).encode()).hexdigest()[:6]}"
    out = os.path.join(args.out, run_id)
    os.makedirs(out, exist_ok=True)
    meta = {"run_id": run_id, "code_hash": chash, "seeds": list(range(args.seeds)),
            "scenarios": args.scenarios, "configs": {k: asdict(v) for k, v in configs.items()}}
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t0 = time.time()
    groups = defaultdict(list)
    jobs = [(name, cfg, sc, seed) for name, cfg in configs.items() for sc in args.scenarios
            for seed in range(args.seeds)]
    with mp.Pool(args.workers) as pool, open(os.path.join(out, "episodes.jsonl"), "w") as f:
        for r in pool.imap(_job, jobs, chunksize=2):
            f.write(json.dumps(r) + "\n")
            groups[(r["config"], r["scenario"])].append(r)

    fields = ["config", "scenario", "ability", "driving_score", "route_completion", "infraction_penalty",
              "success_rate", "collisions", "red_lights", "mean_speed", "max_jerk", "max_lat_accel", "mean_lat_error",
              "det_recall", "det_precision"]
    rows = []
    for (name, sc), rs in groups.items():
        rows.append({
            "config": name, "scenario": sc, "ability": rs[0]["ability"],
            "driving_score": round(np.mean([r["driving_score"] for r in rs]), 2),
            "route_completion": round(np.mean([r["route_completion"] for r in rs]), 2),
            "infraction_penalty": round(np.mean([r["infraction_penalty"] for r in rs]), 3),
            "success_rate": round(100 * np.mean([r["success"] for r in rs]), 1),
            "collisions": sum(1 for r in rs for i in r["infractions"] if i["type"].startswith("collision")),
            "red_lights": sum(1 for r in rs for i in r["infractions"] if i["type"] == "red_light"),
            "mean_speed": round(np.mean([r["mean_speed"] for r in rs]), 2),
            "max_jerk": round(np.mean([r["max_jerk"] for r in rs]), 2),
            "max_lat_accel": round(np.mean([r["max_lat_accel"] for r in rs]), 2),
            "mean_lat_error": round(np.mean([r["mean_lat_error"] for r in rs]), 3),
            "det_recall": round(np.mean([r["det_recall"] for r in rs]), 3) if "det_recall" in rs[0] else "",
            "det_precision": round(np.mean([r["det_precision"] for r in rs]), 3) if "det_precision" in rs[0] else "",
        })
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    overall = {}
    for name in configs:
        rs = [r for (n, _), v in groups.items() if n == name for r in v]
        overall[name] = {"driving_score": round(np.mean([r["driving_score"] for r in rs]), 2),
                         "success_rate": round(100 * np.mean([r["success"] for r in rs]), 1),
                         "collisions": sum(1 for r in rs for i in r["infractions"] if i["type"].startswith("collision")),
                         "episodes": len(rs)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(overall, f, indent=2)
    with open(os.path.join(args.out, "index.jsonl"), "a") as f:
        f.write(json.dumps({"run_id": run_id, "code_hash": chash, "overall": overall,
                            "wall_s": round(time.time() - t0, 1)}) + "\n")

    print(f"run {run_id}  ({time.time() - t0:.1f}s)")
    for name, o in overall.items():
        print(f"  {name:18s} DS {o['driving_score']:6.2f}  success {o['success_rate']:5.1f}%  collisions {o['collisions']}")


if __name__ == "__main__":
    main()

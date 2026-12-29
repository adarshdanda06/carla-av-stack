"""Plot one episode: top-down path with other agents, and speed over time.

  python3 scripts/plot_episode.py pedestrian_crossing --seed 0 --config baseline
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from avstack.eval.closed_loop import run_episode  # noqa: E402
from avstack.geometry import box_corners  # noqa: E402
from run_benchmark import ABLATIONS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="baseline", choices=list(ABLATIONS))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "plots"))
    args = ap.parse_args()

    r = run_episode(args.scenario, args.seed, ABLATIONS[args.config], keep_trace=True)
    tr = r["trace"]
    route = np.array(r["route_xy"])
    xs, ys = [p["x"] for p in tr], [p["y"] for p in tr]
    ts, vs = [p["t"] for p in tr], [p["v"] for p in tr]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    ax1.plot(route[:, 0], route[:, 1], "k--", lw=1, label="route")
    sc = ax1.scatter(xs, ys, c=vs, s=4, cmap="viridis", label="ego (colour = speed)")
    for k in range(0, len(tr), 40):  # other agents every 2 s
        for (x, y, yaw, l, w, kind) in tr[k]["agents"]:
            c = box_corners(x, y, yaw, l, w)
            ax1.fill(c[:, 0], c[:, 1], color="tab:red" if kind == "pedestrian" else "tab:orange", alpha=0.25)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title(f"{args.scenario} seed {args.seed} [{args.config}]  DS {r['driving_score']}  "
                  f"infractions {[i['type'] for i in r['infractions']]}")
    fig.colorbar(sc, ax=ax1, label="speed m/s")
    ax2.plot(ts, vs)
    ax2.set_xlabel("time s")
    ax2.set_ylabel("ego speed m/s")
    reasons = [p["reason"] for p in tr]
    for k in range(1, len(tr)):
        if reasons[k] != reasons[k - 1]:
            ax2.axvline(ts[k], color="gray", lw=0.5)
            ax2.text(ts[k], max(vs) * 0.95, reasons[k], fontsize=7, rotation=90, va="top")
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.scenario}_s{args.seed}_{args.config}.png")
    fig.savefig(path, dpi=110)
    print(path)


if __name__ == "__main__":
    main()

"""Show the four camera images, the BEV prediction and the BEV ground truth for a few val frames.

  python3 scripts/plot_bev.py --model runs/<run_id>/bev.pt --frames 3
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.perception.bev_model import LSSLite  # noqa: E402
from avstack.perception.render import BEVGrid, default_rig  # noqa: E402


def to_rgb(maps: np.ndarray) -> np.ndarray:
    """(3, nx, ny) -> image with forward up: drivable grey, vehicles blue, pedestrians red."""
    img = np.ones(maps.shape[1:] + (3,)) * 0.15
    img += 0.35 * maps[2][..., None]
    img[..., 2] = np.maximum(img[..., 2], maps[0])
    img[..., 0] = np.maximum(img[..., 0], maps[1])
    return np.clip(img[::-1, ::-1], 0, 1)  # x forward -> up, y left -> left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "bev_v1.npz"))
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "plots", "bev_examples.png"))
    args = ap.parse_args()
    d = np.load(args.data)
    val = np.where(d["is_val"])[0]
    lab = d["labels"][val]
    # pick busy frames
    busy = val[np.argsort(-lab[:, 0].sum(axis=(1, 2)).astype(np.int64))[: args.frames * 8: 8]]
    model = LSSLite(default_rig(), BEVGrid())
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    fig, axes = plt.subplots(len(busy), 6, figsize=(16, 2.8 * len(busy)),
                             gridspec_kw={"width_ratios": [2, 2, 2, 2, 1.25, 1.25]})
    names = ["front", "left", "back", "right"]
    for r, i in enumerate(busy):
        imgs = d["images"][i]
        with torch.no_grad():
            p = model(torch.from_numpy(imgs[None]).permute(0, 1, 4, 2, 3).float() / 255)[0].sigmoid().numpy()
        for c in range(4):
            axes[r, c].imshow(imgs[c])
            axes[r, c].set_title(names[c], fontsize=8)
        axes[r, 4].imshow(to_rgb(p))
        axes[r, 4].set_title("predicted BEV", fontsize=8)
        axes[r, 5].imshow(to_rgb(d["labels"][i].astype(float)))
        axes[r, 5].set_title("ground truth", fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(args.out)


if __name__ == "__main__":
    main()

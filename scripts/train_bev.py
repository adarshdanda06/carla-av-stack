"""Train the camera-to-BEV model on recorded frames and log everything under runs/.

  python3 scripts/train_bev.py --data data/bev_v1.npz --epochs 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.perception.bev_model import LSSLite, bev_loss  # noqa: E402
from avstack.perception.render import CLASSES, BEVGrid, default_rig  # noqa: E402


def batches(n, bs, rng):
    order = rng.permutation(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


def dilate_peds(labels: np.ndarray) -> torch.Tensor:
    """Pedestrians fill about one BEV cell, too few to learn from. Grow them to 3x3 cells;
    detection still takes the blob centre, so positions stay accurate."""
    y = torch.from_numpy(labels).float()
    y[:, 1] = torch.nn.functional.max_pool2d(y[:, 1:2], 3, stride=1, padding=1)[:, 0]
    return y


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 1, 4, 2, 3).float().div_(255.0)


@torch.no_grad()
def evaluate(model, X, Y, bs=32):
    model.eval()
    inter = np.zeros(len(CLASSES))
    union = np.zeros(len(CLASSES))
    losses = []
    for i in range(0, len(X), bs):
        logits = model(to_tensor(X[i:i + bs]))
        tgt = dilate_peds(Y[i:i + bs])
        losses.append(float(bev_loss(logits, tgt)))
        pred = logits.sigmoid() > 0.5
        t = tgt.bool()
        inter += (pred & t).sum(dim=(0, 2, 3)).numpy()
        union += (pred | t).sum(dim=(0, 2, 3)).numpy()
    model.train()
    return float(np.mean(losses)), {c: round(float(inter[k] / max(union[k], 1)), 4) for k, c in enumerate(CLASSES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "bev_v1.npz"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--init", help="start from these weights (fine-tune) instead of from scratch")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    d = np.load(args.data)
    X, Y, val = d["images"], d["labels"], d["is_val"]
    Xtr, Ytr, Xva, Yva = X[~val], Y[~val], X[val], Y[val]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-bev-{hashlib.sha1(stamp.encode()).hexdigest()[:6]}"
    out = os.path.join(args.out, run_id)
    os.makedirs(out, exist_ok=True)
    grid = BEVGrid()
    model = LSSLite(default_rig(), grid)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
    n_params = sum(p.numel() for p in model.parameters())
    meta = {"run_id": run_id, "data": os.path.basename(args.data), "init": os.path.basename(os.path.dirname(args.init)) if args.init else None, "train_frames": int(len(Xtr)),
            "val_frames": int(len(Xva)), "params": n_params, "args": vars(args)}
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(meta, f, indent=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    best = -1.0
    t0 = time.time()
    for ep in range(args.epochs):
        tl = []
        for b in batches(len(Xtr), args.bs, rng):
            imgs = Xtr[b]
            if rng.random() < 0.5:  # brightness jitter on top of the renderer's own
                imgs = np.clip(imgs.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
            loss = bev_loss(model(to_tensor(imgs)), dilate_peds(Ytr[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl.append(float(loss.detach()))
        vl, iou = evaluate(model, Xva, Yva)
        rec = {"epoch": ep + 1, "train_loss": round(float(np.mean(tl)), 4), "val_loss": round(vl, 4),
               "val_iou": iou, "elapsed_s": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        score = iou["vehicle"] + iou["pedestrian"]
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(out, "bev.pt"))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"best_val_vehicle_plus_ped_iou": round(best, 4), "final": rec}, f, indent=2)
    with open(os.path.join(args.out, "index.jsonl"), "a") as f:
        f.write(json.dumps({"run_id": run_id, "kind": "bev_train", "final": rec}) + "\n")
    print("saved", os.path.join(out, "bev.pt"))


if __name__ == "__main__":
    main()

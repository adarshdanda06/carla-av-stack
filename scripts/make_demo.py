"""Make a demo GIF of the camera-driven stack: four cameras on top, and below them the
predicted BEV map with tracked objects (cyan) over ground-truth boxes (white).

  python3 scripts/make_demo.py parked_car_oncoming --model runs/<run_id>/bev.pt --seed 1
  python3 scripts/make_demo.py unprotected_left --model ... --predictor ... --radar   # adds a 150 m radar view
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.geometry import box_corners  # noqa: E402
from avstack.perception.render import BEVGrid, MapRaster, SurroundRenderer  # noqa: E402
from avstack.sim.scenarios import SCENARIOS  # noqa: E402
from avstack.sim.toyworld import ToyWorld  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402

SCALE = 4  # BEV pixels per cell


def bev_panel(probs, grid, ego, gt, tracks):
    nx, ny = grid.shape
    img = np.zeros((nx, ny, 3), dtype=np.float32) + 25
    img += probs[2][..., None] * 55
    img[..., 2] = np.maximum(img[..., 2], probs[0] * 255)
    img[..., 0] = np.maximum(img[..., 0], probs[1] * 255)
    im = Image.fromarray(img[::-1, ::-1].astype(np.uint8)).resize((ny * SCALE, nx * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(im)
    c, s = np.cos(ego.yaw), np.sin(ego.yaw)

    def to_px(px, py):
        dx, dy = px - ego.x, py - ego.y
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        return ((grid.y_max - ey) / grid.res * SCALE, (grid.x_max - ex) / grid.res * SCALE)

    for agents, color in ((gt, (255, 255, 255)), (tracks, (0, 255, 255))):
        for a in agents:
            pts = [to_px(*p) for p in box_corners(a.x, a.y, a.yaw, a.length, a.width)]
            d.polygon(pts, outline=color)
    ego_pts = [to_px(*p) for p in box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)]
    d.polygon(ego_pts, fill=(60, 220, 60))
    return im


def radar_panel(ego, route, gt, tracks, cone, width_px, ahead=160.0, behind=20.0, half=20.0):
    """Long top-down strip in the ego frame: route, radar cone, ground truth (white), tracks (cyan)."""
    scale = width_px / (ahead + behind)
    h = int(2 * half * scale)
    im = Image.new("RGB", (width_px, h), (18, 18, 18))
    d = ImageDraw.Draw(im)
    c, s = np.cos(ego.yaw), np.sin(ego.yaw)

    def to_px(px, py):
        dx, dy = px - ego.x, py - ego.y
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        return ((ex + behind) * scale, (half - ey) * scale)

    d.line([to_px(*p) for p in route.xy[::4]], fill=(70, 70, 70), width=max(int(3.5 * scale), 1))
    if cone is not None:
        rr, a = cone
        o = to_px(ego.x, ego.y)
        for sign in (-1, 1):
            wx = ego.x + rr * np.cos(ego.yaw + sign * a)
            wy = ego.y + rr * np.sin(ego.yaw + sign * a)
            d.line([o, to_px(wx, wy)], fill=(120, 90, 30))
    for agents, color in ((gt, (255, 255, 255)), (tracks, (0, 255, 255))):
        for ag in agents:
            d.polygon([to_px(*p) for p in box_corners(ag.x, ag.y, ag.yaw, ag.length, ag.width)], outline=color)
    d.polygon([to_px(*p) for p in box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)], fill=(60, 220, 60))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--predictor", default="", help="learned predictor weights (default: constant velocity)")
    ap.add_argument("--radar", action="store_true", help="fuse the forward radar and draw a 150 m view")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "docs", "plots", f"demo_{args.scenario}.gif")

    sc = SCENARIOS[args.scenario](np.random.default_rng(args.seed))
    raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes, [l.stop_s for l in sc.lights],
                       extra_roads=sc.extra_roads)
    renderer = SurroundRenderer(raster)
    grid = BEVGrid()
    world = ToyWorld(sc)
    cfg = StackConfig(perception="camera", model_path=args.model)
    if args.predictor:
        cfg = StackConfig(perception="camera", model_path=args.model, prediction="learned", predictor_path=args.predictor)
    cfg = replace(cfg, radar=args.radar)
    stack = DrivingStack(sc.route, cfg, seed=args.seed, lanes=sc.lanes, opposing_lanes=sc.opposing_lanes,
                         crossing_lanes=[r[0] for r in sc.extra_roads])
    radar_sim = None
    if args.radar:
        from avstack.perception.radar import RadarSim
        poles = np.vstack([sc.route.offset(sc.road_left + 2.0)[::30], sc.route.offset(-(sc.road_right + 2.0))[::30]])
        radar_sim = RadarSim(seed=args.seed, roadside=poles)
    rng = np.random.default_rng(args.seed + 777)
    frames, tick = [], 0
    while world.t < (sc.time_limit or 60) and world.ego_s() < sc.route.length - 6:
        obs = world.observe()
        if tick % 2 == 0:
            e = world.ego
            obs = replace(obs, images=renderer.render(e.x, e.y, e.yaw, obs.agents, rng))
            if radar_sim is not None:
                obs = replace(obs, radar=radar_sim.scan(e, obs.agents))
        u = stack.step(obs, world.dt)
        if tick % 8 == 0 and obs.images is not None:
            cams = np.concatenate([np.kron(im, np.ones((2, 2, 1), dtype=np.uint8)) for im in obs.images], axis=1)
            top = Image.fromarray(cams)
            bev = bev_panel(stack.last_probs, grid, obs.ego, obs.agents, stack.tracker.agents())
            strip = None
            if radar_sim is not None:
                strip = radar_panel(obs.ego, sc.route, obs.agents, stack.tracker.agents(),
                                    getattr(stack.planner, "radar_cone", None), top.width)
            extra = strip.height + 4 if strip is not None else 0
            canvas = Image.new("RGB", (top.width, top.height + bev.height + 18 + extra), (10, 10, 10))
            canvas.paste(top, (0, 0))
            canvas.paste(bev, ((top.width - bev.width) // 2, top.height + 18))
            if strip is not None:
                canvas.paste(strip, (0, top.height + 18 + bev.height + 4))
            ImageDraw.Draw(canvas).text((8, top.height + 3),
                                        f"t={world.t:5.1f}s  v={obs.ego.speed:4.1f} m/s  {stack.last_plan.reason}",
                                        fill=(230, 230, 230))
            frames.append(canvas)
        world.step(u)
        tick += 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=200, loop=0, optimize=True)
    print(out, len(frames), "frames")


if __name__ == "__main__":
    main()

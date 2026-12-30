"""Long-range lane occupancy from the narrow forward camera.

The BEV model only sees 45 m ahead, but passing through an oncoming lane or turning
across it needs 70 to 140 m of view at town speeds. This small network looks at the
tele image and says, for the ego's lane and the lane to its left, which 5 m distance
bins out to 160 m hold a vehicle. Its hits become coarse far detections (position along
the lane plus a large error bar) that the Kalman tracker turns into tracks with a
closing speed, so the planner can judge gaps far beyond the BEV grid.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn

from avstack.geometry import Polyline
from avstack.perception.bev_perception import Detection

LANES = (0.0, 3.5)  # lane centres, metres left of the route
BIN = 5.0
N_BINS = 32  # 0 to 160 m
MIN_RANGE = 40.0  # nearer than this the BEV model is better; ignore long-range hits there


HALF_FOV = np.radians(14.0)  # just inside the tele camera's 30 degree view


def lane_labels(route: Polyline, s_ego: float, agents, ego=None) -> np.ndarray:
    """(len(LANES), N_BINS) 0/1 targets: a vehicle centre in that lane and distance bin.
    With ``ego`` given, only vehicles inside the tele camera's view count, so the network is
    never asked about cars around a bend that the camera can't see."""
    y = np.zeros((len(LANES), N_BINS), dtype=np.uint8)
    for a in agents:
        if a.kind == "pedestrian":
            continue
        if ego is not None:
            bearing = np.arctan2(a.y - ego.y, a.x - ego.x) - ego.yaw
            if abs((bearing + np.pi) % (2 * np.pi) - np.pi) > HALF_FOV:
                continue
        s, d, _ = route.project(a.x, a.y)
        ahead = s - s_ego
        if not 0.0 < ahead < BIN * N_BINS:
            continue
        for li, lane in enumerate(LANES):
            if abs(d - lane) < 1.75:
                y[li, int(ahead // BIN)] = 1
    return y


class LongRangeNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout, pool=True):
            layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 48), block(48, 64, pool=False))
        # keep the vertical layout (distance shows up as image height) and pool across width
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 12 * 4, 256), nn.ReLU(inplace=True),
                                  nn.Linear(256, len(LANES) * N_BINS))
        self.pool = nn.AdaptiveMaxPool2d((12, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).view(-1, len(LANES), N_BINS)


class LongRangePerception:
    def __init__(self, model_path: str, thr: float = 0.5):
        self.net = LongRangeNet()
        self.net.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.net.eval()
        self.thr = thr

    @torch.no_grad()
    def __call__(self, image: np.ndarray, route: Polyline, s_ego: float) -> List[Detection]:
        x = torch.from_numpy(image[None]).permute(0, 3, 1, 2).float().div_(255.0)
        p = self.net(x)[0].sigmoid().numpy()
        out = []
        for li, lane in enumerate(LANES):
            hits = np.where(p[li] > self.thr)[0]
            # merge neighbouring bins into one object at their probability-weighted centre
            groups = np.split(hits, np.where(np.diff(hits) > 1)[0] + 1) if len(hits) else []
            for g in groups:
                centre = float(np.average((g + 0.5) * BIN, weights=p[li, g]))
                if centre < MIN_RANGE:
                    continue
                x0, y0, yaw = route.point_at(s_ego + centre)
                out.append(Detection("vehicle", x0 - lane * np.sin(yaw), y0 + lane * np.cos(yaw), yaw,
                                     float(p[li, g].max()), std=2.0 + 0.03 * centre))
        return out

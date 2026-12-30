"""Learned trajectory prediction: a small MLP from 1 s of history (plus road and ego
context) to 4 s of future positions, all in the agent's own frame.

Inputs per agent (agent frame = origin at the agent, x along its heading):
  - past 10 positions at 0.1 s steps (1 s of history)
  - speed, and a one-hot for vehicle / pedestrian
  - road context: the agent's lateral offset from the route and the route's heading
    relative to the agent at the agent's position and 10 m and 20 m further on
  - ego position and velocity in the agent frame (cut-ins depend on the ego)
Output: 20 future positions at 0.2 s steps (4 s), as offsets in the agent frame.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from avstack.geometry import Polyline, wrap_angle
from avstack.types import Agent, EgoState, PredictedTrajectory

HIST = 10  # samples at HIST_DT
HIST_DT = 0.1
FUT = 20  # samples at FUT_DT
FUT_DT = 0.2
N_FEAT = HIST * 2 + 3 + 4 + 4


def agent_frame(dx: np.ndarray, dy: np.ndarray, yaw: float):
    c, s = np.cos(yaw), np.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def features(hist_xy: np.ndarray, agent: Agent, route: Polyline, ego: EgoState) -> np.ndarray:
    """hist_xy: (HIST, 2) world positions, oldest first, last = now."""
    hx, hy = agent_frame(hist_xy[:, 0] - agent.x, hist_xy[:, 1] - agent.y, agent.yaw)
    kind = [1.0, 0.0] if agent.kind != "pedestrian" else [0.0, 1.0]
    s, d, _ = route.project(agent.x, agent.y)
    road = [np.clip(d, -10, 10) / 5.0]
    for ahead in (0.0, 10.0, 20.0):
        _, _, ryaw = route.point_at(s + ahead)
        road.append(wrap_angle(ryaw - agent.yaw))
    ex, ey = agent_frame(np.array([ego.x - agent.x]), np.array([ego.y - agent.y]), agent.yaw)
    evx, evy = agent_frame(np.array([ego.speed * np.cos(ego.yaw)]), np.array([ego.speed * np.sin(ego.yaw)]), agent.yaw)
    egof = [np.clip(ex[0], -50, 50) / 20.0, np.clip(ey[0], -50, 50) / 20.0, evx[0] / 10.0, evy[0] / 10.0]
    return np.concatenate([hx / 10.0, hy / 10.0, [agent.speed / 10.0], kind, road, egof]).astype(np.float32)


class PredictorNet(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, FUT * 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, FUT, 2) future offsets in the agent frame, metres."""
        speed = x[:, HIST * 2: HIST * 2 + 1] * 10.0
        t = torch.arange(1, FUT + 1, dtype=x.dtype) * FUT_DT
        cv = torch.stack([speed * t, torch.zeros_like(speed * t)], dim=-1)  # constant-velocity prior
        return cv + self.net(x).view(-1, FUT, 2)  # the network learns the correction


class LearnedPredictor:
    """Drop-in replacement for KinematicPredictor."""

    def __init__(self, model_path: str, route: Polyline, threads: int = 1):
        torch.set_num_threads(threads)
        self.net = PredictorNet()
        self.net.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.net.eval()
        self.route = route
        self.times = np.arange(1, FUT + 1) * FUT_DT
        self._hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=200))
        self.ego: Optional[EgoState] = None

    def reset(self):
        self._hist.clear()

    def _history(self, aid: int, t: float, now_xy, vel=(0.0, 0.0)) -> np.ndarray:
        """Past positions at the network's history times. For a track younger than the history
        window, the missing past is filled by running its current velocity backwards; padding
        with the first position instead would show a car that has just been picked up at 100 m
        (radar) as standing still, and the network would predict it stays there."""
        h = self._hist[aid]
        h.append((t, now_xy[0], now_xy[1]))
        ts = np.array([p[0] for p in h])
        xs = np.array([p[1] for p in h])
        ys = np.array([p[2] for p in h])
        want = t - HIST_DT * np.arange(HIST - 1, -1, -1)
        if len(h) == 1:
            out = np.tile(np.asarray(now_xy, dtype=float), (HIST, 1))
        else:
            out = np.stack([np.interp(want, ts, xs), np.interp(want, ts, ys)], axis=1)
        early = want < ts[0]
        if early.any():
            dt0 = (want[early] - ts[0])[:, None]
            out[early] = np.array([xs[0], ys[0]]) + dt0 * np.asarray(vel, dtype=float)
        return out

    @torch.no_grad()
    def predict(self, t: float, agents: List[Agent]) -> List[PredictedTrajectory]:
        if not agents:
            return []
        ego = self.ego or EgoState(0, 0, 0, 0)
        feats = np.stack([features(self._history(a.id, t, (a.x, a.y), (a.speed * np.cos(a.yaw), a.speed * np.sin(a.yaw))),
                                   a, self.route, ego) for a in agents])
        off = self.net(torch.from_numpy(feats)).numpy()  # (N, FUT, 2) agent frame
        out = []
        for a, o in zip(agents, off):
            if a.kind == "static" or a.speed < 0.5:
                # Standing still: stay put. The network works in the agent's own frame, and a
                # stopped car's heading from the camera can be flipped or off, which made it
                # predict a parked car sliding 25 m sideways in 4 s.
                o = np.zeros_like(o)
            c, s = np.cos(a.yaw), np.sin(a.yaw)
            xy = np.stack([a.x + c * o[:, 0] - s * o[:, 1], a.y + s * o[:, 0] + c * o[:, 1]], axis=1)
            d = np.diff(np.vstack([[a.x, a.y], xy]), axis=0)
            yaw = np.where(np.linalg.norm(d, axis=1) > 0.05, np.arctan2(d[:, 1], d[:, 0]), a.yaw)
            out.append(PredictedTrajectory(agent=a, times=self.times.copy(), xy=xy, yaw=yaw))
        return out

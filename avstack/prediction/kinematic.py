"""Simple motion prediction for other agents.

Three models, so prediction can be ablated:
- "static": the agent stays where it is (no prediction)
- "cv": constant velocity along the current heading
- "ctrv": constant speed and turn rate, with the turn rate estimated from recent history
A learned predictor replaces these in milestone 3.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List

import numpy as np

from avstack.geometry import wrap_angle
from avstack.types import Agent, PredictedTrajectory


class KinematicPredictor:
    def __init__(self, model: str = "cv", horizon: float = 4.0, dt: float = 0.2, history: int = 5):
        if model not in ("static", "cv", "ctrv"):
            raise ValueError(f"unknown prediction model {model!r}")
        self.model = model
        self.times = np.arange(dt, horizon + 1e-9, dt)
        self._hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history))

    def reset(self):
        self._hist.clear()

    def _yaw_rate(self, agent: Agent) -> float:
        h = self._hist[agent.id]
        if len(h) < 2:
            return 0.0
        (t0, y0), (t1, y1) = h[0], h[-1]
        if t1 - t0 < 1e-3:
            return 0.0
        return float(np.clip(wrap_angle(y1 - y0) / (t1 - t0), -1.0, 1.0))

    def predict(self, t: float, agents: List[Agent]) -> List[PredictedTrajectory]:
        out = []
        for a in agents:
            self._hist[a.id].append((t, a.yaw))
            T = self.times
            if self.model == "static" or a.kind == "static":
                xy = np.tile([a.x, a.y], (len(T), 1))
                yaw = np.full(len(T), a.yaw)
            else:
                w = self._yaw_rate(a) if self.model == "ctrv" else 0.0
                yaw = a.yaw + w * T
                if abs(w) < 1e-3:
                    xy = np.stack([a.x + a.speed * T * np.cos(a.yaw), a.y + a.speed * T * np.sin(a.yaw)], axis=1)
                else:
                    r = a.speed / w
                    xy = np.stack([a.x + r * (np.sin(yaw) - np.sin(a.yaw)),
                                   a.y - r * (np.cos(yaw) - np.cos(a.yaw))], axis=1)
            out.append(PredictedTrajectory(agent=a, times=T.copy(), xy=xy, yaw=yaw))
        return out

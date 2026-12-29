"""The full driving stack: perception -> prediction -> planning -> control.

Perception is a pass-through for now (the toy world hands over ground-truth agents).
Milestone 2 swaps in the camera-to-BEV model; nothing else here changes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from avstack.control.controllers import VehicleController
from avstack.geometry import Polyline
from avstack.planning.rule_planner import PlannerConfig, RulePlanner
from avstack.prediction.kinematic import KinematicPredictor
from avstack.types import Control, Observation, Plan


@dataclass
class StackConfig:
    lateral: str = "pure_pursuit"  # or "stanley"
    prediction: str = "cv"  # "static", "cv" or "ctrv"
    use_prediction: bool = True
    # Stand-in for a real detector until the camera model exists: position noise (m),
    # heading noise (rad) and the chance an agent is missed in a given frame.
    pos_noise: float = 0.0
    yaw_noise: float = 0.0
    miss_rate: float = 0.0


class DrivingStack:
    def __init__(self, route: Polyline, cfg: StackConfig = None, seed: int = 0):
        self.cfg = cfg or StackConfig()
        self.rng = np.random.default_rng(seed + 10_000)
        self.predictor = KinematicPredictor(model=self.cfg.prediction)
        self.planner = RulePlanner(route, PlannerConfig(use_prediction=self.cfg.use_prediction))
        self.controller = VehicleController(lateral=self.cfg.lateral)
        self.last_plan: Plan = None

    def perceive(self, obs: Observation):
        """Ground truth for now, optionally corrupted to mimic a detector."""
        c = self.cfg
        if c.pos_noise == 0 and c.yaw_noise == 0 and c.miss_rate == 0:
            return obs.agents
        out = []
        for a in obs.agents:
            if self.rng.random() < c.miss_rate:
                continue
            dx, dy = self.rng.normal(0, c.pos_noise, 2)
            out.append(replace(a, x=a.x + dx, y=a.y + dy, yaw=a.yaw + self.rng.normal(0, c.yaw_noise),
                               speed=max(0.0, a.speed + self.rng.normal(0, c.pos_noise))))
        return out

    def step(self, obs: Observation, dt: float) -> Control:
        obs = replace(obs, agents=self.perceive(obs))
        preds = self.predictor.predict(obs.t, obs.agents)
        self.last_plan = self.planner.plan(obs, preds, dt)
        return self.controller.step(obs.ego, self.last_plan, dt)

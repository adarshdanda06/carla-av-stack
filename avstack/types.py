"""Shared data types. These are the only things modules pass to each other."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class EgoState:
    x: float
    y: float
    yaw: float  # radians, world frame
    speed: float  # m/s, along heading
    steer: float = 0.0  # current road-wheel angle, radians
    accel: float = 0.0  # current longitudinal acceleration, m/s^2
    length: float = 4.8
    width: float = 2.0
    wheelbase: float = 2.9


@dataclass
class Agent:
    """Another road user, as seen by the ego (from the sim, or later from perception)."""
    id: int
    kind: str  # "vehicle", "pedestrian" or "static"
    x: float
    y: float
    yaw: float
    speed: float
    length: float
    width: float


@dataclass
class TrafficLight:
    """A stop line on the route, given as arc length along the route."""
    stop_s: float
    state: str  # "red", "yellow" or "green"


@dataclass
class Observation:
    """Everything the stack sees in one tick."""
    t: float
    ego: EgoState
    agents: List[Agent] = field(default_factory=list)
    lights: List[TrafficLight] = field(default_factory=list)
    speed_limit: float = 13.9  # m/s (50 km/h)
    images: Optional[np.ndarray] = None  # (n_cams, H, W, 3) uint8 on camera frames, else None
    tele_image: Optional[np.ndarray] = None  # (H, W, 3) narrow forward camera for traffic lights
    radar: Optional[list] = None  # forward radar points (avstack.perception.radar.RadarPoint) on sensor frames


@dataclass
class PredictedTrajectory:
    agent: Agent
    times: np.ndarray  # (T,)
    xy: np.ndarray  # (T, 2)
    yaw: np.ndarray  # (T,)


@dataclass
class Plan:
    """Planner output. The controller tracks ``path_xy`` at ``target_speed``."""
    path_xy: np.ndarray  # (N, 2) points ahead of the ego, along the route
    target_speed: float
    target_accel: float  # feedforward acceleration, m/s^2
    reason: str = "cruise"  # why the planner chose this speed, for logs
    lead_gap: Optional[float] = None


@dataclass
class Control:
    """Same convention as carla.VehicleControl."""
    throttle: float = 0.0  # [0, 1]
    brake: float = 0.0  # [0, 1]
    steer: float = 0.0  # [-1, 1]; positive steers left here (CARLA flips the sign)

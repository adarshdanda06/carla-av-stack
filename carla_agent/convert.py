"""Frame conversions between CARLA and avstack. No carla import, so it is unit-tested here.

CARLA's world frame is left-handed: x forward/east, y to the right/south, yaw in degrees
growing clockwise seen from above. avstack is right-handed: y to the left, yaw in radians
growing counter-clockwise. Flipping y (and yaw) maps one onto the other, and a left turn
stays a left turn. CARLA's steer is +1 for full right, so the steer sign flips too.
"""
from __future__ import annotations

import math
from typing import Tuple


def carla_to_xy(x: float, y: float) -> Tuple[float, float]:
    return x, -y


def carla_yaw_to_rad(yaw_deg: float) -> float:
    return -math.radians(yaw_deg)


def avstack_steer_to_carla(steer: float) -> float:
    return -steer


def speed_from_velocity(vx: float, vy: float, vz: float = 0.0) -> float:
    return math.sqrt(vx * vx + vy * vy + vz * vz)


def kmh_to_ms(v: float) -> float:
    return v / 3.6

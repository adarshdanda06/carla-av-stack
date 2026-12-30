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


# Forward radar as fitted in the toy world (avstack.perception.radar.RadarConfig): add this to
# sensors() for the SENSORS track. Bench2Drive's leaderboard 2.0 rules allow up to 2 radars.
RADAR_SPEC = {"type": "sensor.other.radar", "id": "radar_front", "x": 2.4, "y": 0.0, "z": 0.7,
              "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "horizontal_fov": 45, "vertical_fov": 5,
              "range": 150, "points_per_second": 1500}


def carla_radar_to_points(raw):
    """CARLA radar data (N, 4) as the leaderboard hands it over: velocity, azimuth, altitude,
    depth per row (check the column order on first launch). CARLA's frame is left-handed with
    +y to the right, so azimuth flips sign. CARLA reports velocity toward the sensor as
    negative, the same convention as RadarPoint; verify the sign with a car driving at us."""
    from avstack.perception.radar import RadarPoint
    import numpy as np
    raw = np.asarray(raw)
    return [RadarPoint(depth=float(r[3]), azimuth=-float(r[1]), velocity=float(r[0])) for r in raw]

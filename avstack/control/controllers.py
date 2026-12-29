"""Low-level controllers: turn a Plan into throttle, brake and steer.

Longitudinal: PID on speed error plus the planner's feedforward acceleration.
Lateral: pure pursuit or Stanley (switchable, so we can ablate them).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avstack.geometry import Polyline, wrap_angle
from avstack.types import Control, EgoState, Plan


@dataclass
class PIDGains:
    kp: float = 0.8
    ki: float = 0.05
    kd: float = 0.02
    i_limit: float = 3.0


class SpeedPID:
    def __init__(self, gains: PIDGains = None, max_accel: float = 3.0, max_decel: float = 8.0):
        self.g = gains or PIDGains()
        self.max_accel = max_accel
        self.max_decel = max_decel
        self.i = 0.0
        self.prev_err = None

    def reset(self):
        self.i, self.prev_err = 0.0, None

    def accel_command(self, v: float, v_ref: float, a_ff: float, dt: float) -> float:
        err = v_ref - v
        self.i = float(np.clip(self.i + err * dt, -self.g.i_limit, self.g.i_limit))
        d = 0.0 if self.prev_err is None else (err - self.prev_err) / dt
        self.prev_err = err
        a = a_ff + self.g.kp * err + self.g.ki * self.i + self.g.kd * d
        return float(np.clip(a, -self.max_decel, self.max_accel))

    def to_pedals(self, a: float, v: float):
        """Map a desired acceleration to throttle and brake in [0, 1]."""
        if v < 0.1 and a <= 0.0:
            return 0.0, 1.0  # hold the car when stopped
        if a >= 0.0:
            return float(np.clip(a / self.max_accel, 0, 1)), 0.0
        return 0.0, float(np.clip(-a / self.max_decel, 0, 1))


class PurePursuit:
    """Steer toward a point a speed-dependent distance down the path."""

    def __init__(self, k_lookahead: float = 0.6, min_lookahead: float = 4.0, max_steer: float = 0.6):
        self.k = k_lookahead
        self.min_ld = min_lookahead
        self.max_steer = max_steer

    def steer_angle(self, ego: EgoState, path: Polyline) -> float:
        # Pure pursuit is defined from the rear axle.
        rx = ego.x - ego.wheelbase / 2 * np.cos(ego.yaw)
        ry = ego.y - ego.wheelbase / 2 * np.sin(ego.yaw)
        s0, _, _ = path.project(rx, ry)
        ld = max(self.min_ld, self.k * ego.speed)
        tx, ty, _ = path.point_at(s0 + ld)
        alpha = wrap_angle(np.arctan2(ty - ry, tx - rx) - ego.yaw)
        delta = np.arctan2(2.0 * ego.wheelbase * np.sin(alpha), ld)
        return float(np.clip(delta, -self.max_steer, self.max_steer))


class Stanley:
    """Heading error plus a cross-track term measured at the front axle."""

    def __init__(self, k: float = 1.0, k_soft: float = 1.0, max_steer: float = 0.6):
        self.k = k
        self.k_soft = k_soft
        self.max_steer = max_steer

    def steer_angle(self, ego: EgoState, path: Polyline) -> float:
        fx = ego.x + ego.wheelbase / 2 * np.cos(ego.yaw)
        fy = ego.y + ego.wheelbase / 2 * np.sin(ego.yaw)
        s, lat, _ = path.project(fx, fy)
        _, _, path_yaw = path.point_at(s)
        heading_err = wrap_angle(path_yaw - ego.yaw)
        # lat > 0 means we are left of the path, so steer right (negative).
        cross = np.arctan2(-self.k * lat, self.k_soft + ego.speed)
        return float(np.clip(heading_err + cross, -self.max_steer, self.max_steer))


class LQRLateral:
    """LQR on the kinematic lateral error model, plus curvature feedforward.

    State x = [lateral error e, heading error psi], input = road-wheel angle delta:
        e[k+1]   = e[k] + v*dt*psi[k]
        psi[k+1] = psi[k] + v*dt/L*delta[k] - v*dt*kappa
    The gain is recomputed for the current speed by iterating the Riccati equation.
    Curvature feedforward is read slightly ahead of the car to make up for steering lag.
    """

    def __init__(self, q_lat: float = 5.0, q_yaw: float = 3.0, r: float = 4.0, dt: float = 0.05,
                 preview: float = 0.25, max_steer: float = 0.6):
        self.Q = np.diag([q_lat, q_yaw])
        self.R = r
        self.dt = dt
        self.preview = preview
        self.max_steer = max_steer
        self._cache = {}

    def gain(self, v: float, L: float) -> np.ndarray:
        key = round(max(v, 0.5), 1)
        if key in self._cache:
            return self._cache[key]
        A = np.array([[1.0, key * self.dt], [0.0, 1.0]])
        B = np.array([[0.0], [key * self.dt / L]])
        P = self.Q.copy()
        for _ in range(500):
            K = np.linalg.solve(self.R + B.T @ P @ B, B.T @ P @ A)
            P_new = self.Q + A.T @ P @ (A - B @ K)
            if np.max(np.abs(P_new - P)) < 1e-9:
                P = P_new
                break
            P = P_new
        K = np.linalg.solve(self.R + B.T @ P @ B, B.T @ P @ A)
        self._cache[key] = K
        return K

    def steer_angle(self, ego: EgoState, path: Polyline) -> float:
        # Errors at the car's centre; curvature read a little ahead to make up for steering lag.
        s, lat, _ = path.project(ego.x, ego.y)
        _, _, path_yaw = path.point_at(s)
        psi = wrap_angle(ego.yaw - path_yaw)
        s_ff = s + self.preview * ego.speed
        i = min(int(np.searchsorted(path.s, s_ff)), len(path.s) - 1)
        j0, j1 = max(i - 4, 0), min(i + 4, len(path.yaw) - 1)
        kappa = 0.0 if j1 == j0 else wrap_angle(path.yaw[j1] - path.yaw[j0]) / (path.s[j1] - path.s[j0])
        K = self.gain(ego.speed, ego.wheelbase)
        delta = float(-(K @ np.array([lat, psi]))[0]) + np.arctan(ego.wheelbase * kappa)
        return float(np.clip(delta, -self.max_steer, self.max_steer))


class VehicleController:
    """Combines a speed PID with a lateral controller. Output matches carla.VehicleControl."""

    def __init__(self, lateral: str = "pure_pursuit", max_steer: float = 0.6, pid: PIDGains = None):
        self.max_steer = max_steer
        self.speed = SpeedPID(pid)
        if lateral == "pure_pursuit":
            self.lat = PurePursuit(max_steer=max_steer)
        elif lateral == "stanley":
            self.lat = Stanley(max_steer=max_steer)
        elif lateral == "lqr":
            self.lat = LQRLateral(max_steer=max_steer)
        else:
            raise ValueError(f"unknown lateral controller {lateral!r}")

    def reset(self):
        self.speed.reset()

    def step(self, ego: EgoState, plan: Plan, dt: float) -> Control:
        a = self.speed.accel_command(ego.speed, plan.target_speed, plan.target_accel, dt)
        throttle, brake = self.speed.to_pedals(a, ego.speed)
        if len(plan.path_xy) >= 2:
            delta = self.lat.steer_angle(ego, Polyline(plan.path_xy, spacing=0.5))
        else:
            delta = 0.0
        return Control(throttle=throttle, brake=brake, steer=float(np.clip(delta / self.max_steer, -1, 1)))

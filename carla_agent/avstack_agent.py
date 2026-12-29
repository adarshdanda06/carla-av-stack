"""avstack as a CARLA leaderboard / Bench2Drive agent ("privileged perception" setting).

STATUS: written against the CARLA 0.9.15 and leaderboard APIs but not yet run, because
the machine it was built on has no GPU. Expect small fixes on first launch.

Perception here reads ground-truth actors from the simulator. That is the upper bound
the camera model (milestone 3) gets compared against. Everything after perception is
the same code that runs in the toy world.

Run it by copying or linking this folder into Bench2Drive's leaderboard/team_code/ and
pointing TEAM_AGENT at this file (see carla_agent/README.md).
"""
from __future__ import annotations

import os
import sys

import numpy as np

import carla
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from avstack.geometry import Polyline  # noqa: E402
from avstack.stack import DrivingStack, StackConfig  # noqa: E402
from avstack.types import Agent, EgoState, Observation, TrafficLight  # noqa: E402
from convert import (avstack_steer_to_carla, carla_to_xy, carla_yaw_to_rad,  # noqa: E402
                     kmh_to_ms, speed_from_velocity)


def get_entry_point():
    return "AvstackAgent"


class AvstackAgent(AutonomousAgent):
    PERCEPTION_RANGE = 60.0  # m

    def setup(self, path_to_conf_file):
        self.track = Track.MAP  # privileged; switch to Track.SENSORS with the camera model
        self.cfg = StackConfig()
        self.stack = None
        self.step_count = 0
        self.dt = 0.05

    def sensors(self):
        # Only a speedometer is needed while perception is privileged.
        return [{"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"}]

    # ---- route ------------------------------------------------------------------------
    def _dense_route(self) -> Polyline:
        """Join the sparse leaderboard waypoints with CARLA's route planner at 1 m spacing."""
        from agents.navigation.global_route_planner import GlobalRoutePlanner

        grp = GlobalRoutePlanner(CarlaDataProvider.get_map(), 1.0)
        pts = []
        plan = self._global_plan_world_coord
        for (t0, _), (t1, _) in zip(plan[:-1], plan[1:]):
            for wp, _ in grp.trace_route(t0.location, t1.location):
                pts.append(carla_to_xy(wp.transform.location.x, wp.transform.location.y))
        clean = [pts[0]]
        for p in pts[1:]:
            if np.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.2:
                clean.append(p)
        return Polyline(np.array(clean), spacing=0.5)

    # ---- privileged perception ----------------------------------------------------------
    def _ego_state(self, hero) -> EgoState:
        tf, vel = hero.get_transform(), hero.get_velocity()
        x, y = carla_to_xy(tf.location.x, tf.location.y)
        ext = hero.bounding_box.extent
        return EgoState(x=x, y=y, yaw=carla_yaw_to_rad(tf.rotation.yaw),
                        speed=speed_from_velocity(vel.x, vel.y, vel.z),
                        length=2 * ext.x, width=2 * ext.y)

    def _agents(self, hero):
        world = CarlaDataProvider.get_world()
        hl = hero.get_location()
        out = []
        for pattern, kind in (("vehicle.*", "vehicle"), ("walker.*", "pedestrian"), ("static.prop.*", "static")):
            for a in world.get_actors().filter(pattern):
                if a.id == hero.id or a.get_location().distance(hl) > self.PERCEPTION_RANGE:
                    continue
                tf, vel, ext = a.get_transform(), a.get_velocity(), a.bounding_box.extent
                x, y = carla_to_xy(tf.location.x, tf.location.y)
                out.append(Agent(a.id, kind, x, y, carla_yaw_to_rad(tf.rotation.yaw),
                                 speed_from_velocity(vel.x, vel.y), max(2 * ext.x, 0.5), max(2 * ext.y, 0.5)))
        return out

    def _lights(self, hero, route: Polyline, s_ego: float):
        light = hero.get_traffic_light()
        if light is None:
            return []
        state = {carla.TrafficLightState.Red: "red", carla.TrafficLightState.Yellow: "yellow"}.get(
            light.get_state(), "green")
        out = []
        for wp in light.get_stop_waypoints():
            x, y = carla_to_xy(wp.transform.location.x, wp.transform.location.y)
            s, d, _ = route.project(x, y)
            if abs(d) < 4.0 and s > s_ego - 2.0:
                out.append(TrafficLight(stop_s=s, state=state))
        return out

    def _lane_offsets(self, s_ego: float):
        """Lane centres the planner may use, measured from the route's own lane (not the car's),
        so offsets stay consistent while the car is mid-pass in the neighbouring lane."""
        x, y, _ = self.route.point_at(s_ego)
        cx, cy = carla_to_xy(x, y)  # the y flip is its own inverse
        wp = CarlaDataProvider.get_map().get_waypoint(carla.Location(x=cx, y=cy, z=0.0))
        offsets = [0.0]
        left, right = wp.get_left_lane(), wp.get_right_lane()
        if left is not None and left.lane_type == carla.LaneType.Driving:
            offsets.append(wp.lane_width)  # left of the route in avstack's frame
        if right is not None and right.lane_type == carla.LaneType.Driving:
            offsets.append(-wp.lane_width)
        return tuple(offsets)

    # ---- main loop ----------------------------------------------------------------------
    def run_step(self, input_data, timestamp):
        hero = CarlaDataProvider.get_hero_actor()
        if self.stack is None:
            self.route = self._dense_route()
            self.stack = DrivingStack(self.route, self.cfg)
        ego = self._ego_state(hero)
        s_ego, _, _ = self.route.project(ego.x, ego.y)
        if hasattr(self.stack.planner, "lat"):
            self.stack.planner.lat.lane_offsets = self._lane_offsets(s_ego)
        obs = Observation(t=timestamp, ego=ego, agents=self._agents(hero),
                          lights=self._lights(hero, self.route, s_ego),
                          speed_limit=kmh_to_ms(hero.get_speed_limit()))
        u = self.stack.step(obs, self.dt)
        self.step_count += 1
        return carla.VehicleControl(throttle=float(u.throttle), steer=float(avstack_steer_to_carla(u.steer)),
                                    brake=float(u.brake))

    def destroy(self):
        self.stack = None

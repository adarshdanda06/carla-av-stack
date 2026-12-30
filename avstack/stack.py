"""The full driving stack: perception -> prediction -> planning -> control.

Perception is a pass-through for now (the toy world hands over ground-truth agents).
Milestone 2 swaps in the camera-to-BEV model; nothing else here changes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from avstack.control.controllers import VehicleController
from avstack.geometry import Polyline
from avstack.perception.bev_perception import Detection, Tracker
from avstack.planning.lattice_planner import LatticeConfig, LatticePlanner
from avstack.planning.rule_planner import PlannerConfig, RulePlanner
from avstack.prediction.kinematic import KinematicPredictor
from avstack.types import Control, Observation, Plan


@dataclass
class StackConfig:
    lateral: str = "pure_pursuit"  # "pure_pursuit", "stanley" or "lqr"
    planner: str = "lattice"  # "lattice" (lane changes) or "rule" (stays in lane)
    prediction: str = "cv"  # "static", "cv", "ctrv" or "learned"
    predictor_path: str = ""  # weights for prediction="learned"
    use_prediction: bool = True
    # Stand-in for a real detector until the camera model exists: position noise (m),
    # heading noise (rad) and the chance an agent is missed in a given frame.
    pos_noise: float = 0.0
    yaw_noise: float = 0.0
    miss_rate: float = 0.0
    track: bool = True  # run noisy detections through the tracker (always on for camera perception)
    perception: str = "gt"  # "gt" (ground truth, optionally noised) or "camera" (learned BEV model)
    model_path: str = ""  # weights for perception="camera"
    light_model_path: str = ""  # traffic-light classifier; empty = light states come from the map
    longrange_model_path: str = ""  # tele-camera lane occupancy out to 160 m (camera perception only)
    trust_longrange: bool = False  # ablation: let the long-range model extend the sensor range to 160 m
    radar: bool = False  # fuse a forward radar (150 m, 45 degree view) into the camera tracks


class DrivingStack:
    def __init__(self, route: Polyline, cfg: StackConfig = None, seed: int = 0, lanes=(0.0,), opposing_lanes=(),
                 crossing_lanes=()):
        self.cfg = cfg or StackConfig()
        self.rng = np.random.default_rng(seed + 10_000)
        if self.cfg.prediction == "learned":
            from avstack.prediction.learned import LearnedPredictor
            self.predictor = LearnedPredictor(self.cfg.predictor_path, route)
        else:
            self.predictor = KinematicPredictor(model=self.cfg.prediction)
        pcfg = PlannerConfig(use_prediction=self.cfg.use_prediction)
        if self.cfg.planner == "lattice":
            # Ground truth sees everything; the camera BEV grid ends 44.8 m ahead. The long-range
            # tele model only adds detections (more caution); at 64% recall per frame it is not
            # trusted to declare a lane clear, so it does not extend the sensor range.
            rng_m = 44.8 if self.cfg.perception == "camera" else float("inf")
            if self.cfg.perception == "camera" and self.cfg.trust_longrange and self.cfg.longrange_model_path:
                rng_m = 160.0
            self.planner = LatticePlanner(route, pcfg, lattice=LatticeConfig(
                lane_offsets=tuple(lanes), opposing_lanes=tuple(opposing_lanes), sensor_range=rng_m))
        elif self.cfg.planner == "rule":
            self.planner = RulePlanner(route, pcfg)
        else:
            raise ValueError(f"unknown planner {self.cfg.planner!r}")
        self.planner.crossing_lanes = list(crossing_lanes)
        if self.cfg.perception == "camera":
            self.planner.sensor_range = 44.8  # see the note above on the long-range model
            if self.cfg.trust_longrange and self.cfg.longrange_model_path:
                self.planner.sensor_range = 160.0
        self.radar_cfg = None
        if self.cfg.radar and self.cfg.perception == "camera":
            from avstack.perception.radar import RadarConfig, road_points
            self.radar_cfg = RadarConfig()
            # forward view now reaches the radar's range inside its cone; to the sides, still 44.8 m
            self.planner.radar_cone = (self.radar_cfg.range_m, self.radar_cfg.half_fov)
            if isinstance(self.planner, LatticePlanner):
                self.planner.lat.sensor_range = self.radar_cfg.range_m
            self.road_pts = road_points(route, tuple(lanes) + tuple(opposing_lanes), crossing_lanes)
        self.route = route
        self.lanes, self.opposing = tuple(lanes), tuple(opposing_lanes)
        self.controller = VehicleController(lateral=self.cfg.lateral)
        self.last_plan: Plan = None
        self.tracker = Tracker(pos_std=max(self.cfg.pos_noise, 0.3))
        self.bev = None
        self.last_probs = None
        if self.cfg.perception == "camera":
            from avstack.perception.camera_perception import CameraPerception
            self.bev = CameraPerception(self.cfg.model_path)
            self.tracker = Tracker(pos_std=0.6, confirm_hits=2, max_misses=6)
        elif self.cfg.perception != "gt":
            raise ValueError(f"unknown perception {self.cfg.perception!r}")
        self.light = None
        self.light_state = {}  # stop_s -> last confident state seen by the camera
        self.longrange = None
        if self.cfg.longrange_model_path:
            from avstack.perception.longrange import LongRangePerception
            self.longrange = LongRangePerception(self.cfg.longrange_model_path)
        if self.cfg.light_model_path:
            from avstack.perception.light_model import LightPerception
            self.light = LightPerception(self.cfg.light_model_path)

    def perceive(self, obs: Observation):
        """Camera model + tracker, or ground truth optionally corrupted to mimic a detector."""
        c = self.cfg
        if self.bev is not None:
            if obs.images is not None:
                e = obs.ego
                self.last_probs, dets = self.bev(obs.images, e.x, e.y, e.yaw)
                if self.longrange is not None and obs.tele_image is not None:
                    s_ego, _, _ = self.planner.route.project(e.x, e.y, hint=self.planner._hint)
                    dets = dets + self.longrange(obs.tele_image, self.planner.route, s_ego)
                self.tracker.update(obs.t, dets)
                if self.radar_cfg is not None and obs.radar is not None:
                    from avstack.perception.radar import radar_detections
                    rdets = radar_detections(obs.radar, e, self.road_pts, self.radar_cfg)
                    # Radar corrects every track it sees, but only starts tracks beyond the cameras'
                    # view, and only for moving targets: far stationary returns are mostly poles and
                    # signs whose bearing error puts them on the road, so a stopped car out there
                    # waits for the cameras to confirm it (usual radar practice).
                    moving = [d for d in rdets if abs(d.los[2]) > 1.5]
                    still = [d for d in rdets if abs(d.los[2]) <= 1.5]
                    self.tracker.update(obs.t, moving, count_misses=False, spawn_beyond=40.0, origin=(e.x, e.y))
                    self.tracker.update(obs.t, still, count_misses=False, spawn_beyond=float("inf"),
                                        origin=(e.x, e.y))
            agents = self.tracker.agents()
            if self.radar_cfg is not None:
                agents = [self._lane_match(a, obs.ego) for a in agents]
            return agents
        if c.pos_noise == 0 and c.yaw_noise == 0 and c.miss_rate == 0:
            return obs.agents
        out = []
        for a in obs.agents:
            if self.rng.random() < c.miss_rate:
                continue
            dx, dy = self.rng.normal(0, c.pos_noise, 2)
            out.append(replace(a, x=a.x + dx, y=a.y + dy, yaw=a.yaw + self.rng.normal(0, c.yaw_noise),
                               speed=max(0.0, a.speed + self.rng.normal(0, c.pos_noise))))
        if not c.track:
            return out
        # A real detector gives no ids or speeds: keep only class, position and heading, then track.
        kind = {"static": "vehicle"}
        dets = [Detection(kind.get(a.kind, a.kind), a.x, a.y, a.yaw, 1.0) for a in out]
        self.tracker.update(obs.t, dets)
        return self.tracker.agents()

    def _lane_match(self, a, ego):
        """Map-aided tracking for far cars: radar bearing is off by a metre or two at 100 m, so a
        far car is placed in the lane that fits its direction of travel. Coming toward us on
        our road means the oncoming lane; going our way means one of ours. Near cars (camera
        range) and cars off our road are left as tracked."""
        if a.kind == "pedestrian" or a.speed < 1.5 or np.hypot(a.x - ego.x, a.y - ego.y) < 40.0:
            return a
        s, d, i = self.route.project(a.x, a.y)
        if abs(d) > 6.0 or s <= 0.0 or s >= self.route.length:
            return a
        ryaw = float(self.route.yaw[i])
        oncoming = np.cos(a.yaw - ryaw) < -0.5
        same = [l for l in self.lanes if l not in self.opposing]
        cands = self.opposing if oncoming else same
        if not cands:
            return a
        d_new = min(cands, key=lambda l: abs(l - d))
        nx, ny = -np.sin(ryaw), np.cos(ryaw)
        yaw = ryaw + np.pi if oncoming else ryaw
        return replace(a, x=a.x + (d_new - d) * nx, y=a.y + (d_new - d) * ny, yaw=float(yaw))

    def perceive_lights(self, obs: Observation):
        """Stop lines come from the map; their colour comes from the tele camera."""
        from avstack.perception.light_model import relevant_light
        s_ego, _, _ = self.planner.route.project(obs.ego.x, obs.ego.y, hint=self.planner._hint)
        i = relevant_light(obs.lights, s_ego + obs.ego.length / 2)
        if i is not None and obs.tele_image is not None:
            seen = self.light(obs.tele_image)
            if seen != "none":
                self.light_state[obs.lights[i].stop_s] = seen
        # a light the camera hasn't confirmed yet is assumed green; it gets checked as we approach
        return [replace(l, state=self.light_state.get(l.stop_s, "green")) for l in obs.lights]

    def step(self, obs: Observation, dt: float) -> Control:
        obs = replace(obs, agents=self.perceive(obs))
        if self.light is not None:
            obs = replace(obs, lights=self.perceive_lights(obs))
        if hasattr(self.predictor, "ego"):
            self.predictor.ego = obs.ego
        preds = self.predictor.predict(obs.t, obs.agents)
        self.last_plan = self.planner.plan(obs, preds, dt)
        return self.controller.step(obs.ego, self.last_plan, dt)

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from avstack.control.controllers import PurePursuit, SpeedPID, Stanley  # noqa: E402
from avstack.eval.closed_loop import run_episode  # noqa: E402
from avstack.eval.metrics import InfractionMonitor  # noqa: E402
from avstack.geometry import Polyline, box_corners, boxes_overlap  # noqa: E402
from avstack.planning.rule_planner import IDMParams, idm_accel  # noqa: E402
from avstack.prediction.kinematic import KinematicPredictor  # noqa: E402
from avstack.sim.scenarios import SCENARIOS  # noqa: E402
from avstack.stack import StackConfig  # noqa: E402
from avstack.types import Agent, EgoState  # noqa: E402


# ---- geometry ---------------------------------------------------------------
def test_project_signed_offset():
    line = Polyline(np.array([[0, 0], [100, 0]]))
    s, d, _ = line.project(30.0, 2.0)
    assert s == pytest.approx(30.0, abs=0.3)
    assert d == pytest.approx(2.0, abs=1e-6)
    assert line.project(30.0, -1.5)[1] < 0


def test_box_overlap():
    a = box_corners(0, 0, 0, 4, 2)
    assert boxes_overlap(a, box_corners(3.5, 0, 0, 4, 2))
    assert not boxes_overlap(a, box_corners(4.5, 0, 0, 4, 2))
    assert boxes_overlap(a, box_corners(2.5, 1.5, np.pi / 4, 4, 2))


# ---- control ----------------------------------------------------------------
def test_pid_pedals():
    pid = SpeedPID()
    assert pid.accel_command(0.0, 10.0, 0.0, 0.05) > 0
    throttle, brake = pid.to_pedals(-4.0, 5.0)
    assert throttle == 0 and brake == pytest.approx(0.5)
    assert pid.to_pedals(-0.1, 0.0) == (0.0, 1.0)  # holds the car at a stop


@pytest.mark.parametrize("ctrl", [PurePursuit(), Stanley()])
def test_lateral_steers_back_to_path(ctrl):
    path = Polyline(np.array([[0, 0], [100, 0]]))
    left = EgoState(x=10, y=1.0, yaw=0.0, speed=8.0)
    right = EgoState(x=10, y=-1.0, yaw=0.0, speed=8.0)
    assert ctrl.steer_angle(left, path) < 0  # left of path -> steer right
    assert ctrl.steer_angle(right, path) > 0


# ---- planning ---------------------------------------------------------------
def test_idm_free_road_and_stopped_lead():
    p = IDMParams()
    assert idm_accel(5.0, 10.0, None, 0.0, p) > 0
    assert idm_accel(10.0, 10.0, 8.0, 0.0, p) < -3.0  # closing on a stopped car brakes hard
    assert idm_accel(10.0, 10.0, 200.0, 10.0, p) == pytest.approx(0.0, abs=0.05)


# ---- prediction -------------------------------------------------------------
def test_cv_prediction_moves_along_heading():
    pr = KinematicPredictor("cv", horizon=2.0, dt=0.5)
    a = Agent(1, "vehicle", 0.0, 0.0, np.pi / 2, 5.0, 4.5, 1.9)
    p = pr.predict(0.0, [a])[0]
    assert p.xy[-1] == pytest.approx([0.0, 10.0], abs=1e-6)


def test_ctrv_learns_turn_rate():
    pr = KinematicPredictor("ctrv", horizon=1.0, dt=0.5)
    for k in range(4):
        out = pr.predict(0.1 * k, [Agent(1, "vehicle", 0, 0, 0.05 * k, 5.0, 4.5, 1.9)])
    assert out[0].yaw[-1] > out[0].agent.yaw  # keeps turning left


# ---- scoring ----------------------------------------------------------------
def test_driving_score_penalties():
    mon = InfractionMonitor(route_length=105.0, road_left=1.75, road_right=1.75)
    mon.max_s = 100.0
    mon.infractions = [{"type": "collision_vehicle"}, {"type": "red_light"}]
    sc = mon.score()
    assert sc["route_completion"] == 100.0
    assert sc["driving_score"] == pytest.approx(100 * 0.6 * 0.7)
    assert not sc["success"]


# ---- closed loop ------------------------------------------------------------
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_baseline_clears_scenarios(name):
    r = run_episode(name, seed=0, cfg=StackConfig())
    assert r["infractions"] == [], r["infractions"]
    assert r["route_completion"] == 100.0


def test_rule_planner_stops_behind_parked_car():
    # The in-lane planner can't pass, so it stops safely and is ended as blocked.
    r = run_episode("parked_car", seed=0, cfg=StackConfig(planner="rule"))
    assert r["infractions"] == []
    assert r["end_reason"] == "agent_blocked"


def test_lattice_waits_for_oncoming_then_returns_to_lane():
    r = run_episode("parked_car_oncoming", seed=1, cfg=StackConfig(), keep_trace=True)
    assert r["infractions"] == []
    reasons = [p["reason"] for p in r["trace"]]
    first_change = next(p["t"] for p in r["trace"] if p["reason"].startswith("lane_change_to_+3.5"))
    assert first_change > 10.0  # oncoming cars go by first
    assert abs(r["trace"][-1]["d"]) < 0.3  # back in its own lane at the end
    assert any(x.startswith("lane_change_to_+0.0") for x in reasons)


def test_quintic_offset_boundary_conditions():
    from avstack.planning.lattice_planner import quintic_offset
    u = np.array([0.0, 1e-3, 20.0, 25.0])
    d = quintic_offset(u, 0.0, 0.0, 3.5, 20.0)
    assert d[0] == pytest.approx(0.0) and d[2] == pytest.approx(3.5) and d[3] == pytest.approx(3.5)


@pytest.mark.parametrize("name", ["lqr", "mpc"])
def test_optimal_controllers_hold_a_circle(name):
    from avstack.control.controllers import LQRLateral, MPCLateral
    from avstack.sim.toyworld import EgoDynamics, step_ego
    from avstack.types import Control
    R = 30.0
    th = np.linspace(-np.pi / 2, np.pi, 400)
    path = Polyline(np.stack([R * np.cos(th), R + R * np.sin(th)], 1))
    ctrl, e = (LQRLateral() if name == "lqr" else MPCLateral()), EgoState(x=0, y=0, yaw=0, speed=6)
    for _ in range(200):
        e = step_ego(e, Control(throttle=0.04, steer=ctrl.steer_angle(e, path) / 0.6), 0.05, EgoDynamics())
        e.speed = 6.0
    assert abs(path.project(e.x, e.y)[1]) < 0.15


def test_carla_frame_conversion():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "carla_agent"))
    from convert import avstack_steer_to_carla, carla_to_xy, carla_yaw_to_rad
    # CARLA yaw +90 deg points along +y (to the right/south), which is -y in avstack.
    yaw = carla_yaw_to_rad(90.0)
    assert np.sin(yaw) == pytest.approx(-1.0)
    assert carla_to_xy(3.0, 4.0) == (3.0, -4.0)
    assert avstack_steer_to_carla(0.2) == -0.2  # avstack left = CARLA negative steer


def test_prediction_matters_for_pedestrians():
    no_pred = [run_episode("pedestrian_crossing", s, StackConfig(use_prediction=False)) for s in range(6)]
    with_pred = [run_episode("pedestrian_crossing", s, StackConfig()) for s in range(6)]
    assert sum(len(r["infractions"]) for r in with_pred) < sum(len(r["infractions"]) for r in no_pred)


# ---- perception ---------------------------------------------------------------
def test_render_and_labels_shapes():
    from avstack.perception.render import BEVGrid, MapRaster, SurroundRenderer, bev_labels
    from avstack.sim.scenarios import parked_car
    sc = parked_car(np.random.default_rng(0))
    raster = MapRaster(sc.route, sc.road_left, sc.road_right, sc.lanes)
    x, y, yaw = sc.route.point_at(60.0)
    agents = [a.as_agent() for a in sc.agents]
    imgs = SurroundRenderer(raster).render(x, y, yaw, agents)
    assert imgs.shape == (4, 64, 128, 3) and imgs.dtype == np.uint8
    lab = bev_labels(BEVGrid(), raster, x, y, yaw, agents)
    assert lab[0].sum() > 5  # the parked car lands in the vehicle map
    assert lab[2].mean() > 0.05  # some road is drivable


def test_detect_and_track_a_moving_blob():
    from avstack.perception.bev_perception import Tracker, detect
    from avstack.perception.render import BEVGrid
    grid = BEVGrid()
    tr = Tracker(pos_std=0.4)
    for k in range(10):
        probs = np.zeros((3,) + grid.shape)
        x = 10.0 + 1.0 * k  # 10 m/s at 10 Hz
        i, j = grid.to_index(np.array([x - 2, x + 2]), np.array([-1.0, 1.0]))
        probs[0, i[0]:i[1] + 1, j[0]:j[1] + 1] = 0.9
        tr.update(0.1 * k, detect(probs, grid, 0.0, 0.0, 0.0))
    (a,) = tr.agents()
    assert a.kind == "vehicle"
    assert a.speed == pytest.approx(10.0, abs=1.5)
    assert abs(a.yaw) < 0.2


def test_learned_predictor_starts_from_constant_velocity():
    import torch
    from avstack.prediction.learned import FUT, HIST, N_FEAT, PredictorNet
    net = PredictorNet()
    for p in net.net[-1].parameters():
        torch.nn.init.zeros_(p)  # no learned correction -> pure constant-velocity prior
    x = torch.zeros(1, N_FEAT)
    x[0, HIST * 2] = 1.0  # speed feature = 10 m/s
    out = net(x)[0]
    assert out.shape == (FUT, 2)
    assert float(out[-1, 0]) == pytest.approx(10.0 * FUT * 0.2)
    assert float(out[-1, 1]) == pytest.approx(0.0)


def test_relevant_light_picks_next_stop_line_in_range():
    from avstack.perception.light_model import relevant_light
    from avstack.types import TrafficLight
    lights = [TrafficLight(30.0, "red"), TrafficLight(80.0, "green"), TrafficLight(200.0, "red")]
    assert relevant_light(lights, 10.0) == 0
    assert relevant_light(lights, 40.0) == 1
    assert relevant_light(lights, 130.0) is None  # next one is beyond 60 m


def test_light_net_shapes():
    import torch
    from avstack.perception.light_model import STATES, LightNet
    assert LightNet()(torch.zeros(2, 3, 96, 192)).shape == (2, len(STATES))


def test_planner_slows_near_roadside_pedestrian():
    from avstack.planning.rule_planner import RulePlanner
    from avstack.types import Observation
    route = Polyline(np.array([[0, 0], [200, 0]]))
    planner = RulePlanner(route)
    ego = EgoState(x=10, y=0, yaw=0, speed=13.0)
    ped = Agent(7, "pedestrian", 30.0, -4.0, np.pi / 2, 0.0, 0.6, 0.6)  # standing at the kerb
    plan_with = planner.plan(Observation(t=0, ego=ego, agents=[ped]), [], 0.05)
    plan_without = RulePlanner(route).plan(Observation(t=0, ego=ego, agents=[]), [], 0.05)
    assert plan_with.target_speed < plan_without.target_speed
    assert plan_with.reason == "pedestrian_caution"


def test_gap_acceptance_for_crossing_traffic():
    from avstack.planning.rule_planner import RulePlanner
    from avstack.sim.scenarios import unprotected_left
    sc = unprotected_left(np.random.default_rng(0))
    planner = RulePlanner(sc.route)
    x, y, yaw = sc.route.point_at(55.0)  # just before the turn
    ego = EgoState(x=x, y=y, yaw=yaw, speed=5.0)
    planner._hint = sc.route.project(x, y)[2]
    near = Agent(1, "vehicle", 85.0, 3.5, np.pi, 11.0, 4.6, 1.9)  # arrives in under 2 s
    far = Agent(2, "vehicle", 160.0, 3.5, np.pi, 11.0, 4.6, 1.9)  # arrives in about 8 s
    assert planner._crossing_gap(ego, 55.0, [near], 13.9) is not None  # wait
    assert planner._crossing_gap(ego, 55.0, [far], 13.9) is None  # go
    inside = EgoState(x=68.5, y=3.0, yaw=np.pi / 4, speed=1.0)  # already in its lane
    planner._hint = sc.route.project(68.5, 3.0)[2]
    s_in = sc.route.project(68.5, 3.0)[0]
    assert planner._crossing_gap(inside, s_in, [near], 13.9) is None  # clear it, don't stop


def test_longrange_labels_and_shapes():
    import torch
    from avstack.perception.longrange import BIN, LANES, N_BINS, LongRangeNet, lane_labels
    route = Polyline(np.array([[0, 0], [300, 0]]))
    agents = [Agent(1, "vehicle", 72.0, 0.0, 0.0, 5.0, 4.6, 1.9),  # our lane, 62 m ahead
              Agent(2, "vehicle", 130.0, 3.5, np.pi, 10.0, 4.6, 1.9),  # oncoming lane, 120 m ahead
              Agent(3, "pedestrian", 50.0, 0.0, 0.0, 1.0, 0.6, 0.6)]  # ignored
    y = lane_labels(route, 10.0, agents)
    assert y.shape == (len(LANES), N_BINS) and y.sum() == 2
    assert y[0, int(62 // BIN)] == 1 and y[1, int(120 // BIN)] == 1
    assert LongRangeNet()(torch.zeros(2, 3, 96, 192)).shape == (2, len(LANES), N_BINS)


def test_phantom_car_beyond_sensor_range_makes_the_turn_wait():
    from avstack.planning.rule_planner import RulePlanner
    from avstack.sim.scenarios import unprotected_left
    sc = unprotected_left(np.random.default_rng(0))
    planner = RulePlanner(sc.route)
    planner.crossing_lanes = [r[0] for r in sc.extra_roads]
    x, y, yaw = sc.route.point_at(58.0)
    ego = EgoState(x=x, y=y, yaw=yaw, speed=0.0)
    planner._hint = sc.route.project(x, y)[2]
    assert planner._crossing_gap(ego, 58.0, [], 13.9) is None  # ground truth: nothing there, go
    planner.sensor_range = 44.8  # short-range camera: assume a car could be hiding just beyond
    assert planner._crossing_gap(ego, 58.0, [], 13.9) is not None
    planner.sensor_range = 160.0  # long-range view: the approach is visible, go
    assert planner._crossing_gap(ego, 58.0, [], 13.9) is None


def test_radar_sees_far_cars_and_measures_closing_speed():
    from avstack.perception.radar import RadarSim, radar_detections, road_points
    from avstack.types import Agent, EgoState
    route = Polyline(np.stack([np.linspace(0, 300, 301), np.zeros(301)], axis=1))
    ego = EgoState(x=0.0, y=0.0, yaw=0.0, speed=5.0)
    car = Agent(1, "vehicle", 120.0, 3.5, np.pi, 12.0, 4.6, 1.9)  # oncoming, 120 m ahead
    sim = RadarSim(seed=0)
    pts = road_points(route, (0.0, 3.5))
    hits = []
    for _ in range(40):
        d = radar_detections(sim.scan(ego, [car]), ego, pts)
        hits += [x for x in d if abs(x.x - 120) < 4]
    assert len(hits) > 25  # detected in most frames
    v = np.mean([h.los[2] for h in hits])
    assert abs(v - (-12.0)) < 0.5  # its own velocity along the line of sight
    # roadside clutter never becomes a detection
    poles = np.vstack([route.offset(7.0)[::30], route.offset(-3.5)[::30]])
    sim2 = RadarSim(seed=1, roadside=poles)
    for yaw in (0.0, 0.08):  # also while turning, when the poles sweep across the beam
        e2 = EgoState(x=0.0, y=0.0, yaw=yaw, speed=5.0)
        dets = [d for _ in range(20) for d in radar_detections(sim2.scan(e2, []), e2, pts)]
        # far poles can land near a lane (bearing error grows with range), but they never
        # look like a moving car, and the stack never starts a track from a stationary radar return
        assert all(abs(d.los[2]) < 1.0 for d in dets)


def test_tracker_fuses_radar_velocity_fast():
    from avstack.perception.bev_perception import Tracker
    from avstack.perception.radar import RadarSim, radar_detections, road_points
    from avstack.types import Agent, EgoState
    route = Polyline(np.stack([np.linspace(0, 300, 301), np.zeros(301)], axis=1))
    ego = EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.0)
    sim, pts, tr = RadarSim(seed=3), road_points(route, (0.0, 3.5)), Tracker(confirm_hits=2, max_misses=6)
    for k in range(10):  # half a second at 20 Hz
        car = Agent(1, "vehicle", 130.0 - 12.0 * 0.05 * k, 3.5, np.pi, 12.0, 4.6, 1.9)
        tr.update(0.05 * k, radar_detections(sim.scan(ego, [car]), ego, pts), count_misses=False,
                  spawn_beyond=40.0)
    ags = tr.agents()
    assert len(ags) == 1
    assert abs(ags[0].speed - 12.0) < 1.5


def test_pedestrian_yield_uses_sideways_motion_only():
    """A person stepping toward our lane makes us stop even when the track's speed along the
    road is wrong (camera depth drift); someone walking along the kerb does not."""
    from avstack.planning.rule_planner import PlannerConfig, RulePlanner
    from avstack.types import Agent, EgoState
    route = Polyline(np.stack([np.linspace(0, 200, 201), np.zeros(201)], axis=1))
    pl = RulePlanner(route, PlannerConfig())
    ego = EgoState(x=10.0, y=0.0, yaw=0.0, speed=10.0)
    vx, vy = 1.8, 1.2  # drift along the road plus a real step toward us
    stepping = Agent(1, "pedestrian", 35.0, -4.0, float(np.arctan2(vy, vx)), float(np.hypot(vx, vy)), 0.6, 0.6)
    kerb = Agent(2, "pedestrian", 35.0, -4.0, 0.0, 1.4, 0.6, 0.6)
    assert pl._pedestrian_yield(ego, 10.0, [stepping]) is not None
    assert pl._pedestrian_yield(ego, 10.0, [kerb]) is None

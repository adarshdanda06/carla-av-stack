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
@pytest.mark.parametrize("name", [n for n in SCENARIOS if n != "parked_car"])
def test_baseline_clears_scenarios(name):
    r = run_episode(name, seed=0, cfg=StackConfig())
    assert r["infractions"] == [], r["infractions"]
    assert r["route_completion"] == 100.0


def test_parked_car_blocks_baseline_without_crash():
    # Known gap: the baseline cannot change lanes yet, so it stops safely and gets stuck.
    r = run_episode("parked_car", seed=0, cfg=StackConfig())
    assert r["infractions"] == []
    assert r["end_reason"] == "agent_blocked"


def test_prediction_matters_for_pedestrians():
    no_pred = [run_episode("pedestrian_crossing", s, StackConfig(use_prediction=False)) for s in range(6)]
    with_pred = [run_episode("pedestrian_crossing", s, StackConfig()) for s in range(6)]
    assert sum(len(r["infractions"]) for r in with_pred) < sum(len(r["infractions"]) for r in no_pred)

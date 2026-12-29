# avstack: a modular self-driving stack for CARLA

Camera perception into a bird's-eye view, prediction, planning and control, scored
closed-loop on the public [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
benchmark (CARLA 0.9.15, 220 routes, driving score and success rate, plus five
ability groups: overtaking, merging, emergency brake, give way, traffic signs).

## Layout

```
avstack/
  types.py              shared data types (EgoState, Agent, Plan, Control, ...)
  geometry.py           routes as polylines, oriented boxes, collision test
  stack.py              perception -> prediction -> planning -> control
  prediction/kinematic.py   static, constant velocity, constant turn rate
  planning/rule_planner.py  route following + IDM gap keeping + lights + curve speed
  planning/lattice_planner.py  lane changes: sampled quintic paths, rollout safety check
  control/controllers.py    speed PID, pure pursuit, Stanley, LQR
  perception/render.py      synthetic surround cameras and BEV labels from the toy world
  perception/bev_model.py   Lift-Splat-Shoot style camera-to-BEV network (PyTorch)
  perception/bev_perception.py  BEV maps -> boxes -> Kalman-filter tracks
  sim/toyworld.py       2D world: kinematic bicycle ego, scripted agents, 20 Hz
  sim/scenarios.py      8 scenarios mirroring Bench2Drive abilities (+ random traffic for data)
  eval/metrics.py       CARLA Leaderboard 2.0 driving score and infractions
  eval/closed_loop.py   run and score one episode
scripts/run_benchmark.py  all scenarios x seeds x configs, logged under runs/
scripts/plot_episode.py   top-down plot and speed trace for one episode
scripts/make_bev_data.py  record camera frames and BEV labels
scripts/train_bev.py      train the camera-to-BEV model
carla_agent/              the same stack as a CARLA leaderboard / Bench2Drive agent
tests/                    unit and closed-loop tests
```

The toy world only hands the stack the same `Observation` CARLA will, so the planner,
prediction and controller move to CARLA unchanged. Code stays Python 3.8 compatible
because the CARLA 0.9.15 client needs 3.7 or 3.8.

## Run

```
pip install numpy scipy matplotlib pillow pytest torch
python3 -m pytest tests
python3 scripts/run_benchmark.py --seeds 10 --ablation
python3 scripts/plot_episode.py pedestrian_crossing --config no_prediction
```

## Scoring

Driving score = route completion x infraction penalty (CARLA Leaderboard 2.0):
pedestrian hit 0.50, vehicle 0.60, static 0.65, red light 0.70, stop sign 0.80,
scenario timeout 0.70. Off-road distance is taken off route completion. A run ends
early if the car sits still for 30 s (CARLA uses 180 s).

See `docs/PLAN.md` for milestones and `docs/RESULTS.md` for numbers.

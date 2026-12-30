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
  prediction/learned.py     learned trajectory predictor (small MLP, 1 s history -> 4 s)
  planning/rule_planner.py  route following, IDM gap keeping, lights, curve speed,
                            junction gap acceptance, pedestrian yielding
  planning/lattice_planner.py  lane changes: sampled quintic paths, rollout safety check
  control/controllers.py    speed PID, pure pursuit, Stanley, LQR, MPC
  perception/render.py      synthetic surround cameras and BEV labels from the toy world
  perception/bev_model.py   Lift-Splat-Shoot style camera-to-BEV network (PyTorch)
  perception/bev_perception.py  BEV maps -> boxes -> Kalman-filter tracks
  perception/camera_perception.py  images -> BEV -> detections, used by the stack
  perception/light_model.py  traffic-light state from a narrow forward camera
  perception/longrange.py   tele-camera lane occupancy out to 160 m (caution only)
  perception/radar.py       forward radar: simulated sensor, clustering, clutter rejection
  sim/toyworld.py       2D world: kinematic bicycle ego, scripted agents, 20 Hz
  sim/scenarios.py      9 scenarios mirroring Bench2Drive abilities (+ random traffic for data)
  eval/metrics.py       CARLA Leaderboard 2.0 driving score and infractions
  eval/closed_loop.py   run and score one episode
scripts/run_benchmark.py  all scenarios x seeds x configs, logged under runs/
scripts/plot_episode.py   top-down plot and speed trace for one episode
scripts/make_bev_data.py  record camera frames and BEV labels
scripts/train_bev.py      train the camera-to-BEV model
scripts/plot_bev.py       camera images next to predicted and true BEV maps
scripts/train_predictor.py  record trajectories, train and score the learned predictor
scripts/make_demo.py      demo GIF of the camera-driven stack (--radar adds a 150 m view)
scripts/train_light.py    record tele-camera frames and train the traffic-light classifier
scripts/train_longrange.py  train the long-range lane-occupancy model
carla_agent/              the same stack as a CARLA leaderboard / Bench2Drive agent
tests/                    unit and closed-loop tests
```

The toy world only hands the stack the same `Observation` CARLA will, so the planner,
prediction and controller move to CARLA unchanged. Code stays Python 3.8 compatible
because the CARLA 0.9.15 client needs 3.7 or 3.8.

## Headline results (toy world, 9 scenarios x 10 seeds per config)

| Stack | Driving score | Collisions |
|---|---|---|
| ground-truth perception | 100.0 | 0 |
| cameras only (BEV, learned prediction, camera traffic lights) | 85.2 | 0 |
| cameras, trusting a long-range camera model | 87.0 | 40 |
| **cameras + forward radar** | **100.0** | **0** |

Cameras alone are safe but wait forever in the two scenarios that need to see past 45 m
(passing through the oncoming lane, and an unprotected left turn). Fusing a forward radar
(150 m, closing speed measured directly) lets the camera car finish both.

![camera + radar stack taking a gap in oncoming traffic](docs/plots/demo_unprotected_left_radar.gif)

Details and ablations in `docs/RESULTS.md`.

## Run

```
pip install numpy scipy matplotlib pillow pytest torch
python3 -m pytest tests
python3 scripts/run_benchmark.py --seeds 10 --ablation
python3 scripts/plot_episode.py pedestrian_crossing --config no_prediction
# camera perception
python3 scripts/make_bev_data.py --episodes 150 --every 16
python3 scripts/train_bev.py --epochs 10
python3 scripts/train_predictor.py --episodes 300 --epochs 40
python3 scripts/train_light.py
python3 scripts/train_longrange.py
python3 scripts/run_benchmark.py --seeds 10 --ablation --bev-model runs/<bev_run>/bev.pt \
    --predictor runs/<pred_run>/predictor.pt --light-model runs/<light_run>/light.pt \
    --longrange-model runs/<longrange_run>/longrange.pt
```

Model weights (`*.pt`) and recorded data (`data/`) are not in git; the commands above
rebuild them.

## Scoring

Driving score = route completion x infraction penalty (CARLA Leaderboard 2.0):
pedestrian hit 0.50, vehicle 0.60, static 0.65, red light 0.70, stop sign 0.80,
scenario timeout 0.70. Off-road distance is taken off route completion. A run ends
early if the car sits still for 30 s (CARLA uses 180 s).

See `docs/PLAN.md` for milestones and `docs/RESULTS.md` for numbers.

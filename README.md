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
  planning/rule_planner.py  route following + IDM gap keeping + lights + curve speed
  planning/lattice_planner.py  lane changes: sampled quintic paths, rollout safety check
  control/controllers.py    speed PID, pure pursuit, Stanley, LQR, MPC
  perception/render.py      synthetic surround cameras and BEV labels from the toy world
  perception/bev_model.py   Lift-Splat-Shoot style camera-to-BEV network (PyTorch)
  perception/bev_perception.py  BEV maps -> boxes -> Kalman-filter tracks
  perception/camera_perception.py  images -> BEV -> detections, used by the stack
  sim/toyworld.py       2D world: kinematic bicycle ego, scripted agents, 20 Hz
  sim/scenarios.py      8 scenarios mirroring Bench2Drive abilities (+ random traffic for data)
  eval/metrics.py       CARLA Leaderboard 2.0 driving score and infractions
  eval/closed_loop.py   run and score one episode
scripts/run_benchmark.py  all scenarios x seeds x configs, logged under runs/
scripts/plot_episode.py   top-down plot and speed trace for one episode
scripts/make_bev_data.py  record camera frames and BEV labels
scripts/train_bev.py      train the camera-to-BEV model
scripts/plot_bev.py       camera images next to predicted and true BEV maps
scripts/train_predictor.py  record trajectories, train and score the learned predictor
scripts/make_demo.py      demo GIF of the camera-driven stack
carla_agent/              the same stack as a CARLA leaderboard / Bench2Drive agent
tests/                    unit and closed-loop tests
```

The toy world only hands the stack the same `Observation` CARLA will, so the planner,
prediction and controller move to CARLA unchanged. Code stays Python 3.8 compatible
because the CARLA 0.9.15 client needs 3.7 or 3.8.

![camera-driven stack following a cut-in](docs/plots/demo_cut_in.gif)

## Headline results (toy world, 80 episodes per config)

| Stack | Driving score | Collisions |
|---|---|---|
| ground-truth perception | 100.0 | 0 |
| camera BEV, first version | 89.6 | 28 |
| camera BEV + visibility rule + range-aware tracker + learned prediction | 88.5 | 4 |

The fixed camera stack scores slightly lower because it now waits behind a parked car
when its 45 m view can't confirm the oncoming lane is clear, instead of pulling out and
crashing.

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
python3 scripts/run_benchmark.py --configs baseline camera_bev camera_bev_learned \
    --bev-model runs/<bev_run>/bev.pt --predictor runs/<pred_run>/predictor.pt
```

Model weights (`*.pt`) and recorded data (`data/`) are not in git; the commands above
rebuild them.

## Scoring

Driving score = route completion x infraction penalty (CARLA Leaderboard 2.0):
pedestrian hit 0.50, vehicle 0.60, static 0.65, red light 0.70, stop sign 0.80,
scenario timeout 0.70. Off-road distance is taken off route completion. A run ends
early if the car sits still for 30 s (CARLA uses 180 s).

See `docs/PLAN.md` for milestones and `docs/RESULTS.md` for numbers.

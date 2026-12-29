# Results

## Milestone 1: toy world, 7 scenarios x 10 seeds (run 20261229-200212-bench-6d1900)

Ground-truth agents unless noted. DS = driving score (0 to 100), SR = success rate.

| Config | DS | SR | Collisions (70 episodes) |
|---|---|---|---|
| baseline (pure pursuit, constant-velocity prediction) | 90.60 | 85.7% | 0 |
| Stanley lateral control | 90.60 | 85.7% | 0 |
| constant-turn-rate prediction | 90.60 | 85.7% | 0 |
| no prediction | 85.17 | 74.3% | 8 |
| noisy perception (0.5 m, 0.15 rad, 10% missed) | 90.60 | 85.7% | 0 |
| noisy perception + constant-turn-rate | 89.89 | 84.3% | 1 |

What it shows:

- Prediction carries the safety-critical scenarios. Without it the car hits the
  crossing pedestrian in 6 of 10 seeds (DS 70) and the cutting-in car in 2 of 10.
- Constant turn rate is no better than constant velocity on clean data and slightly
  worse with noisy headings, since it amplifies heading noise.
- Every config fails `parked_car` (DS 34): the planner has no lane change yet, so it
  stops safely and is ended as blocked. Fixing this is part of milestone 4.
- The toy world is too easy to separate the two lateral controllers; CARLA's
  tighter junction turns should.

## Milestone 2: lane changes, LQR, tracking (run 20261229-203827-bench-0ef317)

8 scenarios x 10 seeds per config, ground-truth agents unless noted. The new
`parked_car_oncoming` scenario has to pass a parked car through the oncoming lane.

| Config | DS | SR | Collisions (80 episodes) |
|---|---|---|---|
| baseline (lattice planner, pure pursuit, constant velocity) | 100.00 | 100.0% | 0 |
| rule planner (no lane changes) | 83.04 | 75.0% | 0 |
| Stanley | 99.66 | 100.0% | 0 |
| LQR | 100.00 | 100.0% | 0 |
| constant-turn-rate prediction | 100.00 | 100.0% | 0 |
| no prediction | 96.25 | 92.5% | 6 |
| noisy perception, no tracker | 87.55 | 86.2% | 31 |
| noisy perception + constant turn rate, no tracker | 79.83 | 73.8% | 23 |

What it shows:

- The lattice planner fixes both parked-car scenarios (DS 34 and 30 with the rule
  planner, 100 with lattice) and waits for oncoming cars before pulling out.
- Noisy, flickering detections are dangerous during an overtake: 30 collisions in 10
  `parked_car_oncoming` runs. A missed oncoming car for one frame made the lane look
  free, and lane-change hysteresis then kept the car committed.
- Two fixes followed: an abort rule (if the committed lane has no safe candidate, switch
  at once) and a constant-velocity Kalman tracker in front of the planner. In a 5-seed
  check of `parked_car_oncoming` with the same noise, collisions went from 15 to 0
  (DS 6.3 to 85.8). The full rerun comes with milestone 3.
- Pure pursuit tracks the curvy route best (mean lateral error 0.06 m vs 0.22 m Stanley,
  0.31 m LQR). LQR has no integral action, so it lags slightly in long curves.

## Milestone 3: camera perception and learned prediction

### Camera-to-BEV model (run 20261229-210445-bev-82b09a)

Four 64x128 surround cameras rendered from the toy world, a 523k-parameter
Lift-Splat-Shoot style model, 5,458 training and 1,022 validation frames from separate
drives, 10 epochs on 4 CPU cores (about 31 minutes). Pedestrian labels are grown to 3x3
cells so there is enough signal to learn from; a first run without that found no
pedestrians at all.

| Class | Validation IoU (best epoch) |
|---|---|
| vehicle | 0.50 |
| pedestrian | 0.29 |
| drivable road | 0.94 |

`docs/plots/bev_examples.png` shows predictions next to ground truth. One failure is
visible there: a distant red car is read as a pedestrian, because pedestrians are always
drawn red. That is a colour shortcut the next dataset should break by varying clothing.

### Learned trajectory prediction (run 20261229-214447-pred-b58f65)

A small MLP on 1 s of history plus road and ego context, predicting 4 s ahead, trained on
35,253 samples from 300 recorded drives and tested on 5,872 samples from separate drives.

| Model | ADE (m) | FDE at 4 s (m) |
|---|---|---|
| learned | 0.29 | 0.79 |
| constant velocity | 0.99 | 2.56 |
| constant turn rate | 0.97 | 2.78 |

Caveat: the toy world's traffic is scripted, so it is easier to learn than real drivers.

### Closed loop (runs 20261229-214516-bench-926081 and 20261229-221043-bench-64a92b)

8 scenarios x 10 seeds per config. Camera configs see only what the BEV model finds in
the 64 m x 51 m grid around the car; traffic lights still come from the map.

| Config | DS | SR | Collisions (80 episodes) |
|---|---|---|---|
| ground truth, constant velocity | 100.00 | 100.0% | 0 |
| ground truth, learned prediction | 100.00 | 100.0% | 0 |
| noisy ground truth + Kalman tracker | 94.24 | 91.2% | 1 |
| noisy ground truth, no tracker | 85.89 | 81.2% | 13 |
| noisy ground truth + learned prediction | 90.79 | 85.0% | 1 |
| camera BEV, first version | 89.59 | 83.8% | 28 |
| camera BEV + visibility rule + range-aware tracker | 87.10 | 78.8% | 7 |
| same, with learned prediction | 88.48 | 82.5% | 4 |

What it shows:

- The first camera version crashed 23 times passing into the oncoming lane. The BEV grid
  only reaches 45 m ahead, while a safe pass at 50 km/h needs about 140 m of clear
  oncoming lane, so the car pulled out before it could see the oncoming cars. Long-range
  depth errors also made the parked car look like it was moving.
- Two fixes: the planner now refuses an oncoming-lane pass unless its sensors can see far
  enough, and the tracker trusts far detections less (position error grows with range).
  Crashes fell from 28 to 7. The car now waits behind the parked car instead (DS 28 in
  that scenario, no crashes). The real fix is longer-range perception.
- With camera perception, the learned predictor removes all 4 cut-in crashes (DS 84 to
  100 in `cut_in`): it sees the lateral drift sooner than a constant-velocity guess from
  laggy tracks.
- Pedestrians are now the weak point (3 to 4 crashes in 10 runs), which matches their
  low IoU. More and varied pedestrian data comes first in the next round.
- Detection quality in closed loop: recall 0.74 to 0.99 and precision 0.52 to 0.95
  depending on the scenario (`summary.csv`).

Demos: `docs/plots/demo_cut_in.gif` and `docs/plots/demo_parked_car.gif` (four cameras on
top, predicted BEV with tracks in cyan and ground truth in white below).

Plots: `docs/plots/`. Raw episodes: `runs/<run_id>/episodes.jsonl`.

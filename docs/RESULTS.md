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

Plots: `docs/plots/`. Raw episodes: `runs/<run_id>/episodes.jsonl`.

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

Plots: `docs/plots/`. Raw episodes: `runs/<run_id>/episodes.jsonl`.

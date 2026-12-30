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

## Milestone 4: MPC, camera traffic lights, junctions, long range, radar

All runs: 9 scenarios x 10 seeds per config (the new `unprotected_left` turns across a
stream of oncoming cars and has to take a safe gap).

### What was added

- **MPC lateral controller** (`control/controllers.py`): 15 steps of 0.1 s, bounded least
  squares on a linearised bicycle model with a slip-angle term and the wheels' first-order
  steering lag, penalising steering away from the curvature feed-forward and steering
  rate. Without the lag in its model it was late on every change of curvature (mean
  lateral error 0.34 m on the curvy route); with it, 0.045 m, the best of the four
  controllers (pure pursuit 0.061 m, Stanley 0.22 m, LQR 0.26 m; run
  20261230-085357-bench-0f6ad9). LQR still lacks the lag term.
- **Traffic lights from a camera** (`perception/light_model.py`, run
  20261230-020838-light-5964aa): a narrow 30 degree forward camera and a small CNN for
  none / red / yellow / green, voted over 3 frames. Validation accuracy 93.8%, red read
  as green 0.3% of the time. Stop lines still come from the map, as in CARLA.
- **Junction gap acceptance** (`planning/rule_planner.py`): for each crossing car, find
  the stretch of our route that overlaps its lane, and go only if we clear it 2 s before
  it arrives (or it is gone first); otherwise stop 2 m short. Crossing cars are snapped
  to their lane centre first, so position noise can't make a waiting car think it is
  already in the lane.
- **Occlusion-aware waiting**: on each crossing lane the planner assumes an unseen car
  just beyond sensor range, driving at the limit. With ground truth there are none; with
  a 45 m camera view the car waits rather than turning blind.
- **Camera BEV model v3** (run 20261230-035449-bev-b4fe16): retrained on more junction,
  crossing-road and varied-pedestrian data. IoU vehicles 0.64, pedestrians 0.43, road 0.98
  (v1: 0.50, 0.29, 0.94).
- **Long-range camera model** (`perception/longrange.py`, run
  20261230-042014-longrange-dd5b6d): lane occupancy in 5 m bins out to 160 m from the
  tele camera. It finds 64% of far cars per frame (within 2 bins) with 48% false alarms.
  At 100 m a 5 m change in distance moves a car by a third of a pixel, so a camera alone
  can't range far cars well. Trusting it as a sensor gave 34 crashes (ablation
  `camera_full_trust_longrange`), so it only adds caution.
- **Forward radar** (`perception/radar.py`): a simulated 150 m, 45 degree radar (CARLA's
  `sensor.other.radar`) with misses that grow with range, nearer cars hiding farther
  ones, and roadside poles. Points are clustered, off-road clusters dropped, and each
  detection carries a range/bearing error ellipse and a measured closing speed, fused in
  the Kalman tracker as a line-of-sight velocity update. Radar only starts tracks beyond
  the cameras' view and only for moving targets (far stationary returns are mostly
  poles). Far cars are placed in the lane that fits their direction of travel, because
  radar bearing is a metre or two off at 100 m.
- **Pedestrian fixes**: camera depth drift made standing and crossing people look like
  they walked along the road at up to 7 m/s, so the planner never saw them cross.
  Pedestrian tracks now cap speed at 3 m/s and take heading from velocity, camera
  detections carry a depth-along-sight error ellipse, and the planner stops for anyone
  moving toward its path who would be in it when it arrives (only the sideways part of
  their motion is used).
- **Bugs found by the closed loop**: the learned predictor slid a parked car with a
  flipped heading 25 m sideways in 4 s, which blocked every pass path (stopped agents now
  stay put); young tracks looked stationary to the predictor (their past is now filled
  from current velocity); a radar car's second return could start a duplicate track; a
  tight swerve from a crawl could swing the nose into an oncoming car.

### Closed loop (run 20261230-080258-bench-64f5e5, 1,530 episodes)

| Config | DS | SR | Collisions (90 episodes) | Stuck |
|---|---|---|---|---|
| ground truth (lattice, pure pursuit, constant velocity) | 100.00 | 100.0% | 0 | 0 |
| rule planner (no lane changes) | 84.92 | 77.8% | 0 | 20 |
| Stanley | 99.69 | 100.0% | 0 | 0 |
| LQR | 100.00 | 100.0% | 0 | 0 |
| MPC | 100.00 | 100.0% | 0 | 0 |
| constant-turn-rate prediction | 100.00 | 100.0% | 0 | 0 |
| learned prediction | 100.00 | 100.0% | 0 | 0 |
| no prediction | 95.00 | 90.0% | 9 | 0 |
| noisy ground truth + tracker | 100.00 | 100.0% | 0 | 0 |
| noisy ground truth, no tracker | 98.52 | 97.8% | 4 | 0 |
| noisy ground truth + constant turn rate | 84.12 | 77.8% | 5 | 18 |
| noisy ground truth + learned prediction | 100.00 | 100.0% | 0 | 0 |
| camera BEV | 84.73 | 76.7% | 1 | 20 |
| camera BEV + learned prediction | 84.73 | 76.7% | 1 | 20 |
| cameras only: BEV, learned prediction, camera lights, long range as caution | 85.17 | 77.8% | 0 | 20 |
| same, trusting the long-range model as a sensor | 87.01 | 81.1% | 40 | 3 |
| **cameras + forward radar** | **100.00** | **100.0%** | **0** | **0** |

Collisions counts collision events. "Stuck" counts runs ended after 30 s without moving.

What it shows:

- Cameras alone are now safe (0 collisions) but can't finish the two scenarios that need
  to see past 45 m: the oncoming pass and the unprotected left turn (DS 28 and 39, all 20
  runs end waiting). That is the correct behaviour for a car that can't see far enough.
- Trusting the long-range camera model instead finishes more routes but crashes 40 times,
  mostly pulling out into oncoming cars it ranged wrongly. Higher DS, much worse car.
- The forward radar fixes both: 100 in all 90 runs with no collisions. Detection recall in
  the BEV grid also rises from 0.66 to 0.75 and position error falls from 0.57 m to 0.40 m,
  because radar corrects the cameras' depth.
- Prediction still carries the pedestrian case (no prediction: 9 hits in 10 crossings).
- Constant turn rate on noisy headings is the weakest predictor: it turns heading noise
  into curved futures that block lane changes (18 stuck runs).
- Camera detection quality over all camera runs: recall 0.66, precision 0.60 without
  radar; 0.75 and 0.69 with it (`summary.csv`).

Demos: `docs/plots/demo_unprotected_left_radar.gif` and
`docs/plots/demo_parked_car_oncoming_radar.gif` add a 150 m top-down strip under the
cameras and BEV: the route, the radar's view (orange), ground truth (white) and tracks
(cyan).

### Caveats

- The toy world is easier than CARLA: scripted traffic, flat roads, simple renders. The
  numbers rank the modules against each other; they are not Bench2Drive scores.
- 10 seeds per scenario, so one run is 10 DS points within a scenario.

Plots: `docs/plots/`. Raw episodes: `runs/<run_id>/episodes.jsonl`.

# Plan and milestones

Target: a modular stack (not end-to-end) evaluated closed-loop on Bench2Drive, with an
ablation table that shows what each module is worth.

## Compute

- CARLA 0.9.15 needs Linux, an NVIDIA GPU and Vulkan; it does not run on macOS.
- The build machine used so far has 4 CPUs and no GPU, so milestone 1 runs in the
  built-in 2D world. Milestones 2 to 5 need a GPU machine.
- Bench2Drive data: mini (10 clips, about 4 GB) for development, base (1,000 clips,
  about 400 GB) for training perception. Dev10 (10 routes) for fast ablations, the
  full 220 routes for final numbers.

## Milestones

1. **Core stack on CPU (done).** Types, controllers, kinematic prediction, rule-based
   planner, 2D closed-loop world with 7 Bench2Drive-style scenarios, leaderboard
   scoring, ablation runner with logged runs, 17 tests.
2. **Lane changes, controllers, tracking, CARLA agent (done on CPU).** Lattice planner
   with lane changes, LQR controller, Kalman tracker, and `carla_agent/` written against
   the leaderboard API (not yet run). Running it in CARLA still needs a GPU box:
   CARLA 0.9.15 + Bench2Drive on a GPU box. Wrap `DrivingStack`
   as a leaderboard agent that reads ground-truth actors and the route ("privileged
   perception"). Scores on Dev10, then all 220 routes. This is the upper bound for
   the camera stack.
3. **Camera perception into BEV (done on synthetic cameras).** Built on surround
   cameras rendered from the toy world (`avstack/perception/render.py`), since this
   machine can't download public driving data. Next: retrain on Bench2Drive data on a
   GPU machine, and extend the forward range for overtaking. Train a camera-to-BEV model (Lift-Splat-Shoot
   style: per-camera depth distribution, lift features to 3D, splat to a BEV grid,
   heads for vehicles, pedestrians and drivable area) on Bench2Drive data. Track
   detections over time. Report BEV IoU / detection numbers and the closed-loop drop
   versus privileged perception.
4. **Better prediction, planning and control (mostly done).** Learned trajectory
   prediction (done), lattice planner with lane changes (done), LQR controller (done).
   Still open: traffic lights from cameras, and an MPC controller.
5. **Benchmark and write-up.** Full 220 routes, ablation table (perception source,
   prediction model, planner, controller), failure analysis by ability, demo video.

## Known gaps

- Traffic lights are still read from the map, not from the cameras.
- Scripted traffic in the toy world doesn't react to the ego.
- `carla_agent/` has never run against a live CARLA server.

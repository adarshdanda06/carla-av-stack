# Modular self-driving stack (simulation only)

Perception, prediction, planning and control as separate modules that talk through a
few small data types (`avstack/types.py`). The same planner and controller run in a toy
2D world now and are meant to run in CARLA later. No real vehicles.

## What's inside
- `avstack/prediction/` constant-velocity and CTRV kinematic prediction
- `avstack/planning/rule_planner.py` rule-based behavior and speed planner
- `avstack/control/controllers.py` pure pursuit and Stanley lateral control, longitudinal control
- `avstack/sim/` toy 2D world and scenarios: curves, emergency brake, cut-in, red light,
  pedestrian crossing, parked car, stop-and-go
- `avstack/eval/` closed-loop runner and metrics
- `scripts/run_benchmark.py` every scenario over many seeds, with ablations
- `tests/` pytest suite
- `runs/` each benchmark's exact configs, seeds and code version

Code stays Python 3.8 compatible because the CARLA 0.9.15 client needs 3.7 or 3.8.

## Run
    pip install numpy matplotlib pytest
    python3 scripts/run_benchmark.py --seeds 10 --ablation
    pytest tests

## Status
Toy-world stack and benchmark work. The CARLA bridge is not built yet.

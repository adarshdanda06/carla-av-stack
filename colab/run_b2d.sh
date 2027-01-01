#!/bin/bash
# Run avstack on Bench2Drive routes with the leaderboard evaluator (which starts CARLA itself).
#   bash colab/run_b2d.sh ROUTES_XML OUT_DIR [PORT]
# Expects: CARLA_ROOT (folder whose CarlaUE4.sh starts the server), CARLA_REAL (the real CARLA
# folder, for its PythonAPI), B2D (Bench2Drive checkout), AVSTACK (this repo), PY (python 3.10).
set -e
ROUTES=$1
OUT=$2
PORT=${3:-30000}
mkdir -p "$OUT"
cd "$B2D"
export PYTHONPATH=$PYTHONPATH:${CARLA_REAL}/PythonAPI:${CARLA_REAL}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:leaderboard:leaderboard/team_code:scenario_runner:${AVSTACK}
export SCENARIO_RUNNER_ROOT=scenario_runner
export LEADERBOARD_ROOT=leaderboard
export IS_BENCH2DRIVE=True
export SAVE_PATH="$OUT/agent"
# The agent reads ground-truth actors and the map ("privileged perception"), so it runs on the
# MAP track, not SENSORS. Its score is the upper bound for the camera stack.
$PY leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes="$ROUTES" \
  --repetitions=1 \
  --track=MAP \
  --checkpoint="$OUT/results.json" \
  --agent="${AVSTACK}/carla_agent/avstack_agent.py" \
  --agent-config=none \
  --debug=0 \
  --resume=True \
  --port=$PORT \
  --traffic-manager-port=$((PORT + 20000)) \
  --gpu-rank=0 2>&1 | grep --line-buffered -v "=== \[Agent\]" | tee -a "$OUT/log.txt"

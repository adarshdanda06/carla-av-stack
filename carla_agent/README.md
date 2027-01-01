# Running avstack in CARLA (Bench2Drive)

Not run yet: this needs a Linux machine with an NVIDIA GPU.

**Google Colab:** open `colab/avstack_bench2drive.ipynb` in Colab (File > Upload notebook, or
open it from GitHub), pick a T4 GPU runtime and run the cells in order. It installs Vulkan for
Colab's GPU, downloads CARLA 0.9.15 and Bench2Drive, runs CARLA as a non-root user (Unreal
refuses root), and evaluates the agent on one route, then on the Dev10 routes, saving results
to Google Drive. `colab/run_b2d.sh` is the runner it uses; it works on any Linux GPU machine.

Manual steps on your own GPU machine:

1. Install CARLA 0.9.15 and Bench2Drive as in the Bench2Drive README, with a Python 3.7
   or 3.8 environment (`pip install numpy` is the only extra this agent needs).
2. Link this repo next to Bench2Drive and add it to `PYTHONPATH`.
3. Copy `carla_agent/` into `Bench2Drive/leaderboard/team_code/`.
4. Quick check on one route: `bash leaderboard/scripts/run_evaluation_debug.sh` with
   `TEAM_AGENT=leaderboard/team_code/carla_agent/avstack_agent.py` and `TEAM_CONFIG` set
   to any path (the agent ignores it for now). Set `GPU_RANK` too.
5. Dev10 for ablations, then the full 220 routes with
   `run_evaluation_multi_uniad.sh`, then Bench2Drive's `tools/merge_route_json.py`,
   `tools/ability_benchmark.py` and `tools/efficiency_smoothness_benchmark.py`.

Frame conventions are in `convert.py` and are unit-tested. Things most likely to need a
fix on first launch: the dense route (junction waypoints), traffic light stop lines,
and the speed PID gains, since CARLA's pedal response is not linear like the toy world's.

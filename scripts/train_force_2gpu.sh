#!/usr/bin/env bash
# Run from an activated hybridmimic environment. num_envs is PER GPU.
set -euo pipefail

FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"

exec "${FORCE_PYTHON:-python}" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=2 \
  scripts/rsl_rl/train.py --distributed \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/hdm05_feet_only_v2/train \
  --num_envs 4096 --max_iterations 30000 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_hdm05_2gpu --profile_env_steps 0 \
  agent.resume=false "$@"

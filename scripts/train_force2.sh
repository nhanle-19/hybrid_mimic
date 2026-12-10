#!/usr/bin/env bash
# Run after conda activate hybridmimic. Physical FORCE2 rewards and explicit
# reference clearances require a fresh policy. Trailing arguments override defaults.
set -euo pipefail

FORCE2_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE2_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
export PYTHONNOUSERSITE=1
mkdir -p "$WARP_CACHE_PATH"

exec "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py \
  --task Tracking-WBC-FORCE2-T1-v1 \
  --motion_dir retargeted_motion/training_showcase30 \
  --num_envs 4096 --max_iterations 7000 \
  --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force2_physical_showcase30_length_after3k \
  agent.resume=false \
  env.force_reward_rate=1.0 \
  env.force_sampling.enabled=true \
  env.force_sampling.length_weighted_after_iterations=3000 \
  "$@"

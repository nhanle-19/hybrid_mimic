#!/usr/bin/env bash
# Activate hybridmimic first. Short fine-tune of the audited Dec 4 checkpoint.
# Trailing arguments override these experiment settings.
set -euo pipefail

FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"

exec "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_cap5 \
  --num_envs 512 --max_iterations 200 --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_huber_position_test \
  --load_run 2026-12-04_03-12-05_force_hdm05_2gpu_fixed_pd \
  --checkpoint model_2999.pt \
  agent.resume=true \
  env.actions.wbc_force.controller.learned_posture_gains=false \
  env.rewards.sole_point_tracking.params.penalty_type=huber \
  env.rewards.sole_point_tracking.weight=-0.12 \
  env.rewards.com_tracking.params.penalty_type=huber \
  env.rewards.com_tracking.params.position_weight=0.33 \
  "$@"

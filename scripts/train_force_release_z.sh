#!/usr/bin/env bash
# Experimental release-aware swing Z. Run after conda activate hybridmimic.
# Usage: bash scripts/train_force_release_z.sh [--dry-run] [train.py overrides]
set -euo pipefail

FORCE_RELEASE_DRY_RUN=false
if [[ "${1:-}" == --dry-run ]]; then
  FORCE_RELEASE_DRY_RUN=true
  shift
fi
FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
export PYTHONNOUSERSITE=1
mkdir -p "$WARP_CACHE_PATH"

FORCE_RELEASE_COMMAND=(
  "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py
  --task Tracking-WBC-FORCE-T1-v0
  --motion_dir "${FORCE_MOTION_DIR:-retargeted_motion/training_showcase30}"
  --reference_mode points --seed 42
  --num_envs 512 --max_iterations 200
  --device cuda:0 --headless
  --logger wandb --log_project_name hybrid_mimic
  --run_name force_showcase30_release_z
  agent.resume=false
  env.force_reward_rate=2.5
  env.force_sampling.enabled=true
  env.force_sampling.length_weighted_after_iterations=3000
  env.actions.wbc_force.controller.torque_smoothing_weight=0.0
  env.actions.wbc_force.controller.foot_point_swing_weight=10.0
  env.actions.wbc_force.controller.foot_point_support_weight=1.0
  env.actions.wbc_force.controller.foot_point_release_z_weight=10.0
  env.rewards.swing_clearance.weight=-0.1
  "$@"
)
if "$FORCE_RELEASE_DRY_RUN"; then
  printf '%q ' "${FORCE_RELEASE_COMMAND[@]}"
  printf '\n'
else
  exec "${FORCE_RELEASE_COMMAND[@]}"
fi

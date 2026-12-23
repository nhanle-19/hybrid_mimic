#!/usr/bin/env bash
# Run after conda activate hybridmimic. Trailing arguments override defaults.
set -euo pipefail

FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
export PYTHONNOUSERSITE=1
mkdir -p "$WARP_CACHE_PATH"

exec "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_showcase30 \
  --num_envs 4096 --max_iterations 7000 \
  --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_showcase30_dec9_recipe \
  agent.resume=false \
  env.force_reward_rate=2.5 \
  env.force_sampling.enabled=false \
  agent.force_mean_regularization.coefficient=0.0 \
+  env.actions.wbc_force.controller.foot_point_swing_weight=0.0 \
+  env.actions.wbc_force.controller.foot_point_support_weight=0.0 \
+  env.actions.wbc_force.controller.torque_smoothing_weight=0.0 \
+  env.terminations.anchor_pos.params.threshold=0.25 \
+  env.rewards.swing_clearance.weight=0.0 \
  "$@"

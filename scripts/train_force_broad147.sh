#!/usr/bin/env bash
# Restored December 9 FORCE recipe on the frozen broad147 selection.
# Activate hybridmimic first. --dry-run prints the launch; trailing args override defaults.
set -euo pipefail
FORCE_DRY_RUN=false
if [[ "${1:-}" == --dry-run ]]; then
  FORCE_DRY_RUN=true
  shift
fi
FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
export PYTHONNOUSERSITE=1
FORCE_COMMAND=(
  "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py
  --task Tracking-WBC-FORCE-T1-v0
  --motion_dir retargeted_motion/force_broad147_v1/train
  --reference_mode points --seed 42 --start_from_beginning_probability 0.2
  --num_envs 4096 --max_iterations 10000
  --device cuda:0 --headless
  --logger wandb --log_project_name hybrid_mimic
  --run_name force_broad147_dec9_recipe
  agent.resume=false
  agent.num_steps_per_env=24
  agent.force_mean_regularization.coefficient=0.0
  env.force_reward_rate=2.5
  env.force_sampling.enabled=true
  env.force_sampling.length_weighted_after_iterations=5000
  env.terminations.anchor_pos.params.threshold=0.25
  env.actions.wbc_force.controller.foot_point_swing_weight=0.0
  env.actions.wbc_force.controller.foot_point_support_weight=0.0
  env.actions.wbc_force.controller.torque_smoothing_weight=0.0
  env.actions.wbc_force.controller.learned_posture_gains=false
  env.actions.wbc_force.controller.posture_position_gain=225.0
  env.actions.wbc_force.controller.posture_velocity_gain=30.0
  env.actions.wbc_force.controller.com_position_gain=0.0
  env.actions.wbc_force.controller.relative_com_position_gain=40.0
  env.actions.wbc_force.controller.pelvis_weight=5.0
  env.actions.wbc_force.controller.swing_weight=0.0
  env.rewards.motion_completion.weight=1.0
  env.rewards.failure_termination.weight=-0.05
  env.rewards.swing_force.weight=-0.1
  env.rewards.swing_contact_force.weight=-0.5
  env.rewards.action_change.weight=-0.1
  env.rewards.foot_cap_consistency.weight=-0.02
  env.rewards.false_zero.weight=-0.1
  env.rewards.support_deficit.weight=-0.4
  env.rewards.grounded_corner_velocity.weight=-0.1
  env.rewards.tracking_gain_deviation.weight=0.0
  env.rewards.sole_point_tracking.weight=-0.4
  env.rewards.com_tracking.weight=-0.25
  env.rewards.swing_clearance.weight=0.0
  "$@"
)
if "$FORCE_DRY_RUN"; then
  printf '%q ' "${FORCE_COMMAND[@]}"
  printf '\n'
else
  mkdir -p "$WARP_CACHE_PATH"
  exec "${FORCE_COMMAND[@]}"
fi

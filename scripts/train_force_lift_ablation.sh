#!/usr/bin/env bash
# Bounded FORCE diagnostic continuations; run after conda activate hybridmimic.
# Usage: bash scripts/train_force_lift_ablation.sh baseline|clearance [--dry-run] [train.py overrides]
set -euo pipefail

FORCE_LIFT_VARIANT="${1:-}"
case "$FORCE_LIFT_VARIANT" in
  baseline) FORCE_LIFT_CLEARANCE_WEIGHT=0.0 ;;
  clearance) FORCE_LIFT_CLEARANCE_WEIGHT=-0.1 ;;
  *)
    echo 'Usage: bash scripts/train_force_lift_ablation.sh baseline|clearance [--dry-run] [train.py overrides]' >&2
    exit 2
    ;;
esac
shift
FORCE_LIFT_DRY_RUN=false
if [[ "${1:-}" == --dry-run ]]; then
  FORCE_LIFT_DRY_RUN=true
  shift
fi

FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$FORCE_REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
export PYTHONNOUSERSITE=1
mkdir -p "$WARP_CACHE_PATH"

FORCE_LIFT_LOAD_RUN="${FORCE_LIFT_LOAD_RUN:-2026-12-09_04-36-18_force_fixed_pd}"
FORCE_LIFT_LOAD_CHECKPOINT="${FORCE_LIFT_LOAD_CHECKPOINT:-model_6000.pt}"
if [[ ! -f "logs/rsl_rl/force/$FORCE_LIFT_LOAD_RUN/$FORCE_LIFT_LOAD_CHECKPOINT" ]]; then
  echo "Missing FORCE checkpoint: logs/rsl_rl/force/$FORCE_LIFT_LOAD_RUN/$FORCE_LIFT_LOAD_CHECKPOINT" >&2
  exit 2
fi

FORCE_LIFT_COMMAND=(
  "${FORCE_PYTHON:-python}" scripts/rsl_rl/train.py
  --task Tracking-WBC-FORCE-T1-v0
  --motion_dir retargeted_motion/training_showcase30
  --reference_mode points --seed 42
  --num_envs 512 --max_iterations 200
  --device cuda:0 --headless
  --logger wandb --log_project_name hybrid_mimic
  --run_name "force_lift_${FORCE_LIFT_VARIANT}_from_dec9_6000"
  agent.resume=true
  "agent.load_run=$FORCE_LIFT_LOAD_RUN"
  "agent.load_checkpoint=$FORCE_LIFT_LOAD_CHECKPOINT"
  agent.save_interval=100
  agent.force_mean_regularization.coefficient=0.0
  env.force_reward_rate=2.5
  env.rewards.action_change.weight=-0.1
  env.force_sampling.enabled=false
  env.actions.wbc_force.controller.torque_smoothing_weight=0.0
  env.terminations.anchor_pos.params.threshold=0.25
  "env.rewards.swing_clearance.weight=$FORCE_LIFT_CLEARANCE_WEIGHT"
  "$@"
)

if "$FORCE_LIFT_DRY_RUN"; then
  printf '%q ' "${FORCE_LIFT_COMMAND[@]}"
  printf '\n'
else
  exec "${FORCE_LIFT_COMMAND[@]}"
fi

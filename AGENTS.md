# Repository guidance

## Evaluation preferences

- The user's "16-motion evaluation" now means the fixed failure-focused suite
  `retargeted_motion/evaluation_hard16` (`force_hard16_v1`), replacing the old
  mixed easy/hard selection. Pass this directory explicitly with `--motions`
  to `scripts/eval_force_motion_suite.py`.
- This suite contains 14 problematic trained clips (6 did not complete and
  8 completed with severe horizontal drift) plus 2 held-out failures:
  quick advance and crouch-to-ready. The exact motion hashes and selection
  evidence are in its `manifest.json`; the November 27 momentum checkpoint's
  results are in `baseline_results.json`.
- Evaluate only the new/latest model unless the user explicitly requests
  additional models. Reuse verified existing baseline results for comparisons.
- Keep this suite fixed across checkpoint comparisons, including motions that
  later improve. Change membership only on explicit request and version the
  suite. Report completion and tracking quality separately, and distinguish
  the 14 trained clips from the 2 held-out clips. This selected set does not
  estimate success over all training or unseen motions.
- For broader trained-motion reviews, prioritize plausible failures and reuse
  existing results; do not default to exhaustive runs of simple motions.
  Report results directly in chat unless the user requests another destination.

## Training preferences

- Always recommend Weights & Biases (`--logger wandb`) with
  `--log_project_name hybrid_mimic` for training. Use another logger only when
  the user explicitly requests it. Apply this to smoke runs as well.
- The user's "default", "flat", or "BeyondMimic" baseline means
  `Tracking-Flat-T1-v0`. Use an explicit `--task` in suggested commands;
  `train.py` currently defaults to WBC-FORCE, which is a separate task.
- `Tracking-Hybrid-T1-v0` is the separate centroidal-hybrid task. Do not
  substitute it or WBC-FORCE for the flat baseline.
- Flat training supports a single NPZ or a compatible motion folder. For side-step training,
  use `retargeted_motion/training_list/20_side_step_left.npz` or
  `retargeted_motion/training_list/21_side_step_right.npz`. For multiple motions,
  use `--motion_dir retargeted_motion/training_failure14` or the full
  `retargeted_motion/training_list`. Keep flat clip selection and boundary handling
  in `FlatMotionCommand`; preserve the original shared reset and FORCE advancement.
- Run from the repository root with `conda activate hybridmimic`. Include
  `CUDA_VISIBLE_DEVICES` when giving server launch commands. With one physical
  GPU exposed, use `--device cuda:0` regardless of its physical index.
- Authenticate W&B with `wandb login` or an existing `WANDB_API_KEY`.
  Never put actual credentials in repository files.

## Retargeting preferences

- Reasonable foot sliding is allowed. Do not impose planted-foot XY locks or
  zero foot velocity by default.
- Treat near-floor sliding fractions as review diagnostics, not automatic
  rejection criteria. Assess collision clearance, abrupt correction-induced
  movement, motion fidelity, and tracking quality when judging a repair.
- Feasibility repair must export every selected motion. Keep the explicit
  extra-contact source exclusions separate; do not reject clips for body tilt,
  residual overlap, correction size, acceleration or solver difficulty. Report
  those issues as diagnostics and retain the original when a correction fails.
  Array corruption or missing input is an operational error, not a quality gate.

## Server cache permissions

The server has previously failed during Warp initialization with
`PermissionError: [Errno 13] Permission denied: '/ephemeral/cache'`.
For server launch instructions, set writable cache paths after activating the
environment and from the repository root, in the same shell as training:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
```

Keep generated `.cache/` contents out of version control. The cache fix does
not require changing GPU selection or robot/controller gains.

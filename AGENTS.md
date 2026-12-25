# Repository guidance

## Evaluation preferences

- Evaluate training performance using the actual repaired motion NPZs used by
  the selected run. Verify the motion directory against its saved configuration
  and the files against their manifest; pass the selected directory explicitly
  with `--motions` to `scripts/eval_force_motion_suite.py`.
- Evaluate only the new/latest model unless the user explicitly requests
  additional models. Reuse verified existing baseline results for comparisons.
- Report completion and tracking quality separately, and distinguish trained
  motions from held-out motions. Selected difficult clips do not estimate
  success over all training or unseen motions. State when reference files or
  evaluation selections differ between comparisons.
- For broader trained-motion reviews, prioritize plausible failures and reuse
  existing results; do not default to exhaustive runs of simple motions.
  Report results directly in chat unless the user requests another destination.

## Training preferences

- Use direct Python commands from the repository root, normally
  `python train.py ...`. Do not create or recommend `.sh` training wrappers
  unless explicitly requested.
- Start requested Python commands with the literal prefix
  `WANDB_API_KEY="$WANDB_API_KEY"`, before any other environment assignments
  and `python`. Reference the existing variable; never expand or print its value
  while preparing commands or put an actual key in a file.
- Keep commands minimal: verify the selected entry point/task's current defaults
  and omit arguments, Hydra overrides, and setup already provided by those
  defaults. Include required inputs and requested non-default settings only;
  the W&B environment prefix above is explicitly requested. Do not repeat default
  task, logger/project, device, seed, reward, sampling, or PPO settings for emphasis.
- FORCE v0 and archived Beta PPO use the current cap-change weight `-0.15`. Use historical
  `-0.1` only for an explicitly requested historical reward comparison. Matching
  GPU/environment counts alone does not imply reverting reward settings.
- Use Weights & Biases with project `hybrid_mimic` for training, including smoke
  runs. Add `--logger wandb` and `--log_project_name hybrid_mimic` only when needed
  to override different defaults. Use another logger only when explicitly requested.
- The user's "default", "flat", or "BeyondMimic" baseline means
  `Tracking-Flat-T1-v0`. Select that baseline with `--task Tracking-Flat-T1-v0`;
  `train.py` currently defaults to WBC-FORCE, which is a separate task.
- `Tracking-Hybrid-T1-v0` is the separate centroidal-hybrid task. Do not
  substitute it or WBC-FORCE for the flat baseline.
- Flat training supports a single NPZ or a compatible motion folder. For side-step training,
  use `retargeted_motion/training_list/20_side_step_left.npz` or
  `retargeted_motion/training_list/21_side_step_right.npz`. For multiple motions,
  use `--motion_dir retargeted_motion/training_failure14` or the full
  `retargeted_motion/training_list`. Keep flat clip selection and boundary handling
  in `FlatMotionCommand`; preserve the original shared reset and FORCE advancement.
- Run from the repository root with `conda activate hybridmimic`. Set
  `CUDA_VISIBLE_DEVICES` when needed to select physical GPUs. With one physical
  GPU exposed, the logical device is `cuda:0` regardless of its physical index;
  omit `--device cuda:0` when it is already the default.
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
The root `python train.py` entry point already configures writable repository-local
cache paths; omit redundant cache exports and directory creation for that command.
For entry points that do not configure them, set writable cache paths after
activating the environment and from the repository root, in the same shell:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
```

Keep generated `.cache/` contents out of version control. The cache fix does
not require changing GPU selection or robot/controller gains.

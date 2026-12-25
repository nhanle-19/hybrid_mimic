# HybridMimic WBC tasks

Two Booster T1 tasks learn reference-conditioned settings for a whole-body QP
controller. WBC-ACC learns force caps and foot-acceleration tracking weights;
WBC-FORCE learns force caps. FORCE v0 uses Gaussian PPO; v1 uses Hybrid MPO; v2 uses automatic
sequence search and policy distillation. Optional Cartesian tracking is disabled by default.

| Use | Task |
| --- | --- |
| Default baseline (flat / BeyondMimic) | `Tracking-Flat-T1-v0` |
| Centroidal-hybrid training | `Tracking-Hybrid-T1-v0` |
| ACC training | `Tracking-WBC-ACC-T1-v0` |
| ACC evaluation | `Tracking-WBC-ACC-T1-Eval-v0` |
| Standing controller test | `Standing-WBC-ACC-T1-v0` |
| FORCE v0 training (Gaussian, domain randomization) | `Tracking-WBC-FORCE-T1-v0` |
| FORCE v0 evaluation (nominal physics) | `Tracking-WBC-FORCE-T1-Eval-v0` |
| FORCE v1 training (Hybrid MPO, domain randomization) | `Tracking-WBC-FORCE-T1-v1` |
| FORCE v1 evaluation (nominal physics) | `Tracking-WBC-FORCE-T1-Eval-v1` |
| FORCE v2 training (search/distillation, nominal physics) | `Tracking-WBC-FORCE-T1-v2` |
| FORCE v2 evaluation (nominal physics) | `Tracking-WBC-FORCE-T1-Eval-v2` |
| Archived Beta PPO | `Tracking-WBC-FORCE-BETA-T1-v0` |
| Legacy force-cap standing test | `Standing-WBC-FORCE-T1-v0` |

The default baseline means `Tracking-Flat-T1-v0`; see
[flat baseline training](#train-the-flat-beyondmimic-baseline). Always specify
`--task` to select it. The script's current CLI default is
`Tracking-WBC-FORCE-T1-v0`: full domain randomization,
sole-point/COM tracking, and eight force-cap outputs with fixed posture Kp/Kd.
Use direct `python train.py` commands with an explicit task and motion directory;
the [broad147 command](#train-wbc-force) uses the corrected 147-motion library
and saves checkpoints to `logs/rsl_rl/force/`. For the updated versions of the
historical 30 motions, see [the 30-motion training command](retargeted_motion/training_showcase30_repaired_v1/README.md).

Both FORCE2 versions and the FORCE2-DR alias are retired: their task registrations
and `train_force2.sh` launcher have been removed. Shared controller code still lives
in the `t1_wbc_force2` package; saved runs and historical source remain available. Archived pre-consolidation FORCE policies use
`Tracking-WBC-FORCE-LEGACY-T1-v0` or `Tracking-WBC-FORCE-LEGACY-T1-Eval-v0`,
with `logs/history/t1_wbc_force/`. Standing/toy FORCE fixtures retain their
legacy controller. Retained checkpoints and saved run configs keep their original contents.

### FORCE v1 and v2: new learners

Both tasks learn the existing eight corner force caps with fixed posture gains.
V1 uses **Hybrid MPO**: a categorical policy chooses a coordinated zero-cap
pattern or repeats its previous pattern; continuous outputs set the active cap
magnitudes. Replay, twin Q functions and separate categorical/continuous KL
constraints replace PPO. V2 uses **automatic simulator sequence search and
policy distillation**: parallel candidates start at the same reference frame,
search short cap sequences, and teach the policy only when they outperform it.
No manually labeled control frames are required.

Both add measured clearance/load feedback and previous-cap memory. Physical
swing-clearance penalties are enabled (v1 −0.2, v2 −0.3); the cap-change penalty
remains −0.15. V1 retains domain randomization. V2 searches under nominal physics
so candidates can be compared from matching states. These are new training
experiments, not a claim of improved lift success.

Start fresh; old Gaussian and Beta checkpoints are incompatible with the new
learners. From the repository root:

```bash
conda activate hybridmimic
WANDB_API_KEY="$WANDB_API_KEY" python train.py --task Tracking-WBC-FORCE-T1-v1 --motion_dir retargeted_motion/training_showcase30_repaired_v1 --headless
WANDB_API_KEY="$WANDB_API_KEY" python train.py --task Tracking-WBC-FORCE-T1-v2 --motion_dir retargeted_motion/training_showcase30_repaired_v1 --headless
```

These commands are alternatives. Both default to W&B project `hybrid_mimic`.
Checkpoints go to `logs/rsl_rl/force_mpo/` and `logs/rsl_rl/force_search/`.
For v2, the environment count per GPU must be divisible by the default 16
candidates. The default 1024 environments provide 64 independent search groups.
See [method details, compute budget, validation and evaluation](docs/force_learning_methods.md).

Old Beta PPO checkpoints remain usable with `Tracking-WBC-FORCE-BETA-T1-v0`
(training/contacts evaluation) or `Tracking-WBC-FORCE-BETA-T1-Eval-v0` (playback).
They remain in `logs/rsl_rl/force_beta/`. Their saved configurations and weights
are unchanged. Beta inference still uses its mean and original bounded decoder.

See [the controller formulation and validation commands](docs/wbc_acc_controller.md).
See [WBC-FORCE's learned force inequalities and commands](docs/wbc_force_controller.md).

[WBC-AUTHORITY](docs/wbc_authority_controller.md) adds six bounded
translational contact-cost authorities (xyz per foot), with no rotational contact
cost or authority-dependent force/moment bounds. Physical contact constraints
and fixed normal-force caps remain, with separate training and evaluation tasks.
The original PD and centroidal-hybrid tasks remain available.

Local artifacts are listed in [the output index](outputs/index.html).
Outputs are grouped into `evaluations/` (flat, FORCE, generalization),
`comparisons/`, `diagnostics/`, `motion_preparation/`, `videos/`, `runtime/`,
and `archive/`. Use `YYYY-MM-DD_description` for new run folders; avoid
ambiguous names such as `latest`. The [flat evaluation index](outputs/evaluations/flat/index.html)
links the separate sidestep and dance rollouts, videos and tracking checks.
Folders labeled `legacy16` use the old mixed suite, not the fixed hard16 suite.
The [November 30 move manifest](outputs/archive/organization/2026-11-30/move_manifest.json)
maps original paths to current locations and records preserved file hashes.
Original machine records and logs retain their historical paths; navigation
and scripts use the new locations. The [November 30 cleanup manifest](outputs/archive/cleanup/2026-11-30/cleanup_manifest.json)
records the subsequent removal of Python caches, empty logs, and explicitly
invalid simulator attempts. Valid rollouts and baselines were retained.
The [November 17 cleanup manifest](outputs/archive/2026-11-17_cleanup_manifest.json)
records the earlier removals. Local outputs are ignored by Git and are not
included in a fresh clone.
The [training log index](logs/index.html) lists retained checkpoint interfaces,
motion sources and DR settings. The [log retention manifest](logs/retention_manifest_20261121.json)
records the November 21 checkpoint pruning and archived validation provenance.
All FORCE2 and FORCE2-DR runs remain in `logs/rsl_rl/`, regardless of motion
source, DR setting or eight/ten-output variant. Older flat, momentum, ACC,
AUTHORITY and legacy FORCE types are in [training history](logs/history/index.html).
The [relocation manifest](logs/history_manifest_20261121.json) maps historical
paths to their current locations; saved run metadata retains its original text.

## Setup

Use a dedicated Conda environment named `hybridmimic` with the following stack:

| Component | Version |
| --- | --- |
| Python | 3.10.21 |
| Isaac Sim | 4.5.0 |
| Isaac Lab | 2.2.0 (Git tag `v2.2.0`) |
| PyTorch | 2.7.0, CUDA 12.8 wheel (`cu128`) |
| torchvision | 0.22.0, CUDA 12.8 wheel (`cu128`) |
| RSL-RL (`rsl-rl-lib`) | 2.3.3 |
| NumPy | 1.26.4 (`numpy<2` required) |
| W&B | `wandb>=0.19` (project requirement) |

Isaac Lab 2.2.0 supports Isaac Sim 4.5 and supplies the quaternion inverse and
filtered contact-force history APIs used by the tasks. See the
[release notes](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.2.0) and
[RSL-RL dependency definitions](https://github.com/isaac-sim/IsaacLab/blob/v2.2.0/source/isaaclab_rl/setup.py).
The reported server training environment uses Python 3.10.21, Isaac Sim
4.5.0.0, the Isaac Lab 2.2.0 checkout (`isaaclab` package 0.44.9 and
`isaaclab_rl` package 0.2.3), RSL-RL 2.3.3, and PyTorch 2.7.0+cu128.
The remaining pins above are repository setup requirements, not a complete
server dependency snapshot. Exact reproduction also requires the server's
dependency freeze and any source modifications. A fresh local installation
still needs the short PD pipeline check below before full training.

### Create a fresh Conda environment

Run these commands on the local machine. If `hybridmimic` already exists,
inspect it before proceeding; these instructions do not remove existing
environments. Disable user-site packages to avoid loading conflicting packages
or editable checkouts from `~/.local`:

```bash
conda create -n hybridmimic python=3.10.21 pip -y
conda activate hybridmimic
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate hybridmimic

python -m pip install --upgrade pip
python -m pip install \
  "torch==2.7.0" "torchvision==0.22.0" \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install \
  "isaacsim[all,extscache]==4.5.0" \
  --extra-index-url https://pypi.nvidia.com
```

From the project repository root, download Isaac Lab alongside the project:

```bash
cd ..
git clone --branch v2.2.0 --depth 1 \
  https://github.com/isaac-sim/IsaacLab.git IsaacLab-hybridmimic-2.2.0
cd IsaacLab-hybridmimic-2.2.0

python -m pip install "numpy==1.26.4" \
  "torch==2.7.0" "torchvision==0.22.0" "rsl-rl-lib==2.3.3" \
  -e source/isaaclab \
  -e source/isaaclab_assets \
  -e source/isaaclab_tasks \
  -e source/isaaclab_mimic \
  -e source/isaaclab_rl

cd ../hybrid_mimic
```

This installs the Python packages without invoking the Isaac Lab installer's
system-package installation step. The CUDA wheel requires a compatible NVIDIA
driver. Installation references: [Isaac Sim 4.5](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/install_python.html)
and [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/).

From the repository root, install this package in editable mode:

```bash
python -m pip install -e source/whole_body_tracking
python -m pip check
```

Verify versions and import locations in the activated environment:

```bash
python -m pip show isaacsim isaaclab isaaclab-rl rsl-rl-lib torch
python -c "import sys, site, rsl_rl; print(sys.executable); print('User packages enabled:', site.ENABLE_USER_SITE); print(rsl_rl.__file__)"
```

User packages should be disabled (`False`), and RSL-RL should load from the
`hybridmimic` environment rather than another project's editable checkout.

Resolve reported dependency conflicts before training. The examples below show
W&B authentication explicitly.

Run all commands below from the repository root.

### Training logging, GPU selection, and server caches

Use **Weights & Biases** for training, including short smoke runs, with
`--logger wandb --log_project_name hybrid_mimic`. The PPO configurations and
FORCE launcher default to this logger and project. Authenticate once with
`wandb login`, or use an existing `WANDB_API_KEY` in the shell.

On the server, Warp initialization can fail with
`PermissionError: [Errno 13] Permission denied: '/ephemeral/cache'`.
Redirect the caches to the writable repository directory before launching
Python. Warp 1.5 supports `WARP_CACHE_PATH` directly.

```bash
conda activate hybridmimic
# Run from the repository root.
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
export CUDA_VISIBLE_DEVICES=0
```

Keep these exports in the same shell as training. To expose another physical
GPU, change `CUDA_VISIBLE_DEVICES` to its index; keep `--device cuda:0` when
only one GPU is exposed. Generated `.cache/` contents are ignored by Git.

## Convert a retargeted motion

In your Isaac Lab environment, convert the retargeted G18 kick into the training
format and upload it to W&B. Use this Bash prompt to pass the API key directly
to the conversion command:

```bash
read -rsp "W&B API key: " WANDB_API_KEY
echo

WANDB_API_KEY="$WANDB_API_KEY" python scripts/csv_to_npz.py \
  --input_file retargeted_motion/g18_push_kick_right_t1.npz \
  --input_fps 30 \
  --output_fps 50 \
  --output_name g18_push_kick_right_t1 \
  --headless
```

Wait for the W&B upload to finish, then stop the replay with Ctrl+C. The key
remains a shell variable and is passed to this command without `export`.
A detached tmux pane keeps its shell and variables alive until the shell exits.

The source motion is approximately 29.7406 FPS; the converter currently uses
integer input FPS, so `--input_fps 30` makes playback approximately 0.9% faster.

For training, use `--registry_name ENTITY/csv_to_npz/g18_push_kick_right_t1:latest`,
replacing `ENTITY` with the W&B username or team that owns the artifact. To use
the key in the same shell, prefix the training command with
`WANDB_API_KEY="$WANDB_API_KEY"` as above.

## Train

### Train the WBC-ACC controller

Use W&B logging in the same `hybrid_mimic` project, with GPU 0 exposed:

```bash
conda activate hybridmimic
python -m pip install -r requirements-wbc_acc.txt

read -rsp "W&B API key: " WANDB_API_KEY
echo

CUDA_VISIBLE_DEVICES=0 WANDB_API_KEY="$WANDB_API_KEY" python scripts/rsl_rl/train.py \
  --task Tracking-WBC-ACC-T1-v0 \
  --motion_file retargeted_motion/g18_push_kick_right_t1_training.npz \
  --device cuda:0 \
  --num_envs 1024 \
  --headless \
  --logger wandb \
  --log_project_name hybrid_mimic \
  --run_name wbc_acc_g18_push_kick_right
```

Simulation, policy training, analytical dynamics, and batched QP solves use the
exposed GPU. WBC-ACC defaults to 1,024 parallel environments and 30,000 iterations
and saves checkpoints under `logs/rsl_rl/t1_wbc_acc/`. Train a fresh policy because
the 14-output contact-policy interface is incompatible with older action layouts. For each foot the reference-only actor produces support
activation and six motion weights. Actual collider geometry gates force
availability; all six contact-motion requests are soft. Tracking rewards and
fall termination are retained, with a measured-slip penalty. An alive reward adds
+1 per simulated second survived, excluding failure steps and including timeouts,
in place of the fixed termination penalty.
See [WBC-ACC validation and evaluation](docs/wbc_acc_controller.md) for the current
tracking limitations and evaluation commands.

### Two-GPU FORCE training on the HDM05 dataset

From the repository root, after the prepared dataset has been copied to the
server and GPUs 0 and 1 are available:

```bash
conda activate hybridmimic
wandb login  # only needed if W&B is not already authenticated
CUDA_VISIBLE_DEVICES=0,1 python train.py --num_gpus 2 \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/hdm05_feet_only_v2/train \
  --num_envs 4096 --max_iterations 30000 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_hdm05_2gpu \
  agent.resume=false
```

The root Python launcher starts one process per GPU, sets writable cache paths,
and forwards the remaining arguments to `scripts/rsl_rl/train.py`. This command
starts a fresh run with **4096 environments per GPU, 8192 total**, for 30000 PPO
iterations, using W&B project `hybrid_mimic`. For a short integration check, use
`--num_envs 64 --max_iterations 3`. The prepared dataset is ignored by Git and
must already exist on the server.

After simulation startup, each worker prepares the motion references on CPU.
Rank 0 prints progress about every 15 seconds between clips and a completion
summary, instead of dumping every clip's report and filename. Detailed reference
preparation reports remain available to the evaluation exporters.

FORCE posture gains are **fixed by default** at Kp=225, Kd=30. `--freeze_pd` can
make that choice explicit. Fixed PD uses eight force-cap actions instead of the
ten actions in learned-PD experiments, so start a fresh run when switching from learned PD;
an existing ten-action checkpoint cannot resume into the eight-action policy.
The fixed exploration standard deviation is separate from the PD gains.

RSL-RL synchronizes policy gradients through NCCL. This repository additionally
pools observation-normalizer statistics, rollout advantage normalization, and
FORCE metric numerators/counts across ranks. Each rank has a different seed;
clip selection and adaptive phase sampling run independently on each GPU.
Rank 0 writes W&B logs and checkpoints. `distributed_verification.json` checks
that both ranks finish with identical, finite policy and normalizer state.
Optional stage profiles use separate filenames per rank.

With 24 steps per environment, each update collects 196608 transitions instead
of 98304 at 4096 total environments. Learning rate, PPO epochs, rewards, controller,
and motion boundaries retain their configured values. The larger batch changes
the optimization trajectory; a successful smoke test verifies execution and
synchronization, not eventual tracking quality or a twofold speedup. Compare
trained checkpoints using the fixed hard16 suite. FORCE completion/diagnostic
metrics and losses aggregate both ranks; RSL-RL's standard `Train/mean_reward`
and `Train/mean_episode_length` retain its rank-0 recent-episode buffer semantics.
`WBCForce/Sampling/*` describes the active environment population at each
rollout boundary, not coverage of every motion phase.

### Train WBC-FORCE

Gaussian FORCE v0 outputs **eight actions**: left sole corners 0–3, then right
sole corners 0–3 in stored `sole_vertices` order. Optional learned posture gains
add two actions. archived Beta PPO uses the bounded decoder described above. For v0, decode each cap with
`c_i = clip((sigmoid(action_i)-0.1)/0.9, 0, 1)`; the QP enforces
`0 <= Fz_i <= robot_mass * 9.81 * c_i` N independently at each corner.
The Gaussian mean is the unrestricted linear actor output in training,
deterministic playback, and ONNX/JIT export. Each action's standard deviation is
fixed at **1.0** as a non-trainable buffer. At action 0 the cap is 0.4444.
Exact zero starts at approximately -2.1972; full
capacity is approached asymptotically (manual full-cap inputs use +40 for
float32/float64 saturation). Start a fresh training run for this policy; archived
bounded-mean checkpoints use the retained legacy policy class for playback.
Each point's full cap is one robot body weight: **310.13685 N** for the
31.61436 kg T1 model. `point_force_max_body_weights=1.0` controls this scale.
There is no additional total-foot cap; four fully enabled corners allow up to
1,240.55 N per foot, subject to dynamics, friction, and torque limits.
All four modeled corners of each foot
remain available: two-foot FORCE uses no actual- or reference-geometry contact
mask in training or evaluation. The learned caps control loading, with the
non-contact penalty teaching unloading during reference swing. The controller
uses robot-model kinematics for force moment arms and Jacobians, without a
floor-height contact test. The QP distributes force among the four corners,
subject to their independent caps; unused capacity at one corner cannot be
borrowed by another.
Friction, dynamics, and torque limits still apply.
Momentum, posture, and pelvis tracking use the restored December 9 defaults.
The optional Cartesian foot task defaults to zero weight. ACC, AUTHORITY, and the separate manual crawl controller retain their
existing contact handling.

Current FORCE v0 and v1 retain optional
**ordinary four-corner XYZ tracking**, disabled by default for the restart.
When explicitly enabled, each corner requests
`a_target = Kp * (p_ref - p_actual) + Kd * (v_ref - v_actual)` in the shared
world/ground frame. The QP minimizes the corner acceleration residuals,
averaged over the four points of each foot. This tracks orientation through
the corner geometry as well as position. Support follows reference position
and velocity, including sliding; it does not pin XY or force zero velocity.
This task requires foot positions registered to the reference frame;
it intentionally responds to global position errors that the original
relative-COM feedback ignores.

The controller fields below live under `env.actions.wbc_force.controller` in
Hydra overrides. These defaults apply to new launches through `train.py` and
the FORCE shell launchers. Fixed posture gains remain the default.
Archived checkpoint evaluation restores supported recorded settings, with zero
tracking weights for missing old fields. Removed release-Z settings are recorded
as `removed_training_controller_settings`; a nonzero historical setting marks
`training_controller_matches=false`. The removed objective is never restored.

| Field | Default | Meaning |
| --- | ---: | --- |
| `foot_point_swing_weight` | 0 | Cartesian XYZ task weight during reference swing |
| `foot_point_support_weight` | 0 | Cartesian task weight during reference support |
| `torque_smoothing_weight` | 0 | Optional cost on changes in the complete joint torque command |
| `foot_point_position_gain` | 80 | XYZ position feedback gain, s^-2 |
| `foot_point_velocity_gain` | 16 | XYZ velocity feedback gain, s^-1 |
| `foot_point_swing_height_low` | 0.005 | Start of support-to-swing blend, m |
| `foot_point_swing_height_high` | 0.020 | Full swing weight clearance, m |

A smoothstep blend uses the **lowest reference sole corner** between those
clearances. Policy caps, actual load, and actual foot height do not select or
disable the task. Recorded per-clip export floor padding is subtracted from
the new point targets before computing clearance; reference poses, joint
targets, and motion timing are unchanged. The existing legacy `swing_weight`
must remain zero because it selects a different, cap-dependent task.

Both foot-point weights are zero in the restored baseline. Setting support and swing weights to the same value gives constant
XYZ tracking weight throughout the motion; no manually timed weight schedule
is required. These are ordinary acceleration residuals built from position and
velocity errors, with no own-foot-wrench subtraction.

Offline COM repair is a separate change. Select a repaired motion directory
explicitly; a running trainer retains its loaded motion library and must be
restarted/resumed to load different files. Existing repaired candidates are not
a validated tracking improvement.

For later comparisons, both `scripts/rsl_rl/eval_force_contacts.py` and
`scripts/eval_force_motion_suite.py` accept the fields above as `--` flags.
For example, `--foot_point_swing_weight 10 --foot_point_support_weight 10`
tests a constant XYZ tracking weight on an archived checkpoint. Without
overrides, the evaluator restores supported saved settings. It records all
overrides, and the suite rejects reuse of results with different overrides or
the removed release-Z objective.
Diagnostics include `foot_point_reference_swing`, `foot_point_tracking_weights`,
per-corner position/velocity errors, and desired accelerations. When step
logging is enabled, `WBCForce/foot_point_position_rmse` and
`WBCForce/foot_point_velocity_rmse` report Cartesian errors. Numerical tests
cover the implementation; ordinary tracking still needs physical validation
before claiming a general improvement after retraining.

Start a **fresh run**: older two-output FORCE checkpoints and manual tables
are incompatible. Nominal posture gains are **225/30**, with learned adjustments
described below. Swing and false-zero
rewards now evaluate each reference corner separately. Reference geometry never
gates QP force availability; it also blends tracking weights when the optional
Cartesian sole task is enabled.

Recorded two-foot FORCE training and replay results below used the former
geometry gate. They are historical evidence and do not validate the current
ungated controller. Evaluate existing checkpoints again and train a fresh
policy to assess the intended learned-cap behavior. Historical artifacts remain
available; the separate crawl results are unaffected by this change.

Start the fresh broad147 server run from the repository root. Use an existing
W&B login or `WANDB_API_KEY` environment, or authenticate with `wandb login`:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/force_broad147_v1/train \
  --num_envs 4096 --max_iterations 10000 --device cuda:0 --headless \
  --reference_mode points --seed 42 --start_from_beginning_probability 0.2 \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_broad147_capchange015 \
  agent.resume=false agent.num_steps_per_env=24 \
  env.force_sampling.enabled=false env.rewards.action_change.weight=-0.15
```

The command explicitly selects `Tracking-WBC-FORCE-T1-v0`, the corrected
147-motion train directory, **4,096 environments and 10,000 iterations**, W&B
project `hybrid_mimic`, `cuda:0`, writable XDG/Warp caches and a fresh policy.
It saves checkpoints every 500 iterations and at completion in
`logs/rsl_rl/force/`. Fixed posture gains are **Kp=225, Kd=30**, with learned gain
adjustments disabled. Domain randomization is enabled. Trailing CLI/Hydra
arguments can change the budget or explicitly select another motion directory.

**Broad147 restart:** use the frozen corrected library in
`retargeted_motion/force_broad147_v1/train/` with the direct Python command above.
See [the restored recipe, preparation and evaluation plan](docs/force_broad147_restart.md).
Keep `training_list/` and other historical libraries unchanged for comparisons.
Copy the complete corrected dataset directory to the training server before launch.

The retained historical short selection contains **68 clips, totaling 23,210 frames at 50 Hz**:
34 originals and a left/right mirror of every original, including all walking
clips. Static standing (`03_standing`), narrow sway, and their mirrors are removed.
The set retains walk-in-place, wide tilted sway, sliding, sole/toe rotation, and the G3 front kick,
and adds the 28 contact-focused sources in `configs/contact_training_sources.json`:
turns, stance changes, bounce, cross punches, natural sway, walking starts/stops,
side steps, advance/retreat, dodges, crouch transitions, backward walking,
push kicks, forward walking, dance excerpts, and natural standing.
Long HDM sources use recorded excerpts; the manifest records crop times,
source hashes and reference preparation. New clips are kinematically prepared
references, not demonstrated FORCE2 policy successes. Synthetic sliding remains
to ensure sliding coverage while natural sliding candidates are assessed.
The `_mirrored.npz` files reflect world Y across the XZ plane, swap left/right
limbs, and transform rotations, velocities, and directional metadata together.
Original files are preserved. To regenerate missing mirrors or verify existing
ones, run `python scripts/mirror_training_motions.py` (NumPy only); it also updates
the manifest with source hashes. Both versions are sampled as separate clips.
Validate the installed selection with
`python scripts/validate_contact_training_list.py --directory retargeted_motion/training_list`.
The rebuild workflow is `scripts/build_contact_training_list.py`: `retarget`
uses the GMR environment, `assemble` uses the training environment, and `install`
requires a passing staging validation and preserves the previous folder as a backup.

For simulation-based refinement with the locally cloned `shooting-for-contact/`
repository, use `scripts/retarget_force2_dsms.py` in the isolated `.venvs/dsms`
environment. This uses the existing T1 references as optimization targets;
the upstream repo takes robot trajectories rather than raw human SMPL-X files.
This checkout uses CPU MuJoCo and IPOPT, with parallel workers and CPU
finite-difference threads. It has no CUDA/GPU optimization backend; selecting
a GPU or setting `CUDA_VISIBLE_DEVICES` will not accelerate this solver.
`scripts/dsms_t1_model.py` imports the training USD inertias, joint frames,
collision shapes and actuator limits. It verifies all reference body poses
against the resulting MuJoCo model before processing the collection. Every
original and mirror is optimized independently, with friction 0.6 and bounded
joint torques. The upstream position-servo tracking mode is used by default;
`--actuator-mode torque` selects its direct-torque variant.

Outputs go under a separate `--output` directory. Each clip records the
executed continuous simulation, controls, optimizer statuses and residuals,
independent replay error, tracking error, joint-speed/position violations and
contact penetration. By default every clip runs to its full source duration;
penetration, tracking error, joint-limit violations and torso orientation do
not stop generation. Screening runs afterward. Finite, bounded optimizer
controls are executed even when IPOPT has not converged, with every status
recorded. Unusable controls, nonfinite simulation or exceptions can still
end an attempt early; no missing frames are padded or replaced.
`candidate.npz` contains the actual simulated motion at 50 Hz without
post-hoc floor lifting or joint clamping. Check `complete` in its accompanying
assessment: numerical failures can leave a partial clip.
`summary.json` and `index.html`
distinguish completion from passing the physical/tracking screen. A capped
IPOPT solve is not reported as convergence, and a MuJoCo result is not a
PhysX or hardware feasibility certificate. No active references are replaced.
`--resume` reuses completed assessments only when their input hashes and
settings match. There is no wall-clock timeout per clip. The optimizer's
iteration budget limits each replan, not the duration of the output clip.

```bash
# One-time setup; the cloned shooting-for-contact directory must be present.
conda env create --prefix .venvs/dsms --file configs/dsms_environment.yml

# All active clips; CPU optimization can take substantial time.
.venvs/dsms/bin/python scripts/retarget_force2_dsms.py \
  --output outputs/force2_dsms_full70 --workers 8 --threads 2

# Adapter checks in the same environment.
.venvs/dsms/bin/python -m pytest -q tests/test_dsms_t1_adapter.py
```

For GPU refinement with the cloned `spider/` repository, use
`scripts/retarget_force2_spider.py`. It runs SPIDER's sampling optimizer and
MuJoCo Warp backend with **our Booster T1 USD physics**: masses, inertias,
joint frames, collision shapes and torque limits come from the project model.
SPIDER optimizes bounded position-servo targets; this does not run the FORCE2
policy or its QP. The upstream clone is unchanged.

The adapter processes all 68 current references, including mirrors. It keeps
their exact durations and 50 Hz output frame counts. Planning uses a 2 ms
simulation step, quaternion-aware reference interpolation and a shorter final
control interval when necessary. Penetration, tracking error and falls do not
terminate a clip; there is no wall-clock clip timeout. Numerical/runtime
exceptions are logged, and the batch moves on to the next motion.

```bash
# From hybrid_mimic/; the prepared Python 3.12 environment is .venvs/spider.
# All active clips, one clip at a time with 2,048 parallel GPU samples per plan.
.venvs/spider/bin/python -u scripts/retarget_force2_spider.py \
  --device cuda:0 --output outputs/motion_preparation/spider_default_partial

# Continue an interrupted batch.
.venvs/spider/bin/python -u scripts/retarget_force2_spider.py \
  --device cuda:0 --output outputs/motion_preparation/spider_default_partial --resume
```

Outputs: `motions/<name>.npz` contains full-duration clips in our training
format; `clips/<name>/run.log`, `progress.json`, `rollout.npz` and
`assessment.json` contain progress and diagnostics. `summary.json` tracks the
batch. Generation completion is separate from motion quality; active training
inputs are not replaced. GPU kernels compile on the first run and are cached.
`--samples` and `--iterations` adjust sampling effort (defaults 2048 and 16).
`--prepare-only` builds inputs without starting GPU optimization;
`--smoke-test` explicitly checks only 0.04 seconds and does not export a full
training clip. Runtime dependencies are in `configs/spider_runtime.txt`.

For an H100 server, build a portable bundle containing all active references,
the project T1 USD layers and limits, the adapter, and the exact SPIDER Python
source revision. It excludes environments, training logs and GPU caches.

```bash
# On the laptop, from hybrid_mimic/. Replace USER@SERVER with your SSH destination.
python3 scripts/package_force2_spider.py
scp outputs/force2_spider_h100.tar.gz USER@SERVER:~/

# On the server; Python 3.12 with venv, or Conda, must be available.
cd ~
tar -xzf force2_spider_h100.tar.gz
cd force2_spider
bash scripts/setup_force2_spider.sh

# Run in a shell with an allocated GPU. On Slurm, use a GPU job allocation.
nvidia-smi
.venvs/spider/bin/python -u scripts/retarget_force2_spider.py \
  --device cuda:0 --output outputs/motion_preparation/spider_default_partial --resume
```

The setup script installs the tested Torch 2.9.0 CUDA 12.8 build and the pinned
MuJoCo/Warp versions. It can install on a login node, but GPU execution requires
a compute allocation. `cuda:0` means the first GPU visible to the job; preserve
the scheduler's `CUDA_VISIBLE_DEVICES`. For a direct SSH GPU server, prefix the
run command with `nohup` and append `> spider.log 2>&1 &` to survive disconnects.
Keep the default sample count and iteration budget initially so timings compare
with the laptop. H100 performance must be measured on the actual workload.
The bundled `spider/UPSTREAM_COMMIT` preserves provenance without Git history.

To retrieve results to a separate local output directory:

```bash
rsync -avP USER@SERVER:~/force2_spider/outputs/motion_preparation/spider_default_partial/ \
  outputs/force2_spider_h100/
```

Use:

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_file retargeted_motion/training_list \
  --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name training_list \
  agent.resume=false
```

`--motion_dir` is an alias for `--motion_file`. FORCE defaults select clips
with equal probability throughout training (`env.force_sampling.enabled=false`).
Within the selected clip, phase sampling remains adaptive; 20% of
starts are at that clip's frame zero. Each episode ends at its own clip boundary. Reference
lookahead, derivative calculations and unloading lead-in remain within that
clip. Running rewards use the same fixed rate for every clip. Each clip reports
`WBCForce/Motion/<clip_name>/full_completion_percent` and `full_success_percent`
among ended episodes that started at frame zero. Completion requires executing
the clip through its final frame without a termination failure. Success also
requires **at least 90% physical lift for each foot during its requested swing**
and **at least 90% of frames within the positional tracking tolerances**:

- Requested swing: all four reference sole corners are at least 5 mm above ground
  after subtracting that clip's recorded `constant_floor_lift_m` export padding.
- Actual lift: all four actual corners are at least 5 mm above ground and the
  magnitude of measured vertical foot-to-ground force is at most 5 N.
- Tracking: whole-body COM XYZ error is at most 5 cm and **every** sole corner's
  COM-relative XYZ position error is at most 5 cm in the same frame. This uses
  the same nominal-mass COM and sole geometry as the tracking rewards. Absolute
  COM error catches global drift; corner errors catch local foot misplacement.

Force caps do not enter success. A physically lifted foot with positive caps
can qualify; zero-cap rates remain separate contact-policy diagnostics. The
tracking gate checks position, not joint angles or velocity tracking. The
thresholds are configurable in `env.rewards.motion_completion.params`.
These criteria change reporting, not rewards, termination or adaptive sampling.

The December 20 FORCE clearance pilot did **not** establish a useful path to
80% lift. Two matched 200-update, 512-environment continuations (seed 42) were
evaluated on five fixed trained clips. Macro physical lift was 17.28% for the
control and 19.74% with clearance, versus 19.09% for archived December 9.
Shallow-lift coverage rose only from 3.78% to 4.60%. Completion improved from
3/5 to 4/5, preserving the long kick that the control lost; December 9 also
completed 4/5. Common-prefix foot-position RMSE worsened by more than 10% on
front kick and left turn. This failed the predeclared +5 percentage-point
overall/shallow-lift gates and tracking-preservation gate. Do not scale this
reward-only continuation based on these results. The pilot used one training
seed and a smaller batch than December 9 (512 versus 2,048 environments), so
it is a screening result, not proof of an ultimate performance ceiling.
Artifacts and the fixed decision criteria are in
`outputs/diagnostics/force/2026-12-20_lift_pilot/`.

The follow-up manual side-step test also did not establish an 80% teacher
trajectory. It screened 384 cap-label rollouts (including controls/repeats),
then independently replayed the selected eight-corner tables. Completed manual
replays reached 21.84–22.33% physical lift and 5.63–6.34% shallow lift, versus
18.45% and 1.41% for the archived policy on this clip. The direct-release table
fell at 0.84 seconds: all left caps and predicted left force were zero, but
measured left load averaged 60.5 N. There were no QP failures in that replay.
An additional 64-case diagnostic tested delayed release, COM-target shifts,
manual support anchors, and their combinations; none reached the goal.
The modified-target cases are explicitly labeled and do not change production
settings. Results, editable CSV labels, and replay traces are under
`outputs/diagnostics/force/2026-12-20_manual_side_step/`. These bounded negative
results are not a proof of infeasibility or successful training demonstrations.

Further manual refinement screened another 128 label rollouts, followed by
64 matched QP cases. A fresh replay reached 22.33% physical lift and 6.34%
shallow lift, still near the preceding plateau. With the identical raw labels,
raising the vertical momentum weight tenfold reduced lift to 20.39% and
increased world sole RMSE from 4.31 to 11.39 cm. Adding stance sole-Z tracking
to that variant terminated on orientation at frame 135/322. All three replays
had zero QP failures. Frozen-state diagnosis reproduced recorded torques within
0.00003 Nm: at one falling state, requested vertical support was 463 N but the
QP selected 186 N. Tenfold actuator limits did not change that deficit;
vertical-priority changes increased predicted support while worsening other
balance demands. The same QP assigned support force while predicting upward
acceleration at all support sole corners. These results identify objective
conflicts and contact-model consistency as concrete concerns, without proving
that the 80% goal is infeasible. The tested soft-objective changes are not a
validated fix. Production QP defaults remain unchanged. Results, controller
provenance, and independently checked replay traces are in
`outputs/diagnostics/force/2026-12-20_manual_qp_tuning/`. Isaac Sim again exited
with a cleanup SIGSEGV after saving the complete diagnostic artifacts.

To reproduce the controlled FORCE lift experiment from December 9, use the
direct Python command below. Both variants resume
`logs/rsl_rl/force/2026-12-09_04-36-18_force_fixed_pd/model_6000.pt` on the same
30-motion library, with the original FORCE rewards and 576-input policy.
They explicitly retain equal clip selection, disable the later mean
regularizer, and restore the December 9 training controller settings
(torque smoothing `0`, torso-height guard `0.25 m`). The earlier `0.02`
smoothing showcase was an evaluation override, not that run's training setting.
The ordinary showcase and broad147 commands start fresh policies with uniform
clip selection throughout training. Length-based selection is disabled.

The only reward difference is `swing_clearance`: disabled in `baseline` and
weight `-0.1` in `clearance`. During whole-foot reference swing, a foot on the
floor costs 10% of the alive reward, whether the reference asks for a small
lift or a high kick. This deficit decreases linearly to zero when the lowest
actual sole corner reaches 5 mm; penetration continues increasing the cost.
Intentional toe/heel support is exempt. Existing physical swing-load and full
sole-position tracking penalties still enforce unloading and motion fidelity.
This is an opt-in hypothesis test, not a demonstrated 80% lift result.

```bash
conda activate hybridmimic
wandb login  # Or use an existing WANDB_API_KEY in the environment.
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_showcase30 \
  --reference_mode points --seed 42 \
  --num_envs 512 --max_iterations 200 --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_lift_baseline_from_dec9_6000 \
  agent.resume=true \
  agent.load_run=2026-12-09_04-36-18_force_fixed_pd \
  agent.load_checkpoint=model_6000.pt agent.save_interval=100 \
  agent.force_mean_regularization.coefficient=0.0 \
  env.force_reward_rate=2.5 env.rewards.action_change.weight=-0.1 \
  env.force_sampling.enabled=false \
  env.actions.wbc_force.controller.torque_smoothing_weight=0.0 \
  env.terminations.anchor_pos.params.threshold=0.25 \
  env.rewards.swing_clearance.weight=0.0
```

For the clearance variant, run the same command with
`--run_name force_lift_clearance_from_dec9_6000` and
`env.rewards.swing_clearance.weight=-0.1`.

Run from the repository root. The command sets writable Warp/cache paths and
uses `--device cuda:0`, W&B project `hybrid_mimic`, 512 environments, and
**200 additional PPO updates** per continuation, saving every 100 updates.
Edit the explicit arguments to change these budgets. Both runs
load the same policy, critic, normalization and optimizer checkpoint. The motion
runner also restores PPO's adaptive learning-rate scalar from the loaded
optimizer; otherwise RSL-RL starts that scalar at the configured initial rate
and overwrites the resumed optimizer rate on its first update. The control
distinguishes continued training from the added reward's effect.
Compare physical lift (clearance **and** measured unloading), completion,
tracking, and shallow-lift performance separately. `swing_clearance_goal_percent`
logs clearance alone and must not be reported as physical lift success.

Full-motion and suffix completion are printed separately from success. Success
denominators include failed attempts whose reference interval requests swing,
even if they fail before reaching that swing. Episodes/suffixes with no requested
swing are excluded from success, counted separately, and still reported under
completion. Their lift rate is `n/a`, not 100%. A foot with no requested swing
does not impose a lift requirement on the other foot. The 90% lift denominator
is requested swing time, not total episode time or the number of lift events;
the tracking denominator is the entire attempted reference interval.

`WBCForce/FullMotion/completion_percent` retains the former completion measure;
`WBCForce/FullMotion/success_percent` now applies both quality gates. Older logs
used `success_percent` for completion alone and are not directly comparable.
Console actual-lift and tracking percentages pool the latest rollout's samples,
whereas episode success uses each ended attempt's accumulated history. Rates
are omitted (`n/a`) when their denominator is empty.
Sampling, contact, cap, and reward diagnostics are reported across all motions.

Normal FORCE training skips legacy controller and motion-command summaries
that the runner discards (`env.actions.wbc_force.log_step_diagnostics=false`).
This also avoids reset-time CPU synchronization for those command metrics.
Headless training with standard managers and no recorder skips duplicate
episode reward/termination summaries and unused reward-display buffers; the
reward terms still accumulate the same console/W&B rollout statistics, including
per-motion completion and success. Required rewards, failure flags, resets,
sampling, and QP validity checks are preserved. Explicit diagnostic recording
retains full QP outputs. Set `log_step_diagnostics=true` to restore the legacy
telemetry and anchor-aligned command targets for custom consumers; debug
visualization also keeps those targets updated. Reference reads gather only
active frames, avoiding repeated whole-library body-array copies. These changes
take effect when a new training process starts; they do not modify a running job.

By default (`--reference_mode points`), the actor receives 576 values:
59 current reference values, four future sole-corner frames of 48 values each,
five measured-state frames of 59 values each, and a separate 30-value reference
momentum block. That block contains linear XYZ followed by angular XYZ momentum
at offsets `(0, 1, 3, 5, 10)`, in frame order. Both vectors use world axes;
angular momentum is about the reference whole-body COM. Units are kg*m/s and
kg*m^2/s. The values reuse the QP's cached nominal-model reference dynamics,
without measured robot state or randomized simulator inertials. All existing
position and velocity inputs remain. This input change requires a new training
run; the old 546-input checkpoints cannot be resumed directly.

Archived Beta PPO uses the same observation layout as FORCE v0. New v1/v2
append physical contact feedback and previous-cap memory, for 589 policy inputs. The retired FORCE2
redesign's extra clearance/height-difference inputs and physical reward set
are not part of archived Beta PPO. Beta diagnostics include `Loss/beta_kl`,
`Loss/beta_concentration`, and `Loss/beta_sample_std`; per-corner noise logging
reports the actual state-dependent Beta standard deviation.

For the full future-reference ablation, pass **`--reference_mode full`**.
Every selected frame `(0, 1, 3, 5, 10)` then contains all 23 joint positions,
23 joint velocities, and root position, WXYZ orientation, linear velocity and
angular velocity: 59 values per frame. This replaces the future COM-relative
sole-corner inputs with the earlier generalized reference. Both actor and
critic switch together. The separate momentum block and five measured-state
frames remain, giving the actor **620 inputs**. Lookahead still clamps at each
motion clip's endpoint. Rewards, including the `-0.25` swing-cap weight, keep
their configured values.

Start a fresh run when switching modes: the 576- and 620-input checkpoints
cannot be resumed across layouts. For example, from the repository root:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_list \
  --reference_mode full --num_envs 1024 --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_full_reference agent.resume=false
```

The root Python launcher forwards this option, including
multi-GPU runs. `scripts/rsl_rl/play.py` and `scripts/rsl_rl/eval_wbc.py` accept
the same flag; select the mode used for training. The contact evaluator and
`scripts/eval_force_motion_suite.py` restore it automatically from the run's
`params/env.yaml`, while still checking the other observation settings.
Omitting the flag keeps the default points layout; `--reference_mode points`
selects it explicitly.

The critic receives the same reference momentum block along with its
privileged inputs and all eight previous actions (ten if learned PD is enabled).
FORCE reward terms are shared across clips: completion, failure termination,
action change, foot-cap consistency, sole-point XYZ velocity and position,
COM tracking, and contact costs. Gain deviation is disabled with fixed PD.
The swing-cap term has weight **-0.1** and measured swing force **-0.5**;
reference-contact false-zero protection is restored at **-0.1**.
The reference-support capacity deficit has weight **-0.4** and uses the
controller's requested vertical force. There is no force-gap or
excess-capacity penalty.

All running terms use the same fixed rate, **2.5 points per simulated second**
before their individual weights. At 50 Hz, a newly executed, nonfailed frame
earns **0.05 alive points**, independent of clip length or sampled start phase:

```text
r_step = step_dt * force_reward_rate * (alive_new_frame + weighted_running_terms)
         - 0.05 * full_clip_alive_budget * failed
full_clip_alive_budget = clip_frame_count * step_dt * force_reward_rate
force_reward_rate = 2.5
```

`env.force_reward_rate` is saved in `params/env.yaml` and printed at startup.
The rate is constant across datasets; it is never calculated from loaded clip
lengths. A full 20-second
clip earns 50 alive points and a full 60-second clip earns 150, before costs.
Completion and success percentages still use the original clip/suffix lengths
for reporting. Sampling, episode boundaries, PPO discounting and advantage
normalization are unchanged. The fixed rate applies on the next training
launch; it does not modify an already running process or retrain a checkpoint.

`failure_termination` has weight **-0.05**, interpreted as **5% of the full
selected clip's potential alive reward**, charged once per failed attempt.
At the default rate the cost is `0.125 * clip_duration_seconds`: a 2.3-second
front kick costs 0.2875 points; a 29.3-second clip costs 3.6625 points.
The full clip duration is used even for an attempt sampled partway through it;
elapsed attempt time and other clips in the library do not change the charge.
It uses the failure termination flag (torso height/orientation or QP failure),
so normal clip completion and pure timeouts incur no cost. A failure on the
final reference frame still incurs the penalty. Clip duration is its frame
count times the control timestep, consistent with one executed frame per step.
Neither the running rewards nor failure cost is divided by clip length.
It logs `WBCForce/Reward/failure_termination_points_per_step`.
New launches load these defaults;
editing them does not alter an already running process.

FORCE reference contact heights subtract each NPZ's `constant_floor_lift_m`
before applying the 1–5 mm swing ramp. The same corrected heights drive the
extra nonzero-cap cost, false-zero penalty, support-deficit mask,
contact diagnostics, and requested-swing denominators for success. Missing
metadata defaults to zero. This correction changes contact labels only;
reference poses, tracking targets, and actual lift clearance above the physical
floor retain their existing meaning. Restart training to load the correction;
already-running processes and saved log values do not change.

The swing-cap cost, enabled with weight **-0.1**, encourages the policy
to remove unavailable support from the QP. With decoded corner cap `c_i` in
`[0, 1]` and the smooth reference swing weight `s_i` (1–5 mm), its cost is:

```text
L_swing = sum_i(0.75 * s_i * c_i + 0.25 * full_swing_i * (c_i > 0))
full_swing_i = (reference_corner_clearance_i >= 0.005 m)
```

The swing-cap formula sums over eight corners; reference-contact `false_zero`
has weight **-0.1**. Each exact-zero cap on a fully reference-grounded corner
costs 10% of frame progress, so zeroing all four grounded support corners costs
40%. The cost fades over the 1–5 mm reference clearance transition and is zero
at full reference swing. It penalizes exact zero only; the separate
`support_deficit` term below also penalizes insufficient positive capacity.
At full reference swing, each positive cap
costs **7.5% times its magnitude plus 2.5% of frame progress**. Reaching exact
zero removes that corner's entire cost. Thus four tiny positive swing caps
still cost about 10% of progress, while four zero caps cost nothing. Four caps
at one cost 40%. Reward weights alone do not imply equal contributions:
the swing-cap cost sums over corners. The fixed part makes exact zero matter even near the boundary.
The linear part makes small remaining capacity more expensive than the former
squared-cap cost. The nonzero part provides an additional reward improvement
when a corner reaches exactly zero and can no longer supply QP force. It applies
at full strength from 5 mm reference clearance, independent of actual lift
height. The 1–5 mm reference clearance transition and optional unloading lead-in
use only the gradual capacity term; lead-in remains disabled by default.
Stance corners have no swing cost. This changes reward supervision, not the
policy action mapping or QP contact masks.

Both cap-based contact penalties use reference clearance. The swing term
encourages zero capacity even when the actual foot remains loaded. It stays
enabled after actual liftoff to discourage reopening QP support during swing.
These formulas do not directly penalize measured load with zero capacity;
the separate physical-force term handles that. Contact-cap, physical-lift, and
tracking diagnostics continue to be collected by the progress term.

The separate **`swing_contact_force`** term penalizes measured physical load,
with weight **-0.5**, alongside the direct swing-cap cost:

```text
s_f = 1 if every reference sole corner on foot f clears 0.005 m, otherwise 0
Fbar_f = mean over this policy step's physics substeps of |measured ground Fz_f|
L_contact = sum_f(s_f * Fbar_f / nominal_robot_body_weight)
r_contact_per_step = -0.5 * step_dt * force_reward_rate * L_contact
```

Reference clearance removes the recorded export floor padding. A raised toe
with a grounded heel does not trigger whole-foot unloading. Ground-filtered
contact sensors keep exactly `decimation` samples and update every physics
step (currently ten samples over 20 ms); reward computation precedes reset.
Only this force reward uses the interval mean; existing lift-success reporting
retains its instantaneous force and clearance criteria.

The force loss is linear, with **no deadband, upper clamp, exponential or fixed
nonzero surcharge**. Its slope stays constant for small positive residual
loads and large impacts. For one requested swinging foot, 0.5 body weights of
measured load costs 25% of the frame's progress credit; 0.01 body weights costs
0.5%. A small or zero cap does not excuse measured load, and an unloaded foot
has zero cost even with positive caps. This term does not change QP contact
masks or guarantee exact-zero caps. PPO still learns from physical outcomes.
Tune `env.rewards.swing_contact_force.weight` and
`env.rewards.swing_contact_force.params.swing_clearance`. W&B records
`Reward/swing_contact_force_points_per_step` and
`Contact/{left,right}_swing_interval_normal_force_N`; the terminal also prints
these swing-conditioned interval loads. Training is needed to assess learning.

The **`support_deficit`** term, with weight **-0.4**, compares the QP's
requested vertical support with capacity on strictly reference-contact corners:

```text
contact_i = (reference_corner_clearance_i <= 0.001 m)
F_required = max(nominal_mg + desired_momentum_rate_z - known_external_Fz, 0)
F_capacity = sum_i(contact_i * decoded_cap_i * corner_force_max_i)
L_support = max(F_required - F_capacity, 0) / nominal_mg
r_support_per_step = -0.4 * step_dt * force_reward_rate * L_support
```

Apply this only when at least one reference corner meets the contact threshold;
reference flight is exempt. Heights subtract export floor padding, and the
threshold is a hard 1 mm cutoff, without a transition ramp. Raised toe corners
and swing feet contribute no capacity. Double support uses the combined
capacity, without prescribing an equal split between feet. Extra capacity
earns no bonus, and the linear deficit has no upper saturation.

The force request comes from the same pre-physics state and reference as the
executed QP, including momentum/COM feedback and enabled feedforward. It is
held through that policy interval, available with diagnostics off, and cleared
on reset. It uses the requested rate, not the smaller rate a constrained QP
achieves. Only external forces known to the controller are subtracted;
unobserved randomized disturbances remain handled by feedback.

For example, requesting 460 N with only 90 N of reference-contact capacity
incurs a 370 N deficit; increasing capacity to 460 N removes this cost. This
checks vertical capacity only: friction, torque limits, support placement, and
actual physical contact can still prevent tracking. Reference geometry remains
reward supervision and does not gate the QP or modify policy outputs.

Tune `env.rewards.support_deficit.weight` and
`env.rewards.support_deficit.params.contact_clearance` (metres). W&B logs
`Support/{reference_contact_percent,requested_force_N,reference_capacity_N,deficit_N,insufficient_percent}`
and `Reward/support_deficit_points_per_step`. Force and insufficiency statistics
are conditioned on reference contact; the terminal prints their rollout means.
This starting weight has not been validated by training and applies on the
next training launch; existing running processes do not acquire it.

The cap-change penalty weight is **-0.15**, increased from the December 9
policy's -0.10 to make abrupt changes 50% more costly. The broad147 launcher
sets the same weight explicitly. It uses the mean squared change in decoded corner caps:
a 0.5 change costs 25 times as much as a 0.1 change in the same corners.
The first action after reset is exempt. This discourages abrupt cap changes
without imposing a hard rate limit; learned smoothness requires rollout checks.
This applies on the next training launch; existing policies need further
training. The historical lift-ablation launcher pins -0.10 for reproducibility.

`foot_cap_consistency` has weight **-0.02**, reduced from -0.05, and encourages
the four decoded caps on each foot to stay close, including when all four are
positive. There is **no exact-zero activation gate**: reaching the first zero
does not switch on a new penalty. Appended posture gain outputs do not
participate. Reference foot tilt supplies a directional allowance:
the lower reference corner may have a larger cap than the higher corner, up to
a full cap difference at **2 cm** of corner-height separation. Equal-height
pairs still prefer equal caps, so toe/heel support does not excuse unrelated
side-to-side or diagonal differences. The allowance uses the reference only;
an unintended actual tilt cannot increase it. It fades to zero as the lowest
reference corner rises from 1 to 5 mm. The penalty is then **disabled per foot
when both its reference and actual lowest sole corners are strictly above
5 mm**. Otherwise, it is active regardless of the decoded cap values.
Actual clearance uses post-physics geometry above the physical floor;
only reference heights remove export padding. Contact force does not gate this
term; the separate measured-force penalty remains responsible for swing load.

For each of the six corner pairs on a foot, with corrected reference heights
`h` and decoded caps `c`, the cost is:

```text
support = 1 - smoothstep((min(h) - 0.001) / (0.005 - 0.001))
a_ij = support * clamp((h_j - h_i) / 0.02, -1, 1)
excess_ij = distance(c_i - c_j, interval[min(0, a_ij), max(0, a_ij)])
both_lifted = min(h_reference) > 0.005 and min(h_actual) > 0.005
active = not both_lifted
L_consistency = sum_feet(active * 1.5 * mean_six_pairs(excess_ij**2))
r_consistency_per_step = -0.02 * step_dt * force_reward_rate * L_consistency
```

The smoothstep input is clamped to `[0, 1]`. A flat-foot `[1, 0, 0, 1]`
pattern costs **2% of frame progress** for that foot; a `[0.1, 0, 0, 0.1]`
pattern costs 0.02%. The maximum is 4% when both feet have maximum splits.
Uniform caps at any level cost zero, so this term does not itself demand zero
swing caps or limit total capacity. It changes rewards only. Tune
`env.rewards.foot_cap_consistency.weight` and its `tilt_height_scale` and
`lift_clearance` parameters.
W&B logs `Reward/foot_cap_consistency_points_per_step` and each foot's
`Caps/{left,right}_consistency_cost`, `Caps/{left,right}_tilt_allowance_mean`,
`Caps/{left,right}_consistency_zero_cap_percent`, and
`Caps/{left,right}_consistency_disabled_percent` (both reference and actual lifted).
The zero-cap percentage is diagnostic only and does not gate the cost.
New training is needed to assess its effect on learned motion.

These three weights are balanced so lowering any one cap during **full
whole-foot reference swing** improves their combined immediate reward, holding
geometry and the previous action fixed. The capacity-cost slope is
`0.10 * 0.75 = 0.075`; the largest opposing consistency and cap-change slopes
sum to `0.02 * 1.5 + 0.15 * 2/8 = 0.0675`. Reaching exact zero additionally
saves 2.5% of frame progress. This property does not assert monotonic total
return: changing actions can change balance, physical forces and later tracking.
The 1–5 mm transition has weaker unloading pressure. Current weights are
measured force -0.5, sole position -0.4, grounded XY velocity -0.1, and COM -0.25;
controller PD defaults to fixed Kp 225 and Kd 30. Use the same training command without old reward overrides;
a new process loads these defaults.

During full reference swing the cost has slope 0.75 for positive caps and an
intentional 0.25 jump at zero. The existing action mapping gives zero a finite
range of raw policy actions. PPO learns from sampled rewards rather than
differentiating through this jump; the jump can still increase reward variance
near the boundary, so learned contact stability requires training validation.

`env.rewards.swing_force.params.capacity_exponent` defaults to `1.0` and
`env.rewards.swing_force.params.nonzero_fraction` to `0.25`.
The capacity term's coefficient is `1 - nonzero_fraction`. Setting the exponent
and nonzero fraction to `2.0` and `0.0`,
respectively, reproduces the previous squared swing-cap penalty. Logs separate
`Reward/swing_cap_capacity_points_per_step` and
`Reward/swing_cap_nonzero_points_per_step` and retain their existing summed
`Reward/swing_cap_points_per_step`. Improved zero-cap rates require training;
formula checks alone do not establish better tracking or contact selection.

The sole-point position cost compares each actual corner relative to the
actual whole-body COM against its reference corner relative to the reference
COM, with both expressed in world axes. FORCE uses a normalized Huber
cost for each corner's XYZ distance, then averages over the eight corners:

```text
H(r) = 0.5*r^2 if r <= 1, otherwise r - 0.5
L_sole = mean_i(H(||p_i - p_ref_i|| / 0.05))
```

Its weight is **-0.4**. Each corner has a 5 cm transition;
larger errors retain a linear cost. A 5 cm error at all four corners of one foot,
with the other foot correct, costs 10% of frame progress credit. At 20 cm, that
one-foot error costs 70%. Logged position
RMS and summed squared errors keep their existing meaning.

The COM cost tracks world-space position, linear velocity and equivalent locked
angular velocity. Position uses Huber with relative weight **0.5**; linear
and angular velocity retain their exponential costs:

```text
r_p = ||com - com_ref|| / 0.05
E_v = ||velocity - velocity_ref||^2 / 0.2^2
E_omega = ||angular_velocity - angular_velocity_ref||^2 / 0.5^2
L_COM = (0.5*H(r_p) + (1 - exp(-E_v)) + (1 - exp(-E_omega))) / 3
```

Its global weight remains **-0.25**, preserving the velocity contributions. The
`Tracking/com_{position,linear_velocity,angular_velocity}_penalty` metrics log
the three unweighted component costs separately.

With velocity errors zero, 5 cm and 10 cm COM position errors cost 2.08% and
6.25% of frame progress, respectively. The current reward weights have not
been validated by training.
Both position terms are Huber-only: there is no exponential implementation,
fallback, or loss-mode selector. Normal single- and multi-GPU FORCE launchers
use Huber without an extra flag or special script. Remove obsolete
`penalty_type` overrides from launch commands or copied configurations; they
are rejected. Startup prints `position_loss=huber`, weights and params for
both terms, and the effective configuration is saved in `params/env.yaml`.
Editing the code does not alter an already running process. Resuming a
checkpoint uses the new launch's reward configuration.

Huber has no saturation ceiling, so its saturation metric reports zero.
The `*_beyond_exponential_range_percent`
metrics retain the large-error diagnostic, and `*_huber_linear_percent` reports
the fraction above the Huber transition. These historical diagnostic names
do not select a different loss. CPU tests cover both reward terms, configured
weights, and the unbounded cost beyond the transition; improved trained
behavior still requires a new training run.

`grounded_corner_velocity` tracks reference-grounded sole corners' world XY
velocities, with weight **-0.1** and error scale **v0 = 0.2 m/s**:

```text
corner_velocity = foot_link_linear_velocity + cross(foot_angular_velocity, rotated_corner_offset)
contact_weight_i = 1 - swing_weight_i
corner_cost_i = min(||v_i_xy - v_ref_i_xy||^2 / v0^2, 1)
L_velocity = sum_i(contact_weight_i * corner_cost_i) / max(sum_i(contact_weight_i), 1)
```

The reference supplies the velocity target directly, so intended sliding and
foot rotation remain valid. Each corner has full contact weight at or below
1 mm reference clearance, fading smoothly to zero at 5 mm after removing export
floor padding. Reference swing and vertical velocity are exempt. Actual contact
forces, actual clearance and policy caps never gate this cost. The normalized
cost is bounded by one, so its penalty is at most 10% of alive reward per step.
Velocities use world axes and world linear velocities. Adjust
`env.rewards.grounded_corner_velocity.params.velocity_error_scale` and
`env.rewards.grounded_corner_velocity.weight`. W&B logs
`Tracking/grounded_corner_tangential_velocity_rmse_m_s`,
`Tracking/grounded_corner_velocity_clipped_percent`, and
`Reward/grounded_corner_velocity_points_per_step`.
The all-phase XYZ Huber class remains available for archived configurations but
is absent from the current defaults; remove old `sole_point_velocity` overrides.

All running costs use the shared `step_dt * force_reward_rate` scale, independent
of clip length. Percentage diagnostics remain normalized for reporting only.
These changes apply to future training; existing checkpoints retain their
learned behavior until trained with the revised rewards.

FORCE v0 and v1 disable the inherited fixed-duration termination:
training attempts end at their selected clip's boundary or on a torso/QP
failure. Long clips can therefore finish from frame zero without an
`env.episode_length_s` override. This change applies to future training;
previous runs with the 10-second timeout truncated clips longer than 500 frames.
Clip completion still uses the framework's `time_out=True` flag for PPO
bootstrapping; that flag marks a successful reference boundary, not a time limit.

#### FORCE QP objectives

Current FORCE uses momentum-rate tracking, joint-posture acceleration
tracking, pelvis-orientation tracking, optional Cartesian sole-point XYZ
tracking, acceleration regularization, and force-coefficient regularization.
The point-task weights default to swing/support **0/0**, with torque smoothing **0**. The momentum target retains linear/angular
momentum-error gains 10/15 and adds relative COM feedback with gain 40:

```text
s = argmin_foot ||reference_foot_linear_velocity||  # 3D speed, ties choose left
linear_rate = 10 * (linear_momentum_ref - linear_momentum)
            + mass * 40 * ((com_ref - foot_ref[s]) - (com - foot[s]))
angular_rate = 15 * (angular_momentum_ref - angular_momentum)
```

Both COM offsets use the same selected foot and world-aligned axes. There is
no anchor smoothing or contact gate. `com_position_gain=0` disables global
COM-position feedback; `relative_com_position_gain=40` sets the relative term.
The restored pelvis objective uses weight **5** and orientation/angular-velocity
gains **60/12**. It is a separate acceleration objective, not an extra tilt term
in the desired angular momentum rate. This adds orientation tracking to the
four-objective manuscript formulation. IMU orientation/gyro can supply the
pelvis inputs; relative COM geometry can be reconstructed from joint kinematics
and orientation without global translation. Momentum still needs a velocity
estimate. Learned force caps and the existing contact constraints are retained.
PPO COM/sole rewards are separate and retain their configured values.

The change applies to new launches; an already running process keeps its loaded
controller. Resuming an old policy under these defaults changes its controller
and is a new training condition. For reproducible checkpoint evaluation,
`scripts/rsl_rl/eval_force_contacts.py` restores saved global/relative COM gains
and pelvis weight; checkpoints without a relative COM field use zero. Generic
`play.py` uses launch defaults, so replaying an older FORCE policy requires all
of its saved controller settings. For older runs with global COM gain 40 and
pelvis weight 5, include `env.actions.wbc_force.controller.com_position_gain=40.0`,
`env.actions.wbc_force.controller.relative_com_position_gain=0.0`, and
`env.actions.wbc_force.controller.pelvis_weight=5.0`. Policy observations still
include root position; these QP changes do not make the entire deployed policy
independent of position estimates.

#### FORCE policy tracking gains

FORCE v0 and v1 default to **8 policy outputs**, one per sole corner,
with **fixed posture Kp 225 and Kd 30**. The gain-deviation reward weight is **0**.
These are WBC posture acceleration-target gains; actuator stiffness and damping
remain zero.

For Gaussian v0, setting `env.actions.wbc_force.controller.learned_posture_gains=true` explicitly
adds two posture-tracking actions, `u_kp, u_kd`, for **10 outputs**. Each gain is
shared across all joints and updates at the policy/QP frequency:

```text
Kp = 225 * (1 + 0.5 * tanh(u_kp))   # range 112.5–337.5
Kd =  30 * (1 + 0.5 * tanh(u_kd))   # range 15–45
qdd_target = Kp * (q_ref - q) + Kd * (qd_ref - qd)
```

Zero gain actions recover the configured defaults exactly. These are the WBC
posture acceleration-target gains; actuator stiffness and damping remain zero.
The defaults come from `posture_position_gain` and `posture_velocity_gain`, and
`env.actions.wbc_force.controller.posture_gain_relative_range` sets the fractional
range (default `0.5`, strictly between zero and one).

The optional `tracking_gain_deviation` term penalizes
`mean(((Kp/Kp_default)-1)^2, ((Kd/Kd_default)-1)^2)`, with the shared fixed reward rate.
Its default weight stays zero even when learned gains are explicitly enabled;
set `env.rewards.tracking_gain_deviation.weight` separately to regularize them.
For example, weight -0.02 charges 0.0125 points per second at 50% deviation.
Diagnostics and ONNX metadata include the decoded gains or their mapping.

Switching between fixed and learned gains changes the actor output and critic
previous-action dimensions by two; use a fresh policy when changing this
interface. Existing eight-output fixed-PD checkpoints retain their dimensions.
Legacy FORCE, ACC, AUTHORITY and the manual crawl controller keep their
existing interfaces. To replay a ten-output checkpoint with `eval_wbc.py` or
`play.py`, append `env.actions.wbc_force.controller.learned_posture_gains=true`.
`eval_force_contacts.py` restores this setting from the saved run automatically,
including the fixed-gain setting for runs created before this option existed.
Manual corner caps use zero gain actions and therefore the default PD gains.

#### Default FORCE domain randomization

`Tracking-WBC-FORCE-T1-v0` and `Tracking-WBC-FORCE-T1-v1` enable domain randomization by default. The
settings are in
[`domain_randomization.py`](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/t1_wbc_force2/domain_randomization.py).
Actuator PD gains stay zero. The corresponding `Eval-v0` and `Eval-v1` tasks use nominal physics.
Use the task selection to enable DR: changing only the action's
`domain_randomization` field does not configure the physics, noise and delays.

| Quantity | Default variation |
| --- | --- |
| Static/dynamic contact friction | 0.30–0.99; dynamic never exceeds static |
| Contact restitution | Robot samples 0–0.5; like the flat baseline, multiplication with the zero-restitution floor gives zero effective bounce |
| Body mass / inertia | Mass ±3%; inertia tensor scaled ±5%, independently per body/environment |
| Trunk center of mass | XYZ ±10 mm; QP keeps the nominal model COM |
| Initial root pose | XY ±10 mm, Z ±2 mm; roll/pitch ±0.02 rad, yaw ±0.04 rad |
| Initial root velocity | XY ±0.1 m/s, Z ±0.04 m/s; roll/pitch ±0.1 rad/s, yaw ±0.15 rad/s |
| Initial joint position | ±0.02 rad, clipped to joint limits |
| Shared actor/QP joint measurement noise | Position ±0.005 rad; velocity ±0.05 rad/s |
| Shared actor/QP root measurement noise | Position ±2 mm; orientation up to 0.005 rad; linear/angular velocity ±0.02 m/s or rad/s |
| Actuation delay | 0–2 physics steps (0–4 ms), sampled per actuator group/environment at reset |
| Velocity pushes | XY ±0.1 m/s and yaw ±0.1 rad/s, every 4–8 s |
| External wrench pulses | ±5 N and ±0.5 Nm per trunk-local axis for 0.1 s, every 6–10 s |
| Joint static friction / armature | Coefficient 0–0.005; armature 0–0.0005 kg·m² |

Friction follows the local `Tracking-Flat-T1-v0` baseline. COM and reset ranges
are smaller: hardware initialization is expected to bring the robot close to
the reference pose and velocity before handing over control. These bounds are
starting values, not measured initialization accuracy. Velocity pushes and
external wrench pulses retain their mild settings. Actuator PD stays zero;
mass/inertia, friction/armature and delay variations remain.

Physical parameters are sampled at startup; reset perturbations and delays are
resampled each episode. The actor and QP share one noisy 59-value joint/root
reading per policy step, before actor history stacking. QP dynamics, Jacobians,
COM, momentum and feedback are all recomputed from this same estimate. The
sample is held between policy updates; partial resets discard only the affected
environments' cached readings. References, critic observations, tracking-reward
measurements and evaluation truth stay clean. Orientation noise preserves unit
quaternions; noisy velocities are sampled directly, not differentiated from
noisy positions. This is bounded uniform noise at 50 Hz, with no accumulating
bias or drift model. The moderate bounds are engineering starting values, not
hardware-calibrated sensor specifications or evidence of successful transfer.

Control the shared sensor model with `env.actions.wbc_force.state_noise.enabled`
and its `joint_position`, `joint_velocity`, `root_position`, `orientation`,
`linear_velocity` and `angular_velocity` bounds. DR training enables it;
default evaluations disable it. The QP retains nominal
COM, masses, inertias and friction 0.6, including on lower-friction randomized
ground. The simulator's trunk COM offset is fixed in the trunk frame across
episodes and is not supplied to the QP. This trains tolerance to a small
physical/model mismatch while using the default inertial model on hardware.
Startup validation always uses clean simulator data to check the nominal asset,
sampled parameters and kinematic frames. Solver tolerances are unchanged.

For an evaluation with nominal physics and the shared moderate sensor model,
pass `--state_noise moderate` to `scripts/rsl_rl/eval_force_contacts.py` or
`scripts/eval_force_motion_suite.py`. The default is `--state_noise none`.
Results record the sensor configuration plus true and controller q/v. Existing
eight- and ten-output checkpoints keep their input dimensions; the evaluation
script accepts the known same-layout sensor-reader migration and checks other
observation fields. Noise robustness must be measured on a held-out evaluation;
an unchanged checkpoint has not been trained with the new QP sensor noise.

From the repository root with `hybridmimic` active and W&B logged in:

```bash
CUDA_VISIBLE_DEVICES=7 WANDB_MODE=online python -u scripts/rsl_rl/train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_list \
  --device cuda:0 --num_envs 1024 --max_iterations 30000 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force --seed 42 \
  agent.resume=false
```

Checkpoints go to `logs/rsl_rl/force/`. W&B receives sampled parameter
ranges and disturbance counts under `DomainRandomization/*`; the full settings
are saved in each run's `params/env.yaml`. Hydra overrides can adjust individual
fields, for example
`env.events.model_parameters.params.mass_scale_range=[0.98,1.02]` or
`env.actions.wbc_force.state_noise.joint_position=0.003`.

The contact evaluation suite defaults to FORCE and
`retargeted_motion/training_list`. It selects `logs/rsl_rl/force/` and evaluates
nominal physics without sensor noise or disturbances by default. Add
`--state_noise moderate` to test shared actor/QP sensor noise with nominal physics;
the report metadata records this scope. `Tracking-WBC-FORCE-T1-Eval-v0` and
`Tracking-WBC-FORCE-T1-Eval-v1` also use nominal evaluation physics. These are baseline evaluations, not
randomized robustness sweeps.

The default selection for requests to run the **16-motion evaluation** is now
`retargeted_motion/evaluation_hard16` (`force_hard16_v1`). It contains six trained
clips that failed to complete, eight trained clips that completed with severe
horizontal drift, and two held-out failures (quick advance and crouch-to-ready).
The selection is based on the November 27 fixed-PD momentum checkpoint; its
metrics are preserved in `baseline_results.json` alongside the motion manifest.
Keep the selection fixed when comparing later checkpoints and report trained
and held-out results separately, with completion and tracking error distinguished.
This is a failure-focused regression suite, not a representative success rate.
With `hybridmimic` active and the writable cache paths configured above:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_force_motion_suite.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motions retargeted_motion/evaluation_hard16 \
  --output outputs/force_hard16_new_model --device cuda:0
```

This selects the latest active FORCE checkpoint. Use `--checkpoint` to select
another checkpoint explicitly, and choose a fresh output directory for each run.

The sway reference does not enforce a positive action floor or prescribe cap
variation; it supplies no manual action labels. ONNX exports include clip
boundaries in `motion_clips_json`; their `time_step` input uses the global
reference index. Evaluate a trained policy with one of the individual NPZs.

The source references and archived labels are preserved in
`retargeted_motion/labeled_force/`:

```text
motions/       Source copies of the nine two-foot reference NPZs
labels/        Original manual labels and normalized annotations, archived only
separate/      Crawl assets and the G18 reference with missing labels
manifest.json  Source paths, hashes, frame counts, and historical validation notes
```

The nine archived clips are walking, wide tilted sway, standing, narrow sway, sliding,
sole rotation, toe rotation, turning, and the G3 front kick: **4,037 frames at
50 Hz**. Keep the current height-based non-contact penalty; this run does not
read manual labels as actor inputs, QP masks, action targets, or reward weights.
The labels are preserved for inspection. Historical labeled trials used
different controller settings and do not establish current performance; the
G3 label table includes an unvalidated tail after its 52-step executed prefix.
Crawl stays separate because it uses an eight-region controller. G18 stays
outside the training collection because its original label tables were deleted.

With the `hybridmimic` environment active and W&B authenticated, launch a fresh
run with W&B logging to the `hybrid_mimic` project:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_list \
  --num_envs 1024 --max_iterations 30000 --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force agent.resume=false \
  env.force_sampling.enabled=false env.rewards.action_change.weight=-0.15
```

This command reads `retargeted_motion/training_list/` and sets
**1,024 environments, 30,000 PPO updates**, checkpoint saving
every 500 updates, W&B logging to `hybrid_mimic`, run name
`force`, and `agent.resume=false`. It enables full domain randomization and ends
episodes at the clip boundary or failure, without a fixed-duration timeout.
Edit the explicit arguments to change these settings. The source archive can be recreated where all
original local source files are available:

```bash
python scripts/assemble_labeled_force_library.py
```

The assembler checks source hashes and motion/label alignment and refuses to
overwrite differing existing files. It rebuilds the source archive; the active
training selection remains the NPZ files in `retargeted_motion/training_list/`.

#### Historical FORCE configuration and validation

The following describes the archived eight-output controller, now selected with
`Tracking-WBC-FORCE-LEGACY-T1-v0`. It is not the default FORCE configuration above.
It uses the same PPO settings as WBC-ACC, with **590 actor inputs**:
five reference frames at offsets `[0, 1, 3, 5, 10]` (295 values), followed by
five actual-state frames at offsets `[-4, -3, -2, -1, 0]` (295 values).
Actual history is stored oldest first and sampled at the 50 Hz policy rate,
covering the last 80 ms through the current state. Each frame has
23 joint positions, 23 joint velocities, root position (3), root WXYZ
quaternion (4), and root world linear/angular velocities (3 each). Per-link
poses and velocities are derived by the robot model rather than repeated in
the input. Actual root positions have the environment origin removed to match
the reference coordinates. On reset, missing history repeats the first state
of the new episode, independently for each environment. The critic receives
both windows plus its existing privileged inputs, for **867 total values**.
FORCE rewards executed motion completion (100 points for a full clip),
minus penalties for nonzero caps during reference swing, decoded-action changes,
exact-zero caps during reference contact, unused force capacity, and joint-position
tracking error. Penalty weight magnitudes are 0.125, 0.5, 0.1, 0.08, and 0.5,
with all six terms normalized by clip length. The nonzero swing-cap and false-zero
penalties are summed across the eight corners; the other reductions are unchanged.
Their weights drop from 0.5 to 0.125 and from 0.4 to 0.1, respectively, giving
twice their previous weighted mean penalties. Sum weights of 0.0625 and 0.05
would exactly preserve the previous costs; the sum itself does not change the
relative importance of left and right errors.
The joint penalty is
`1 - exp(-mean((q_actual - q_reference)^2) / 0.2^2)`, using radians and the
prepared reference in simulator joint order. It costs at most 50 points per
full clip; a persistent 0.1-radian joint RMS error costs about 11.06 points.
The false-zero penalty evaluates reference contact independently at each sole
corner, preserving toe, heel, and partial-foot contact. The cap-gap
penalty squares the positive difference between cap and QP-used normal force,
normalized by each foot's configured force maximum. Contact-orientation rewards
are removed. Reference geometry supplies reward supervision only;
it does not constrain the runtime QP. Training ends at the final reference
frame; random phase starts receive no credit for the skipped prefix. See the
[reward definition](docs/wbc_force_controller.md#learning).
AUTHORITY retains its alive-only reward. FORCE keeps coarse torso-height,
torso-tilt and QP-failure guards; hand/foot tracking error alone no longer ends
an episode. Checkpoints go to `logs/rsl_rl/t1_wbc_force/`. Train a fresh policy:
the eight-output corner policy cannot load two-output FORCE or fourteen-output WBC-ACC checkpoints.
Earlier FORCE checkpoints with 236 or 1,432 actor inputs are also incompatible
with this layout; keep `agent.resume=false` for a fresh run.

The five-step walk uses the standard `train.py` entry point, PPO algorithm,
network, and six-term FORCE reward. FORCE training and crawl replay read
the same controller gains and objective weights. Training starts from a random
policy and requires no manual labels or files from `eval_data/`.

The reference-plus-history input and shared defaults were checked on an RTX
4060 Laptop GPU on October 25, 2026. A 256-environment/two-iteration PPO run completed 12,288
transitions, updated both networks, and saved finite checkpoints with zero QP
failures and no nonfinite logged metrics. The run is
`logs/rsl_rl/t1_wbc_force/2026-10-25_21-37-33_force_state_history_check/`;
its audit is `outputs/diagnostics/force/2026-10-25_state_history/validation.json`.
A separate live check verified history ordering, policy-rate sampling,
automatic and selective resets, and reads that do not advance history.
The earlier shared-gain audit verified that training and crawl configurations
match in all 19 gain, weight and damping fields:
`outputs/diagnostics/force/2026-10-25_shared_gains/unified_defaults_validation.json`.
This verifies training execution; learned full-motion tracking still requires
training and deterministic evaluation.

For a short startup check, append `--num_envs 32 --max_iterations 2` to the
server command above.

| Setting | Default server training value |
| --- | --- |
| Reference | `retargeted_motion/training_list/` (68 clips, 23,210 frames) |
| Environments / iterations | 1,024 / 30,000 |
| Rollout / PPO minibatch | 24 steps per environment; 24,576 transitions per rollout; 6,144 per minibatch |
| PPO epochs / minibatches | 5 / 4 |
| Actor and critic hidden layers | 1,024 → 512 → 256 → 256, ELU; observation normalization enabled |
| Actor / critic inputs | 590 / 867; five reference frames + five actual-state frames, plus privileged inputs for the critic |
| Policy outputs | Eight independent normal-force caps: four sole corners per foot |
| Initial learning rate / schedule | 0.001 / adaptive KL, target 0.01 |
| Discount / GAE lambda / PPO clip | 0.99 / 0.95 / 0.2 |
| Entropy / value loss / gradient norm limit | 0.005 / 1.0 / 1.0 |
| Action standard deviation | Fixed at 1.0; not learned |
| Physics / policy and QP rate | 500 Hz / 50 Hz |
| Per-corner force maximum / friction | One body weight, 310.13685 N / 0.6; no additional foot-total cap |
| Contact patch height tolerance | Unused for two-foot FORCE force availability |
| Posture position gain / velocity gain / weight | 1600.0 / 40.0 / 0.1 |
| Linear / angular momentum weights | `[1, 1, 1]` / `[10, 10, 10]` |
| Reward weights: completion / swing cap / cap change / false zero / force cap gap / joint tracking | 1.0 / −0.125 (sum) / −0.5 / −0.1 (sum) / −0.08 / −0.5 |
| Maximum full-clip false-zero / force-cap-gap / joint-tracking cost | 80 / 8 / 50 points |
| Joint-tracking error scale | 0.2 rad |
| Checkpoint interval / logging | Every 500 iterations and at completion / W&B |

Checkpoints and events are written under `logs/rsl_rl/t1_wbc_force/`.
FORCE now reports `WBCForce/FullMotion/*` separately from sampled-suffix
completion, with per-foot swing zero-cap coverage, hold duration, liftoff
timing, measured swing load, and cap changes. Twenty percent of resets start
at frame zero so short adaptive suffixes cannot be mistaken for full-motion
performance. Tune the penalties with `env.rewards.false_zero.weight`,
`env.rewards.force_cap_gap.weight`, `env.rewards.action_change.weight`,
`env.rewards.joint_tracking.weight`, and `env.rewards.joint_tracking.params.error_scale`.
The summed swing-cap and false-zero penalties require training or fine-tuning before
they affect a policy; these new reward settings have not been validated by a training run. Tracking commands
still come from the QP. See the
[contact-learning metrics](docs/wbc_force_controller.md#contact-learning-logs)
for units and the optional unloading lead-in.
Evaluate deterministic outputs across the motion separately from exploration
noise; completion alone does not establish that all five foot lifts were tracked.

#### Shared FORCE defaults: measured scope

One FORCE configuration supplies gains and weights for every motion, including
crawl. There are no motion-specific gain defaults:

| Controller setting | Shared value |
| --- | --- |
| Posture Kp / Kd / weight | 1600 / 40 / 0.1 |
| CoM position gain | 40 |
| Linear / angular momentum gains | 10 / 15 |
| Momentum weights (linear xyz, angular xyz) | `[1, 1, 1, 10, 10, 10]` |
| Pelvis Kp / Kd / weight | 60 / 12 / 5 |
| Force / acceleration regularization weights | 0.00001 / 0.00001 |
| Cartesian foot-tracking weight | 0 (disabled) |

The source is `T1WBCForceControllerCfg`, including its inherited common fields;
the crawl runner reads that same configuration instead of overriding balance
gains. Physical contact layouts, force ceilings and friction remain explicit.

A historical comparison covered the nine retained manual FORCE cases, with
geometry gating in the two-foot controller. Its completion and tracking metrics
require new ungated replays before being attributed to current two-foot FORCE.
Initial GPU comparisons on sway, sliding and walking tested each motion's original
settings, 200/28.28/3, 400/40/1, and 1600/40/0.1; targeted follow-ups checked
momentum weights and Kd 80 on walking and turning. A follow-up crawl replay
also replaced its former CoM gains 160/25 and vertical momentum weight 10 with
the shared 40/10 and weight 1.

The shared settings completed **eight of nine motions** with zero QP failures.
The two-foot comparisons used the former limb-height tracking cutoff; the
crawl row reflects the follow-up with all shared gains and weights:

| Manual case | Device | Completed frames |
| --- | --- | --- |
| Standing | GPU | 500 / 500 |
| Standing sway | GPU | 500 / 500 |
| Wide standing sway | GPU | 500 / 500 |
| Left-foot slide | GPU | 500 / 500 |
| Left-foot rotation | GPU | 500 / 500 |
| Left-toe rotation | GPU | 500 / 500 |
| Walk in place | GPU | 261 / 261, including a fresh-process repeat |
| Crawl forward | CPU | 599 / 599 |
| Turn right | GPU | **320 / 661 with the former limb cutoff; falls when continued** |

Each replay kept its original reference, manual force fractions, force maxima,
friction and contact tolerances. Crawling retains its eight-contact layout but
uses the same gains and objective weights as the two-foot cases. Historical
artifacts were preserved.
The unified crawl completed all 2,396 QP updates with measured ground support
at every recorded update and zero resets or QP failures. Maximum torso-height
error was 1.88 cm. Its validation is
`outputs/diagnostics/force/2026-10-25_shared_gains/crawl_unified/validation.json`.

On walking, the former 200/28.28/3 profile stopped at frame 211. Over that same
211-frame prefix, left/right foot RMS error improved from 52.0/50.2 mm to
18.5/22.7 mm. The selected preset completed all five lifts in the fresh replay,
but still reached torque limits on 83 of 261 steps. Sliding retained 0.414 mm
left-foot RMS error, versus 1.505 mm for the 200/28.28/3 candidate.

Keep this preset as the training baseline: balanced, feasible motion is the
priority, and precise limb tracking is diagnostic rather than an acceptance
requirement. This is a tested common starting point, not a claim of a global
optimum or exact imitation of every reference.

The right-turn exception is an actual balance problem with the frozen manual
force schedule. Removing only the limb cutoff reaches 327/661 frames before
the torso-height guard trips. A diagnostic replay with both torso guards also
disabled confirms a fall: torso height drops below 0.20 m at frame 331
(6.62 s), torso/head contact appears at frame 337, and the robot does not
recover before the clip ends. The QP remains feasible throughout, so zero
solver failures alone cannot establish balance. The baseline remains selected
for contact-policy training, but the full turn is not yet validated as balanced.
These manual replays do not establish what a learned policy can achieve.

Full comparisons, frozen inputs and traces are in
`outputs/diagnostics/force/2026-10-25_shared_gains/summary.json`. Instrumented simulator cleanup
stalled in initial runs after results were saved; later isolated benchmarks
exited after closing all result files. The standard PPO check exited normally.
The follow-up balance audit is
`outputs/diagnostics/force/2026-10-25_shared_gains/balance_audit.json`.
The values above are now the FORCE defaults; historical replay files retain
their original profiles. FORCE training, scheduled manual
replay and toy-standing replay now omit the limb-height cutoff while retaining
their torso and QP guards.

### Train the flat BeyondMimic baseline

The default baseline is the original `Tracking-Flat-T1-v0` task. It learns
joint-position actions using the robot's actuator PD gains; it has no learned
Kp/Kd outputs. The WBC posture gains do not configure this task.

Train the left side-step from the repository root:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
export CUDA_VISIBLE_DEVICES=0
wandb login  # Once per account setup; an existing WANDB_API_KEY also works.

python scripts/rsl_rl/train.py \
  --task Tracking-Flat-T1-v0 \
  --motion_file retargeted_motion/training_list/20_side_step_left.npz \
  --num_envs 1024 \
  --device cuda:0 \
  --headless \
  --logger wandb \
  --log_project_name hybrid_mimic \
  --run_name flat_side_step_left \
  agent.resume=false
```

This runs 30,000 iterations. For the right side-step, use
`retargeted_motion/training_list/21_side_step_right.npz` and run name
`flat_side_step_right`.

For multiple motions in one flat policy, use
`--motion_dir retargeted_motion/training_failure14 --run_name flat_failure14`
instead of the single motion file and run name above. The full
`retargeted_motion/training_list` folder is also supported. Each reset selects
a clip with equal probability, then samples a phase adaptively within that
clip. Set `--start_from_beginning_probability 0.2` to start 20% of attempts at
the selected clip's first frame; the flat default remains 0.0.

Flat training uses the original baseline reset, tracking, rewards, and PPO
implementation. Its motion command adds clip selection and resampling at each
clip boundary. Single-clip runs retain the original sampling and advancement.
The multi-clip boundary handling is specific to flat training and does not
change FORCE's reference advancement. Multi-motion support does not establish
the same throughput or learning speed as a single-motion run.

For a short pipeline check, use
`--num_envs 64 --max_iterations 20 --run_name pd_pipeline_check` instead.
Check that PPO iterations complete with finite losses and checkpoints are saved
under `logs/rsl_rl/t1_flat/`.

Training stage profiling is disabled by default. Add `--profile_env_steps 24`
to enable it. After 24 warmup steps and 24 baseline steps, it measures
24 steps by stage, prints `[PROFILE]` timings, and saves `performance_profile.json`
in the run directory. It then removes the instrumentation automatically.
Use a different positive value to change the number of baseline and profiled
steps, or `--profile_env_steps 0` to disable profiling explicitly.
The report includes the actual GPU, motion count, physics settings, rendering
flags, and loaded environment/motion source paths. Stage timing synchronizes
CUDA and temporarily affects throughput; compare the uninstrumented baseline
window separately. These timers cover environment steps, excluding policy
inference and PPO updates.

## Record the reference motion

Replay the converted training NPZ directly on T1 and record one full motion
cycle, without a policy or physics stepping:

```bash
conda activate hybridmimic
python scripts/replay_npz.py \
  --motion_file retargeted_motion/g18_push_kick_right_t1_training.npz \
  --headless --video \
  --output_file eval_data/g18_reference.mp4
```

The recording starts at frame zero, uses the NPZ's FPS, and exits after the
last frame. Add `--video_length 500` to cap the recording at 500 frames.
Omit `--headless --video` for looping interactive playback. The existing
`--registry_name ENTITY/PROJECT/ARTIFACT:latest` input remains available as an
alternative to `--motion_file`. Use the converted `_training.npz`, which has
full-body transforms and velocities; raw retargeted files need conversion first.

All nine current FORCE cases are linked in the
[FORCE video gallery](eval_data/force/videos.html), with the reference on the
left and actual physics on the right. The six toy comparisons use the original
recordings; walk-in-place retains its 0.5x playback. Crawl and turn-right use
their existing comparisons. The presentation change does not alter simulations.

The ACCAD E1 **Turn around right** case is in
`eval_data/reference_e1_turn_right/short_reanchor/`. Its single current FORCE
result is the [complete CPU video](eval_data/reference_e1_turn_right/short_reanchor/force/video.mp4):
661 frames / 13.22 seconds, one left-foot step, a stationary ending, zero resets
and zero QP failures. Independent CPU replays match poses, torques and forces
exactly. Static, dynamic and QP friction are all **0.3**.

The editable decoded NN weights are in `configs/turn_reanchor_manual_outputs.json`;
`scripts/turn_reanchor_manual_outputs.py` exports the standard planned table.
Smooth unloading phases are retained. The left output stays exactly zero through
frame 480, restores gradually to an 85 N ceiling over frames 481–490, then returns
to the 800 N stance ceiling over frames 500–540. Every unavailable foot has zero
weight in the recorded replay. Runtime manual-output replacement has been removed
from the evaluator. The reference, QP formulation and controller gains are unchanged.

This is a stable preliminary result, with remaining tracking limits: peak root
error 6.73 cm, touchdown 0.82 s late, and final sole corner height 6.09 mm. Strict
tracking does not fully pass. `force/validation.json`, `force/verification.json`
and `force/short_reanchor_audit.json` report these separately. The current input,
video, diagnostics and replay command are together in `force/`; no partial-video
or alternate-method folder remains. The selected trial, final independent replay,
inputs and rendered video remain under `outputs/motion_preparation/2026-10-23_turn_reanchor/`;
superseded trials and backups were removed during output cleanup.

The ACCAD Female1 A11 **forward crawl** case is
`eval_data/reference_crawl_forward/`, with shared `reference.npz` and
`reference.mp4` and the [eight-channel FORCE results](docs/crawl_force_qp.md)
in `force/`. Its canonical reference copy is
`retargeted_motion/a11_crawl_forward_female1_t1.npz`.

The 599-frame reference was smoothed and projected back onto joint and floor
constraints. Joint jerk RMS fell 65%; root changes are at most 6.1 mm and
2.51 degrees. Timing stays unchanged. All frames pass independent geometric
checks and necessary acceleration/force/torque feasibility checks at friction
0.2. The stricter dissipative-friction check passes 580/599 frames, so this is
still a preliminary reference. Both hands and knees remain geometrically
grounded; source hand recovery lifts have not been restored.

Contact annotation version 3 checks every visible mesh vertex across 16 body
regions. The smoothed reference has six regions touching somewhere: both hands,
both knees, left forearm and right foot. The controller retains eight NN slots,
including right forearm and left upper arm, with manually tuned outputs.
Those outputs directly set normal-force ceilings; no second reference-label
mask is applied. Actual geometry removes unavailable support.

The corrected manual-weight table completes all **599 frames / 19.992 seconds**
on CPU, with **zero QP failures** and no positive output at an unavailable
contact in the recorded rollout. It travels 1.204 m; peak root error is
0.382 m and peak joint RMSE is 4.00 degrees. This remains a
preliminary result under the 0.5 m root-error cutoff.

The fixed input has 2,396 samples at 119.85 Hz for 599 reference frames.
Decoded weights taper through short quintic ramps (two QP intervals,
16.7 ms) into exact-zero OFF plateaus, then restore. Both knees remain
geometrically available throughout. No runtime manual-output override is used.
Reference, pose gains and static/dynamic/QP friction **0.2** remain unchanged.

Height overshoot is 4.12 mm and peak downward speed is
0.093 m/s. The hand-force peak is 309 N at every physics
step (141 N at QP sampling). A brief incidental head touch peaks at
3.64 N; incidental arm/right-foot contacts remain. All 2,396 runtime QPs satisfy
the force/torque constraints and decoded OFF forces are exactly zero.

This revised table has one completed physical validation; the previous
table's exact-repeat evidence is historical. `force/manual_weight_fix.json`
and `force/verification.json` record the current scope and comparison.

`force/` contains full planned/executed labels, diagnostics, validation, plots,
`video.mp4`, `preview.gif`, and the exact replay command. `case.json` and
`reproduction.json` describe the case and its provenance. Selected solver audits,
comparison summaries and the soft-landing replay remain outside `eval_data`, in
`outputs/motion_preparation/crawl/2026-10-23_smoothing/` and `outputs/motion_preparation/crawl/2026-10-23_soft_landing/`.
Superseded tuning trials and case backups were removed; the
[output index](outputs/index.html) lists retained evidence.
See the [diagnosis and limitations](docs/crawl_force_diagnosis.md)
for contact evidence and solver-check scope. Existing two-foot Gym tasks remain separate.

The [crawl overlay video](eval_data/reference_crawl_forward/force/overlay/video.mp4)
shows the reference in translucent orange with the solid actual motion overlaid,
preserving both trajectories' world positions and timing. Reproduce it with
`MUJOCO_GL=osmesa python scripts/render_crawl_overlay.py eval_data/reference_crawl_forward/force/diagnostics.npz --output eval_data/reference_crawl_forward/force/overlay`.

## Evaluation

WBC training and evaluation prepare the reference consistently: resets use the
robot's physical joint limits, penetrating reference frames are raised using the
actual sole geometry, and body transforms and velocities are rebuilt. The source
NPZ is unchanged. Preparation statistics are printed at startup and saved in
evaluation diagnostics. This changes the observations and targets; start a fresh
training run instead of resuming a checkpoint trained on the unprepared clip.

The batched QP uses a `1e-6` scaled optimality tolerance, while the separate
physical feasibility tolerance remains `2e-5`. AUTHORITY values affect only
translational contact costs; zero authority does not remove support forces.
For ACC/AUTHORITY, `--force_full_contact --qp_only` is an evaluation diagnostic
that bypasses actual contact geometry. Two-foot FORCE already uses caps without
a geometry gate, so this flag does not change its controller.

Evaluate a saved policy with controller diagnostics:

```bash
python scripts/rsl_rl/eval_wbc.py \
  --task Tracking-WBC-ACC-T1-Eval-v0 \
  --motion_file retargeted_motion/b22_side_step_left_female1_t1_training.npz \
  --load_run RUN_DIRECTORY \
  --checkpoint model_29999.pt \
  --num_envs 1 --steps 500 --device cuda:0 --headless

python scripts/plot_wbc.py --input logs/rsl_rl/t1_wbc_acc/RUN_DIRECTORY/diagnostics.npz
```

For a controller-only standing test, use `Standing-WBC-ACC-T1-v0` with
`--qp_only --manual_support 1 1 --manual_weight 50` instead of the checkpoint
arguments. Add `--video` to record the rollout.

The same evaluator supports `Tracking-WBC-FORCE-T1-Eval-v0` and
`Standing-WBC-FORCE-T1-v0`. For WBC-FORCE, `--manual_support LEFT RIGHT` sets
uniform fractions for each foot's four corner caps during `--qp_only`;
`--manual_point_caps` accepts all eight independently. `--manual_weight` does not
apply. For either learned policy, videos go to the checkpoint run's
`videos/play/` folder and diagnostics to its `diagnostics.npz`. WBC-FORCE runs
are under `logs/rsl_rl/force/`; archived FORCE policies use the `FORCE-LEGACY`
task and `logs/history/t1_wbc_force/`. Add `--history` to `eval_wbc.py` when
loading one of these historical policies. Plot a run with
`scripts/plot_wbc.py --input <run folder>/diagnostics.npz`.
QP-only evaluations have no checkpoint folder and use `eval_data/<controller>/`. Discarded test directories were cleaned up on 2026-10-20;
selected replay artifacts remain in place. `eval_data/cleanup_20261020.json`
records the removed folders and hashes of retained results. Historical reports
may name removed trials; the final slide replay commands below use retained files.
Explicit `--video_dir` and `--output` options override these defaults.

For a contact-focused evaluation of the newest FORCE checkpoint across every
motion in the active training manifest, run:

```bash
python scripts/eval_force_motion_suite.py --output outputs/force_contact_evaluation
```

The default selects `logs/rsl_rl/force/` and evaluates its DR-trained policy
under nominal physics. For archived Beta PPO, add `--task Tracking-WBC-FORCE-BETA-T1-v0`; this selects
the newest checkpoint under `logs/rsl_rl/force_beta/`.
For archived FORCE, use `--task Tracking-WBC-FORCE-LEGACY-T1-v0 --history` to select
`logs/history/t1_wbc_force/`. Retired FORCE2 runs remain stored at their historical
paths. All active tasks verify the saved policy and critic
observation settings before rollout.

The suite selects the highest checkpoint iteration in the newest run, verifies
the reference hashes and saved controller settings, and executes each clip once
from frame zero with the training torso/QP guards. It stops at the first failure
and saves per-motion diagnostics, contact plots, a CSV, and `report.html`.
Use `--checkpoint PATH` to select a specific model and `--skip_existing` to reuse
matching results. Support load, swing unloading, foot pose, unintended lifts,
and geometric contact-patch overlap are reported separately from completion;
intended sliding and rotation are compared with their reference motion.
Contact metrics for failed clips cover the executed prefix, with full-clip
coverage also included. Optional comparison videos can be generated from the
recorded poses using `scripts/render_force_contact_eval.py OUTPUT_DIRECTORY`
in an environment with MuJoCo, Pillow, and imageio-ffmpeg; rerun
`scripts/analyze_force_contacts.py OUTPUT_DIRECTORY` to embed them in the report.

For one sequential video with the existing translucent orange reference overlay:

```bash
MUJOCO_GL=egl python scripts/render_force_suite_overlay.py outputs/force_contact_evaluation \
  --output outputs/force_contact_evaluation/overlay
```

This renders every saved task at normal speed in the original shared world frame,
with the learned robot in solid slate. The export includes task chapters and an
explicit stop notice for incomplete rollouts, plus a playback page with chapter
buttons. Use `--preview-only` to inspect the camera and overlay before encoding.

### Manual actions over a complete motion

See [per-frame FORCE and AUTH schedules](docs/manual_wbc_schedule.md) for the
142-frame kick experiment, saved action NPZs, first-failure CPU results, and
one-command playback. These schedules have not completed the kick successfully.

### Toes-up standing reference

Generate a stationary pose with the left heel grounded, toes raised 15 degrees,
and the right foot flat. Hip/knee pitch compensate for the ankle tilt to keep
the heel grounded. The generator exports a reference without a physics rollout.

```bash
conda activate hybridmimic
python scripts/toy_standing_reference.py --device cpu --headless --tilt_deg 15 --seconds 10
```

The output is `eval_data/toy_standing/reference.npz`: a 10-second stationary clip
at 50 FPS, in simulator joint/body order with zero velocities. Use `--side right`
to switch feet or `--tilt_deg 0` for flat feet; supported angles are 0–30 degrees.

Record the reference as a video (direct pose playback, without physics):

```bash
python scripts/replay_npz.py --device cuda:0 --headless --video \
  --motion_file eval_data/toy_standing/reference.npz \
  --output_file eval_data/toy_standing/reference.mp4
```

For interactive playback, omit `--headless --video --output_file ...`.
The same NPZ is ready for `--motion_file` in `Standing-WBC-FORCE-T1-v0` and
`Standing-WBC-AUTHORITY-T1-v0`. NN/manual force and authority settings are left
for the subsequent WBC experiment. Do not use `--nominal_standing`, which would
replace this reference with a symmetric pose.

To add sideways CoM motion and a matching torso lean while retaining the same
heel/sole contacts:

```bash
python scripts/toy_standing_reference.py --sway --device cpu --headless \
  --com_sway_m 0.020 --torso_roll_deg 2.4 --period_s 4 --seconds 10
python scripts/replay_npz.py --device cuda:0 --headless --video \
  --motion_file eval_data/toy_standing_sway/reference.npz \
  --output_file eval_data/toy_standing_sway/reference.mp4
```

This writes `eval_data/toy_standing_sway/reference.npz`. The actual mass-weighted
CoM moves up to 2 cm left/right at constant x and height; the torso leans up to
2.4 degrees toward the shift. Leg IK preserves both foot positions and rotations,
including the 15-degree toes-up foot. Each clip starts and ends with a 0.5-second
neutral hold, with one-second smooth amplitude ramps. Body and joint velocities
are derived from the moving poses. `--tilt_deg 0` gives two flat feet. Sway clips
need at least four seconds; shorter periods than two seconds are rejected.
Joint-limit or IK failures require reducing the requested sway/lean.

Add `--stance_widen_m 0.02` to the sway command to move each foot 1 cm outward.
IK preserves foot heights and rotations, including the raised toes, and the
original CoM trajectory. Use a separate `--output_dir` when comparing stance
widths; this changes reference geometry and requires a physics rollout to check balance.

The saved standard and widened sway cases each include a 10-second kinematic
reference video beside their motion file: `eval_data/toy_standing_sway/reference.mp4`
and `eval_data/toy_standing_sway_wide02/reference.mp4`. These preview the requested
motion; the controller videos show the separate physics runs.

For a normal upright pose with the left foot sliding sideways on the floor:

```bash
python scripts/toy_standing_reference.py --slide --side left --device cpu --headless \
  --slide_amplitude_m 0.02 --period_s 4 --seconds 10
python scripts/replay_npz.py --device cuda:0 --headless --video \
  --motion_file eval_data/toy_left_foot_slide/reference.npz \
  --output_file eval_data/toy_left_foot_slide/reference.mp4
```

Only the left leg changes: the foot moves 2 cm either side of neutral with its
sole flat on the floor. Root position/orientation, upper-body joints, and the
right leg remain fixed. The clip has smooth start/end ramps and neutral holds.
`--side right` swaps the moving leg. Slide mode defaults to zero heel tilt and
rejects nonzero `--tilt_deg`. IK checks the actual joint limits and collider
heights. The video is direct reference playback; physics tracking under floor
friction must be evaluated separately. For AUTH, the moving foot's lateral
contact cost can oppose the intended slide even when its vertical cost is useful.

The original upright slide and the first right-shifted version did not track
successfully. The loaded foot stayed planted, or drifted when unloaded; the
upright reference also exceeded the right hip-roll torque limit during sampled
outward slides at friction 0.6. Those discarded test folders and parameter
searches were removed after selecting the support-shifted runs below.

The final sliding case is grouped in `eval_data/left_foot_slide/`: shared
`reference.npz` and `reference.mp4`, with FORCE results in `force/` and AUTH
results in `auth/`. Each controller folder contains `video.mp4`,
`diagnostics.npz`, its labels and validation report. The reference video is
kinematic playback; the controller videos show the saved physics runs.

The root starts 8 cm toward the right,
2 cm lower, and with a 5-degree rightward roll. Both feet retain the original
flat-ground paths and 40 mm target travel. This small lean removes the hip
torque bottleneck: the sliding reference passed all 40 sampled dynamic
feasibility checks at friction 0.6. The selected labels release the left normal
force cap to zero over 0.28–0.48 s, keep the right cap at 800 N during motion,
and restore the standing labels over 9.50–9.70 s.

The initial replay with the former posture gains 40/8 achieved 36.93 mm travel and
4.69 mm XYZ tracking RMS. Its metrics remain in `force_validation.json` for
comparison; the superseded replay folder was removed. The final selected run
is the refined FORCE replay below. It starts in the shifted pose; transfer
from centred standing has not been validated.

The refined FORCE replay uses the **same reference and force-label table** with
posture gains `Kp=1600`, `Kd=40` (previously 40 and 8), retaining posture weight
0.1 and friction 0.6. Two batches tested 76 timing, loading, and feedback
candidates. Label-only changes reduced tracking error but also shortened the
slide; the selected feedback tuning preserved 39.59 mm of the 40 mm target
travel. A fresh 500-step replay reduced XYZ RMS from 4.686 mm to 0.416 mm
(91.1%), with maximum error 0.700 mm, no resets, QP failures, or torque
saturation. Direct replay measurements show maximum root error 0.243 mm and
sole-height error 0.021 mm. These gains are now the shared FORCE defaults.

The refined schedule, `force_refined_validation.json`,
`force_refined_comparison.png`, `diagnostics.npz`, and `video.mp4` are in the same
`eval_data/left_foot_slide/force/` folder. Replay using the shared FORCE gains:

```bash
python scripts/rsl_rl/eval_wbc.py --task Toy-Standing-WBC-FORCE-T1-v0 \
  --qp_only --track_motion --num_envs 1 --steps 500 --fail_on_reset \
  --motion_file eval_data/left_foot_slide/reference.npz \
  --manual_schedule eval_data/left_foot_slide/force/force_refined_schedule.npz \
  --force_max 1000 1000 --device cuda:0 --headless --video \
  --output eval_data/left_foot_slide/force/diagnostics.npz \
  --video_dir eval_data/left_foot_slide/force
```

AUTH also tracked this support-shifted reference when given an **additional
fixed left normal-force maximum of 0.01 N** (right maximum 600 N). Its active
cost labels are left `(0, 0, 1)` and right `(0, 0, 0)`, with the same release
and restore ramps. The independent 500-step replay had no resets, QP failures,
or torque saturation: left travel was 40.71 mm and XYZ tracking RMS 3.46 mm.
The measured active left load averaged 0.083 N; the batch sole-height error
stayed below 0.484 mm. Results, named labels, and the physics video are in
`eval_data/left_foot_slide/auth/`; `comparison.png` records the earlier default-gain FORCE replay and AUTH
against the common reference; the final FORCE result is in the sibling `force/` folder.

This AUTH result depends on the explicit fixed unloading bound. All 64 cost
label candidates at the default 600/600 N caps remained planted in the same
support pose. Larger weight transfers were also tested and did not produce a
successful default-cap AUTH rollout. The successful experiment does not show
that AUTH cost labels alone can learn unloading. Its six-output formulation
and production defaults remain unchanged; the bound is an evaluation override.

Replay AUTH with that required override:

```bash
python scripts/rsl_rl/eval_wbc.py --task Toy-Standing-WBC-AUTHORITY-T1-v0 \
  --qp_only --track_motion --num_envs 1 --steps 500 --fail_on_reset \
  --motion_file eval_data/left_foot_slide/reference.npz \
  --manual_schedule eval_data/left_foot_slide/auth/authority_slide_schedule.npz \
  --device cuda:0 --headless --video \
  --output eval_data/left_foot_slide/auth/diagnostics.npz \
  --video_dir eval_data/left_foot_slide/auth \
  'env.actions.wbc_authority.controller.contact_force_max=[0.01,600.0]'
```

For a flat foot rotating in place, the generator also supports `--rotate`:

```bash
python scripts/toy_standing_reference.py --rotate --side left --yaw_amplitude_deg 15 \
  --support_shift_m 0.08 --root_lower_m 0.02 --support_roll_deg 5 \
  --period_s 4 --seconds 10 --device cpu --headless \
  --output_dir eval_data/left_foot_rotation
```

This turns the left foot ±15 degrees about its fixed sole centre, keeping both
soles flat and the right foot fixed. The supported root pose matches the slide:
8 cm toward the right foot, 2 cm lower, and 5 degrees of rightward roll. The
root and upper-body pose remain constant during rotation. The foot-link origin
moves along a small arc because the pivot is the centre of the sole. The motion
has the same 0.5-second endpoint holds and smooth amplitude ramps as sliding.
Reference generation does not change the physical friction coefficient of 0.6.

The case uses `eval_data/left_foot_rotation/reference.npz` and `reference.mp4`,
with `force/` and `auth/` result folders. Each contains `labels.npz` / `labels.csv`,
`diagnostics.npz`, `validation.json`, and `video.mp4`. Labels retain the existing
schema: 500 rows at 50 Hz, two raw FORCE outputs or six raw xyz AUTH outputs.
The schedules store their required controller settings and motion fingerprints.

The accepted 500-step physics runs both completed without resets, QP failures,
or torque saturation. FORCE reached −14.89° / +14.87°, with 0.134° yaw RMS error
and 0.514 mm maximum sole-centre drift. AUTH reached −14.97° / +14.99°, with
0.067° yaw RMS error and 0.817 mm maximum drift. Maximum sole-height errors were
0.022 mm and 0.062 mm, respectively. Both use posture gains 1600 / 40 with
posture weight 0.1. These are the shared FORCE defaults; AUTH requires the
explicit gain overrides shown below.

FORCE releases the left cap to zero before turning and keeps the right cap at
800 N during motion. AUTH uses the same six cost-label channels as before,
with active left `(0, 0, 1)` and right `(0, 0, 0)`, plus the **required fixed
left/right force maxima of 0.01 / 600 N**. The tested 600 N and 10 N left-bound
variants did not meet pivot-tracking checks. This accepted AUTH run therefore
does not demonstrate unloading through cost labels alone. Friction remains 0.6.

```bash
python scripts/rsl_rl/eval_wbc.py --task Toy-Standing-WBC-FORCE-T1-v0 \
  --qp_only --track_motion --num_envs 1 --steps 500 --fail_on_reset \
  --motion_file eval_data/left_foot_rotation/reference.npz \
  --manual_schedule eval_data/left_foot_rotation/force/labels.npz \
  --force_max 1000 1000 --device cuda:0 --headless --video \
  --output eval_data/left_foot_rotation/force/diagnostics.npz \
  --video_dir eval_data/left_foot_rotation/force
python scripts/rsl_rl/eval_wbc.py --task Toy-Standing-WBC-AUTHORITY-T1-v0 \
  --qp_only --track_motion --num_envs 1 --steps 500 --fail_on_reset \
  --motion_file eval_data/left_foot_rotation/reference.npz \
  --manual_schedule eval_data/left_foot_rotation/auth/labels.npz \
  --device cuda:0 --headless --video \
  --output eval_data/left_foot_rotation/auth/diagnostics.npz \
  --video_dir eval_data/left_foot_rotation/auth \
  env.actions.wbc_authority.controller.posture_position_gain=1600.0 \
  env.actions.wbc_authority.controller.posture_velocity_gain=40.0 \
  'env.actions.wbc_authority.controller.contact_force_max=[0.01,600.0]'
```

The replay commands and case settings are also in `case.json`; `comparison.png`
shows yaw, pivot drift and measured normal force. Discarded trials are kept
outside `eval_data`, with a compact record in `tuning_summary.json`.

For toe contact while rotating, add `--toe_pitch_deg 20`:

```bash
python scripts/toy_standing_reference.py --rotate --side left \
  --toe_pitch_deg 20 --yaw_amplitude_deg 15 \
  --support_shift_m 0.08 --root_lower_m 0.02 --support_roll_deg 5 \
  --period_s 4 --seconds 10 --device cpu --headless \
  --output_dir eval_data/toy_left_foot_toe_rotation
```

The left heel stays raised by 20 degrees (about 76 mm), while the toe-edge
midpoint stays fixed on the floor and the foot turns ±15 degrees. The right
sole stays flat. The clip starts in the supported, heel-raised pose; it does
not include the initial weight transfer or heel lift. Friction remains 0.6.

`eval_data/toy_left_foot_toe_rotation/` contains the shared `reference.npz` and
`reference.mp4`, with `force/` and `auth/` folders containing the actual physics
videos, diagnostics, validation reports, and manual `labels.npz` / `labels.csv`.
The tables keep the same format: 500 frames at 50 Hz, two FORCE outputs or six
xyz AUTH outputs. `case.json` records exact replay arguments and overrides;
`comparison.png` plots yaw, pitch, toe-pivot movement, toe/heel height and force.

Both physics runs completed all 500 steps with zero resets, QP failures or
torque saturation. FORCE/AUTH yaw RMS errors were 0.046° / 0.053°, maximum toe
pivot XY errors were 0.762 / 1.614 mm, and maximum toe-height deviations were
0.036 / 0.191 mm. In every frame, contact geometry admitted only the two left
toe vertices and all four right sole vertices.

Both use native posture gains 1600 / 40 and weight 0.1. FORCE phases its caps to
0 / 800 N during turning. AUTH uses active left `(0, 0, 1)` and right `(0, 0, 0)`
cost labels, with the additional **fixed 0.01 / 600 N force maxima** carried over
from flat rotation. This historical toe case validates that combined
configuration; it does not test whether the six AUTH cost labels alone can
unload the left foot.
These are case-specific settings; global controller defaults are unchanged.

Follow the moving reference with the manual-output WBC toy task:

```bash
python scripts/rsl_rl/eval_toy_wbc.py --controller authority --track_motion \
  --device cuda:0 --headless --video
```

`--track_motion` selects the sway reference by default, advances through it once,
and uses its full length unless `--steps` is supplied. It loads the separate
`configs/toy_sway_wbc_inputs.json`; `--inputs` can select another input file.
Results go under
`eval_data/toy_standing_sway/authority_cost_only/` (or `force/`). The supplied
manual controller outputs remain constant. Without `--track_motion`, the toy
launcher uses `configs/toy_wbc_inputs.json` and retains its frame-zero pose hold.

For motion-dependent FORCE caps, the toy launcher also accepts the same
per-reference-frame manual schedules as the stepping experiments. Generate a
wider reference and build a separate cap table from its support geometry and
CoM load estimate:

```bash
python scripts/toy_standing_reference.py --sway --device cpu --headless \
  --stance_widen_m 0.02 --output_dir eval_data/toy_standing_sway_wide02
python scripts/rsl_rl/eval_toy_wbc.py --controller force --track_motion \
  --motion_file eval_data/toy_standing_sway_wide02/reference.npz \
  --build_manual_schedule eval_data/toy_standing_sway_wide02/force_reference_schedule.npz \
  --output_dir eval_data/toy_standing_sway_wide02/force_reference_schedule \
  --device cuda:0 --headless
```

To replay the saved table, replace `--build_manual_schedule` with
`--manual_schedule` and optionally add `--video`. Building refuses to overwrite
an existing schedule. The NPZ contains raw logits and fractions; the adjacent
CSV exports every frame. Each cap is a fraction of the 1000 N per-foot maximum,
and may vary independently with the motion. This mode replaces `--inputs` and
requires `--track_motion`. Playback checks the motion hash, controller settings,
and frame alignment, and stops on the first tracking or QP failure.

The widened 2 cm / 2.4-degree reference failed at step 148 with constant
120 N / 800 N caps. Its reference-derived schedule completed all 500 steps in
both the initial physics trial and a fresh-process video replay, with no reset
or QP failure. The scheduled ceilings
vary approximately 279–370 N left and 288–378 N right. These are upper bounds;
the controller chooses the forces. Detailed repeatability results are saved in
`eval_data/toy_standing_sway_wide02/verification.json`.

AUTH supports the same per-frame schedule playback on the widened reference:

```bash
python scripts/rsl_rl/eval_toy_wbc.py --controller authority --track_motion \
  --motion_file eval_data/toy_standing_sway_wide02/reference.npz \
  --manual_schedule eval_data/toy_standing_sway_wide02/authority_xyz_schedule.npz \
  --output_dir eval_data/toy_standing_sway_wide02/authority_xyz_replay \
  --device cuda:0 --headless --video
```

For a new table, use `--build_manual_schedule` with a new filename. AUTH varies
six xyz contact-cost authorities with estimated support load, clearance and
foot speed. Effective weights are `100 * authority**2`; the force ceilings
remain 600 N per foot. Unlike the earlier speed-only labels, this also varies
authority during fixed-foot sway. The schedule CSV exports the six raw outputs
and their fractions for every reference frame.

The selected `authority_xyz_schedule.npz` starts from xyz costs of 25 / 75 / 50
and varies them by the estimated load share. The generic builder produces the
initial `authority_reference_schedule.npz` table; the selected sway table is a
separate manual revision. These sway references keep both feet planted and do
not validate swing-foot lift-off. High z authority opposes the initial upward
acceleration while contact is available; stepping labels need to release the
contact cost before planned lift-off. Detailed AUTH measurements are saved in
`eval_data/toy_standing_sway_wide02/authority_verification.json`.

The selected smaller-sway settings use FORCE caps of 120 N left / 800 N right
(independent fractions 0.12 / 0.80 of 1000 N) and AUTH xyz contact weights of
25 / 75 / 50 on each foot. Both completed 500-step physics trials with no
termination in the original serial tuning trials. A later fresh FORCE replay
also completed 500 steps; its diagnostics are in
`eval_data/toy_standing_sway/force_recheck/`. The original selection and measured
tracking errors are saved in `eval_data/toy_standing_sway/selected_settings.json`.

`scripts/rsl_rl/tune_toy_wbc.py` compares constant input vectors in serial GPU
physics rollouts with the toy task's original termination checks. Supply
`--controller`, `--motion_file`, `--candidates` (a JSON list of fraction vectors),
and `--output_dir`, plus `--device cuda:0 --headless`. FORCE candidates have two
fractions, each multiplying its independent per-foot maximum; there is no
sum-to-one constraint. The sway FORCE launcher defaults to 1000 N per foot
(`--force_max LEFT_N RIGHT_N` overrides this). Pass `--force_max 1000 1000`
to the tuning script to match it. AUTH candidates have six xyz
authorities, with effective contact weights `100 * authority**2`. Trials rank
completion first, then CoM, torso and foot tracking errors normalized by 2 cm,
2.4 degrees and 2 cm respectively. It saves each diagnostic trace, `trials.json`
and `best_inputs.json`. A fresh simulator replay provides an additional
repeatability check. Kinematic checks alone do not establish closed-loop stability.

### Manual-output WBC toy tasks

Two dedicated tasks hold frame zero of the toes-up reference with zero reference
velocities: `Toy-Standing-WBC-FORCE-T1-v0` and
`Toy-Standing-WBC-AUTHORITY-T1-v0`. They use the existing WBC solvers and
direct-torque actuation, with deterministic initialization, no observation noise,
and no learned policy. FORCE leaves all modeled sole corners available, using
the manual caps alone to control predicted loading. AUTHORITY uses actual foot
geometry to determine available support.
Both stop evaluation at the first fall/tracking termination or QP failure and
save available diagnostics. The episode timeout extends past the requested run.
The AUTHORITY toy task retains a 0.5 mm contact-patch height tolerance,
avoiding support changes due to GPU PhysX jitter on a nearly
level foot; its vertices must still pass the 1 mm ground-gap check, so raised
toes remain excluded. Neither threshold affects FORCE force availability now
that its geometry gate is removed. Solver tolerances and manual force limits
are unchanged. Earlier FORCE toy measurements used the gate and require new
ungated evaluation.

Manual NN outputs belong in `configs/toy_wbc_inputs.json`. Force is configured
with raw outputs `[-1.045969, 0.322773]`: 20% left and 60% right, giving normal-force
ceilings of 120 N and 360 N. Authority defaults to six zero logits, giving 0.5
cost authority on x/y/z for each foot (effective weights of 25 with base weights
of 100). This is a neutral test baseline, not a validated balance solution.
There is no rotational contact cost or authority-dependent wrench bound;
the fixed normal-force caps remain 600 N per foot. If the selected
controller has unset entries, the launcher exits before starting Isaac Sim;
it does not substitute defaults. Only that controller's entries need filling.

| JSON key | Raw NN output order |
| --- | --- |
| `force` | Left normal-force limit logit, right normal-force limit logit |
| `authority` | Left x/y/z cost-authority logits, then right x/y/z |

These are raw policy outputs, not forces in newtons or fractions in [0,1]. The
Legacy two-output FORCE and AUTH controllers apply `clip((sigmoid(u)-0.10)/0.80, 0, 1)` internally.
The current eight-corner FORCE policy uses the /0.90 mapping described above.
Both endpoints are reachable: -3 maps to 0 and +3 maps to 1; zero maps to 0.5.
The selected vector is held
constant throughout the run and recorded as `manual_nn_outputs` in diagnostics.
Time-varying inputs and their values can be added when the experiment is defined.

The checked-in inputs are ready to run. Hold the existing toes-up pose with
the six-output cost-only AUTH controller:

```bash
conda activate hybridmimic
export PYTHONNOUSERSITE=1
python scripts/rsl_rl/eval_toy_wbc.py --controller authority \
  --device cuda:0 --headless --video --steps 500
```

The launcher prints the six raw logits and mapped xyz cost authorities before
starting the simulator. Adjust the `authority` array in
`configs/toy_wbc_inputs.json` to test another constant vector. The reference
NPZ is reused; no motion regeneration or trained checkpoint is needed. Run
the FORCE comparison by replacing `--controller authority` with
`--controller force`.

The default run is 500 control steps (10 seconds). Use `--steps`, `--motion_file`,
`--inputs`, or `--output_dir` to override these settings. Omit `--headless` for
the simulator window, or use `--device cpu` without video for CPU evaluation.
Outputs are separated into `eval_data/toy_standing/force/` and
`eval_data/toy_standing/authority_cost_only/`, each containing `diagnostics.npz` and, when
requested, a `videos/` directory. Unlike reference playback, these videos show
the robot's simulated response to the WBC torques.

Plot the new AUTH result with:

```bash
python scripts/plot_wbc.py --input eval_data/toy_standing/authority_cost_only/diagnostics.npz
```

For generic tracking recordings, `scripts/rsl_rl/tracking_play.py` accepts the
same evaluation task, `--load_run`, `--checkpoint`, and `--motion_file`. It saves
`eval_data/tracking_play_data.npz`. Save PD and controller recordings separately
and compare matching reference trajectories with:

```bash
python scripts/compare_tracking.py \
  --pd eval_data/comparison/pd.npz \
  --controller eval_data/comparison/wbc_acc.npz \
  --controller_label wbc_acc
```

The active tree contains `logs/rsl_rl/force/` for Gaussian v0 and
`logs/rsl_rl/force_mpo/` for v1, `logs/rsl_rl/force_search/` for v2,
`logs/rsl_rl/force_beta/` for archived Beta PPO, plus historical
`logs/rsl_rl/t1_wbc_force2/` for all retained FORCE2 runs, and
`logs/rsl_rl/t1_wbc_force2_dr/` for retained FORCE2-DR runs. Older task types
are under `logs/history/`, with one final checkpoint per substantive run plus
checkpoints cited by retained reports.
Saved configs, code diffs, TensorBoard histories, exports and evaluations keep
their original contents. Short setup/validation histories are compressed in
`logs/history/archive/validation_provenance_20261121.tar.gz`; report-referenced
validation checkpoints moved with their complete run folders. The
[relocation manifest](logs/history_manifest_20261121.json) records every move.
Unreferenced intermediate checkpoints
were removed, with their original paths and SHA-256 hashes recorded in the
[retention manifest](logs/retention_manifest_20261121.json).

Use the [log index](logs/index.html) or [CSV catalog](logs/retained_runs.csv) to
identify a run's motion source, DR setting and policy dimensions before loading
it. The contact suite and `eval_wbc.py` accept `--history` for explicit historical
selection; default searches stay in the active tree. Similar run names do not imply identical policies. Historical checkpoints
require their saved observation/action interfaces and may not load under the
new default FORCE task. Finite-weight checks establish file integrity, not
successful motion tracking.

# Retargeted motions

This directory holds versioned robot motion NPZ files. The source ACCAD/HDM05 datasets
and SMPL-X body models remain local and ignored by Git.

`training_list/` contains the 68 selected training references. The separate
`training_spider/` set contains the matching 68 NPZs copied unchanged from
`outputs/motion_preparation/spider_lightweight_70clips/motions/`, with the static-standing pair excluded.
Both use the training array format at 50 Hz, totaling 23,210 frames. The SPIDER
set's `manifest.json` records hashes, source references, optimizer settings and
per-clip assessments. File/loader validation does not establish dynamic feasibility.
Mirrored-reference clips were optimized separately, so their SPIDER outputs need
not be exact reflections. Select either directory as the motion source.

## Current broad FORCE restart

`force_broad147_v1/train/` contains 147 clips (94.18 minutes): all 118 prepared
HDM training recordings, 25 short mocap references and four contact fixtures.
The set avoids mirrored count inflation and repeated HDM excerpts. Established
preparation is retained, followed by a softer COM correction with a 25 mm planned
target cap. Every selected source is exported, retaining originals on numerical
repair failure. Actual changes and quality warnings are recorded in manifests.

`eval/` retains 50 HDM held-out source recordings with the same fixed preparation;
`eval_panel/` selects one from each of its 11 available families. Source groups
are disjoint from training, while subjects/action types may overlap. The fixed
hard16 suite remains unchanged. The prepared broad147 directories are Git-ignored
and transferred separately; frozen recipes remain in `configs/`. File validation
is not a guarantee that every motion will be learned.

Use the direct `python train.py` command in
[the preparation, launch and review instructions](../docs/force_broad147_restart.md)
after activating `hybridmimic`. It uses the December 9 QP/reward recipe with the
current -0.15 cap-change weight and uniform clip draws throughout training.
Extra foot-point weights and the policy-mean penalty are zero; the height guard
is 25 cm.

## Small FORCE training selection

### Updated 30-motion comparison

`training_showcase30_repaired_v1/` contains 30 updated NPZs copied from broad147
using the historical showcase selection's source identities. Five clips have
different lengths, including full dance recordings replacing the two excerpts.
See its [manifest and direct Python training command](training_showcase30_repaired_v1/README.md)
for Beta v1 with 3 GPUs, 2,048 environments per GPU, uniform motion selection,
and the current -0.15 cap-change penalty.

### Focused 30-motion pilot

`training_showcase30/` (`force_showcase30_v1`) contains **30 references at 50 Hz,
22,013 frames, 440.26 seconds** (7 minutes 20 seconds). This is about 12.4 times
less reference footage than full118. The selection prioritizes visible skills
and plausible learning targets using reference pose review and archived tracking
results. There are 9 anchors with useful prior tracking evidence, 15 candidates,
and 6 explicitly harder targets. These labels are selection evidence, not success
predictions for a new run.

| Group | Count | Selected actions |
| --- | ---: | --- |
| Kicks | 4 | Front kick, left/right push kicks, repeated kicks and punches |
| Strikes and dodges | 4 | Left/right cross punches and dodges |
| Footwork and turns | 6 | Stance switch, ready stance, advance, retreat, left/right turns |
| Lateral steps and rhythm | 5 | Left/right side steps, bounce, two short dances |
| Crouch and rise | 4 | Walk into crouch, three repeated low-transition recordings |
| Bending and reaching | 4 | Walk/reach, deep bend/recovery, shelf reaches, bend/reach/recover |
| Workout and sport | 3 | Two repeated leg-raise/squat recordings, badminton steps/swings |

The original successful `09_front_kick` and the remembered
`HDM_dg_01-02_01_120_stageii` are byte-identical to the six-motion set. The latter
has repeated low crouch/rise movements; it is not a chair-contact task. Ordinary
walking, standing sway, arm-only filler and high-flight rope skipping were not
selected. The hard targets are the right push kick, long kick/punch combination,
two turns and two dances.

All prepared references are copied unchanged: no new truncation, retiming,
mirroring, or foot locks. The two dances retain their previously prepared
eight-second excerpts. The side steps and walk-to-crouch use the existing
`training_static_end` versions, which already include edited settling phases;
the other 27 references retain their original prepared endings. The longest
clip is 47.26 seconds. The complete per-motion list, hashes, reasons, provenance
and loader checks are in `training_showcase30/manifest.json`; the frozen recipe
is `configs/force_showcase30_v1.json`.

Rebuild/verify from the repository root with the source libraries available:

```bash
conda activate hybridmimic
PYTHONNOUSERSITE=1 python scripts/prepare_force_showcase30.py
```

The NPZ copies are eligible for ordinary Git commits, so commit and push the
entire `training_showcase30/` directory and pull it on the training server.
The library is about 33 MiB and contains real files rather than source symlinks;
the server does not need the original prepared libraries to train on these copies.

Start a fresh 7,000-iteration pilot with 4,096 environments on one exposed GPU:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task Tracking-WBC-FORCE-T1-v0 \
  --motion_dir retargeted_motion/training_showcase30 \
  --num_envs 4096 --max_iterations 7000 --device cuda:0 --headless \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_showcase30_capchange015 \
  agent.resume=false env.force_sampling.enabled=false \
  env.rewards.action_change.weight=-0.15
```

The command selects `Tracking-WBC-FORCE-T1-v0`, `cuda:0`, writable Warp caches,
W&B (`--logger wandb --log_project_name hybrid_mimic`), and the fixed reward rate
of 2.5 points/second: **0.05 alive reward per 50 Hz step**, independent of clip
length. Failure costs 5% of the full selected clip's alive budget; grounded XY
velocity, swing-cap and sole-position weights are -0.1, -0.1 and -0.4.
Use an existing W&B login/API-key environment or `wandb login`.
Trailing arguments can override the environment count or iteration budget.
Clip selection remains uniform (1/30 probability per draw), with adaptive start
phases within clips; equal clip probability does not imply equal frame exposure.

The 50-motion HDM evaluation split is unchanged. Payload hashes and source/group
identities are disjoint, including the source recordings of the dance excerpts.
After training, report completion, tracking error and measured foot lift for all
30 selected motions; report held-out results separately. Do not call surviving
a kicking/jumping reference successful if the policy misses the lift. Because
reward settings also changed since checkpoint 6999, this pilot alone is not a
controlled experiment on dataset size.

Reference contact sheets and a short reference-only preview are generated by
`scripts/review_force_showcase30.py --video` in a MuJoCo environment, under
`outputs/motion_preparation/force_showcase30_v1/review/`.

### Experimental COM/support repair of the 30-list

`scripts/repair_force_com.py` stages a separate candidate library. It does not
modify `training_showcase30` or a running trainer's loaded references:

```bash
conda activate hybridmimic
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python scripts/repair_force_com.py \
  --motions retargeted_motion/training_showcase30 \
  --output outputs/motion_preparation/force_com_v1/candidates30
```

The offline environment needs MuJoCo, SciPy, NumPy and OSQP. The first
optimization softly reduces the mismatch between the motion's centroidal force
and moment demand and friction-limited forces on reference-near-floor sole
corners. It can shift the horizontal COM target by at most 5 cm, using smooth
cubic correction splines with 120 ms knots. This includes acceleration and
angular-momentum demand; it does not require COM to remain directly over a foot
during dynamic motion.

A second optimization realizes the target through root XY and the twelve leg
joints. Root height/orientation, upper-body joint paths and timing remain fixed.
The feet softly follow their original moving trajectories, so sliding is
allowed. Corrections have posture and smoothness costs, joint bounds, and a
limit on added curvature. Export rebuilds FK and velocities. The final amplitude
is selected by remeasuring the resulting motion's balance score, with zero
correction available. Every selected clip is exported; numerical failures retain
the original file. Geometry, speed limits and incomplete optimizer convergence
are reported as diagnostics, without removing motions.

The output `manifest.json` records source/output hashes and per-motion results;
the adjacent `candidates30_diagnostics` directory contains before/after COM,
foot paths, forces and geometric checks. **These are candidate references,
not a validated tracking improvement.** Centroidal balance omits actuator limits
and full contact dynamics. Initial closed-loop checks found worse tracking
despite a lower offline balance score. The broad restart retains COM preparation by user choice with a softer 25 mm
planned target cap; it still requires learned-policy validation.

Current FORCE/FORCE2 tasks, including FORCE2-v1, retain optional ordinary
four-corner XYZ tracking with both weights zero in the restored baseline. COM repair is separate from the tracking objective and should be
evaluated independently. Select the motion library explicitly when starting
training; an existing trainer must be restarted/resumed to load another library.

### Earlier small selection

`training_cap5/` contains **six recordings** (`force_cap5_v3`): four HDM05
recordings (walking/running paths, stepping/running in place, walking and shelf
reaching, and badminton), plus front kick and left push kick added on 2026-12-06.
The earlier standing control remains excluded. The historical directory name is
retained for existing launch commands. The six references total 6,334 frames
(126.68 seconds at 50 Hz); their prepared arrays and timing are unchanged.

Pass `--motion_dir retargeted_motion/training_cap5` explicitly. A running trainer
has already loaded its motion library and must be restarted to use this change.
Clips are sampled equally, so each clip receives 1/6 of new clip
selections; adaptive sampling still chooses start phases within each clip.

## HDM05 rerun: improve every selected motion

The reviewed **v3 training selection** is in
`hdm05_feet_only_v3/train/`: **80 recordings, 176,350 frames, 3,527 seconds**
at 50 Hz. These are unchanged copies of v2 recordings whose final-500 mean
full-clip success reached at least 20% in the December 2, 2026 HDM05 run.
The other 38 training recordings are listed in
`hdm05_feet_only_v3/training_list_v3_excluded.txt`; they remain available in v2.
`hdm05_feet_only_v3/eval/` retains all **50 original held-out recordings**.
The root `selection.json` records the criterion, scores and provenance;
each split has a manifest with verified motion hashes. This is a training
performance selection, not a new retargeting pass or a certification of
tracking quality or feasibility. To train this version, pass
`--motion_dir retargeted_motion/hdm05_feet_only_v3/train` explicitly.

Run from the repository root in the CPU GMR environment:

```bash
conda activate rl_lab
python scripts/prepare_hdm05.py build --workers 4
```

The default `feet-only` profile exports **all 168 selected recordings**. The
agreed extra-contact source selection remains in `configs/hdm05_feet_only_v1.json`:
33 recordings with documented non-foot support and 14 ambiguous recordings are
excluded before retargeting. These are whole-recording decisions based on the
[HDM05 descriptions](https://digital-health-bonn.de/wp-content/uploads/2024/03/cg-2007-2.pdf),
printed pages 10–17. Source selection is separate from feasibility repair.

**Feasibility repair never rejects a selected motion.** It attempts to reduce
foot overlap with bounded leg IK using the actual T1 foot boxes. Bending is
allowed. Partial improvements remain usable; failed per-frame corrections retain
the original pose. Residual self-collision, clearance, acceleration, correction
size and solver issues are recorded as warnings. If a correction produces invalid
export arrays, the valid original export is retained and the fallback is reported.
Missing/corrupt source files remain operational failures, not quality exclusions.

Reasonable sliding is allowed, with no planted-foot XY locks. A constant height
offset guards the sampled sole-floor clearance, and uniform slowing limits joint
speed and reduces correction-induced acceleration growth. Root XY, orientation,
upper-body paths and the complete source interval are retained through any time
resampling. FK and all velocities are rebuilt afterwards. The diagnostics check
saved float32 poses and quarter-frame interpolation (200 Hz). They do not measure
contact forces or establish policy tracking success; gentler kinematics are only
a proxy for gentler contact.

Outputs are in `retargeted_motion/hdm05_feet_only_v2/train/` and `eval/`, targeting
**118 train / 50 eval recordings**. The original frozen split remains unchanged;
filtering extra-contact sources changed the original 75/25 ratio to 70.2/29.8.
No held-out source is moved into training. Evaluation means unseen recordings,
not unseen subjects or motion types.

`outputs/motion_preparation/hdm05_feet_only_v2/` contains raw IK caches, logs and
per-motion records. Every successful export has status `complete`, including
exports with quality warnings. `summary.json` is complete only when every selected
motion has an output. Inspect its `quality_flagged` list before a large training
run, but flagged motions remain in their assigned directories. Validate with:

```bash
python scripts/prepare_hdm05.py validate
```

The stopped v1 rejection run is retained so its expensive raw IK can be reused.
The default command automatically reads compatible caches from
`outputs/motion_preparation/hdm05_feet_only_v1/`; generator, dependency, source and
payload hashes must match. Its `raw_build.json` records the verified migration
from the previous export signature. To reuse another verified cache, pass
`--reuse-raw-from PATH`. Export changes do not invalidate raw IK. Completed v2
exports also resume normally. Never mix exports from different build signatures.

Both generated v1/v2 datasets and work directories are Git-ignored. Nominal
selected tensors are about 451 MiB before compression and timing changes; actual
size is recorded in `summary.json`. Frozen source assignments, selection, model,
schema and scripts are tracked. Historical diagnostic summaries and cleanup
records remain in `outputs/archive/2026-11-30_hdm05_rerun/`.

## References with deliberate static endings

`training_static_end/` is the revised library for tasks that should finish in a
stationary pose: **32 originals and 32 mirrors at 50 Hz**. Every file finishes
with a one-second static hold. The original `training_list/` remains unchanged
for checkpoint comparisons; `training_spider/` has not received these edits.

The preparation slows the selected source ending, adjusts the final pose to
supported foot placements, lands and locks the feet, and settles before holding.
Joint/body poses and velocities are rebuilt consistently. Six already stationary,
supported endings are preserved and extended. Crops and exact source hashes are
recorded in `configs/static_end_training.json` and the library manifest.
The front kick's active portion is additionally slowed to half speed because
the inherited reference exceeded a joint velocity limit; its final hold remains
one second.

Three sources were replaced:

| File | Replacement source |
| --- | --- |
| `19_walk_to_stand.npz` | ACCAD Female1 walk-to-stand take 2 |
| `21_side_step_right.npz` | ACCAD Male2 walking side-step right |
| `26_walk_to_crouch.npz` | ACCAD Male2 walk-to-crouch |

The prepared replacement inputs are preserved in `static_end_sources/` for
reproducibility. That directory is not the final training library.

`18_stand_to_walk` and `27_crouch_to_walk`, including their mirrors, are excluded.
The former has early foot collisions; the latter starts with hand/hip/shank
intersections. Endpoint edits did not produce acceptable versions preserving the
actions, and no validated replacement was found in the local source collection.

Validation checks all saved originals and mirrors: loader/schema, source hashes,
independent forward kinematics, joint limits/speeds, sole penetration, body
self-collision, and stationary terminal poses/velocities. Contact-force and
actuator-bound feasibility is checked throughout the final planted settling
phase and at the static pose. Earlier motion and landing remain kinematic
references; these checks do not establish successful policy tracking or complete
dynamic feasibility.

For multimotion FORCE training, select `retargeted_motion/training_static_end/`.
For flat training, select one file, such as
`retargeted_motion/training_static_end/20_side_step_left.npz`. The revised left
side step is 6.44 seconds; the replacement right side step is 4.78 seconds.
Some other clips exceed ten seconds, so an episode timeout must allow their
complete duration to reach the static ending. Clip completion should terminate
the episode; these files do not change the environment's boundary handling.

Rebuild into a separate directory using the existing MuJoCo/SciPy environment:

```bash
.venvs/dsms/bin/python scripts/prepare_static_motion_endings.py \
  --selection configs/static_end_training.json \
  --output outputs/static_end_rebuild --work outputs/static_end_rebuild_checks
.venvs/dsms/bin/python scripts/audit_static_motion_endings.py \
  --directory outputs/static_end_rebuild \
  --output outputs/static_end_rebuild_checks/endpoint_validation.json
```

`scripts/validate_contact_training_list.py` provides the independent Torch FK and
loader checks in the `hybridmimic` environment.
`scripts/review_static_motion_endings.py` renders the reference endings and four
full clips. The initial review is in
`outputs/motion_preparation/2026-11-25_static_endings/review/report.html`; videos show references,
not policy rollouts. No policy was retrained as part of this preparation.

Generate the G18 right push kick from the repository root in the GMR environment:

```bash
python scripts/retarget_smplx.py \
  --input ACCAD/Male2MartialArtsKicks_c3d/G18-__push_kick_right_stageii.npz \
  --robot booster_t1 \
  --output retargeted_motion/g18_push_kick_right_t1.npz
```

The exporter requires GMR and SMPL-X body models. Reading the exported arrays
requires only NumPy, using `np.load(path, allow_pickle=False)`.

Raw retarget exports contain `fps`, `root_pos` (world XYZ), `root_rot` (quaternion XYZW), and
`dof_pos` (GMR robot joint order). G18 uses the 23-joint `booster_t1` model.
These are inputs to `scripts/csv_to_npz.py`; training requires that additional
Isaac Lab conversion to produce joint velocities and body transforms.

## Crouch QP test

Run from the repository root. The selected source is the Male2 general crouch
(`A7-_Crouch_stageii.npz`); the dataset also contains Male1 and Female1 variants.
The local `rl_lab` environment has the GMR dependencies.

```bash
conda activate rl_lab
python scripts/retarget_smplx.py \
  --input ACCAD/Male2General_c3d/A7-_Crouch_stageii.npz \
  --robot booster_t1 \
  --output retargeted_motion/a7_crouch_t1.npz

conda activate hybridmimic
python scripts/csv_to_npz.py \
  --input_file retargeted_motion/a7_crouch_t1.npz \
  --input_fps 30 --output_fps 50 --output_name a7_crouch_t1 \
  --headless --local_only

python scripts/rsl_rl/eval_wbc.py \
  --task Tracking-WBC-ACC-T1-Eval-v0 \
  --motion_file retargeted_motion/a7_crouch_t1_training.npz \
  --qp_only \
  --num_envs 1 --steps 218 --headless --video \
  --video_dir eval_data/wbc_acc/crouch/videos \
  --output eval_data/wbc_acc/crouch/diagnostics.npz

python scripts/plot_wbc.py \
  --input eval_data/wbc_acc/crouch/diagnostics.npz \
  --output_dir eval_data/wbc_acc/crouch/plots
```

The raw retargeted clip has 132 frames. With the conversion settings above,
the training-format file has 219 frames; 218 evaluation steps follow the
existing evaluation convention of stopping before the clip wraps. `reference`
uses automatic height-based contact selection, not manually verified labels.
The QP run and converted motion still need inspection before claiming that
the crouch is balanced or that both feet remain in support throughout.

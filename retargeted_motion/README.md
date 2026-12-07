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

## Small FORCE training selection

`training_cap5/` now contains **four moving recordings** (`force_cap5_v2`):
walking/running paths, stepping/running in place, walking and shelf reaching,
and badminton. The standing/bottle-drinking control was removed on 2026-12-05;
its source remains in the full HDM05 training dataset. The historical directory
name is retained for existing launch commands. The four retained clips and their
hashes are unchanged, totaling 5,992 frames (119.84 seconds at 50 Hz).

Pass `--motion_dir retargeted_motion/training_cap5` explicitly. A running trainer
has already loaded its motion library and must be restarted to use this change.
Clips are sampled equally, so each remaining clip receives 25% of new clip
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

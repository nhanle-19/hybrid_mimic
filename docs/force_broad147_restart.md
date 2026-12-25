# FORCE restart on broad147

The restart combines the December 9 FORCE training recipe with a broader motion
selection and softer offline COM preparation. It is a fresh training run, not a
continuation of the latest release-Z policy. The earlier checkpoint completed
19/30 showcase clips, with 0/30 passing the strict lift-and-tracking criterion;
this is a useful baseline to restore, not evidence that imitation was solved.

## Controller and training recipe

`configs/force_dec9_restart_v1.json` records the saved baseline config hashes and
original launch overrides. The current launch differs by increasing the
cap-change penalty from -0.10 to -0.15. The QP retains joint-posture, momentum/relative-COM and
pelvis-orientation tracking. Extra Cartesian sole-point weights are zero;
release-Z has been removed. Posture gains are fixed at 225/30, relative COM gain
is 40, pelvis weight is 5, and torque smoothing is zero.

The running reward rate and other weights match the December 9 recipe. The
cap-change increase makes the same squared cap jumps 50% more costly while
preserving the full-swing unloading preference against cap-change and corner
consistency costs. Improved learned smoothness still needs training validation.
The optional clearance reward is zero. Clip draws remain uniform throughout
training (`env.force_sampling.enabled=false`), including after update 5,000
and when continuing from a checkpoint.
The existing adaptive phase sampler and 20% frame-zero starts are retained.
Policy-mean regularization is zero and
the reference-relative torso-height guard is 25 cm. Existing domain
randomization, observation layout, PPO architecture and diagnostics are retained.
The remaining ordinary XYZ objective is available through explicit nonzero
weights for a future controlled experiment.

The stronger cap-change cost, larger dataset, COM preparation, uniform clip sampling and
10,000-update budget are intentional changes. Runtime sampling is set by the
Python CLI/environment; the uploaded motion files and their preparation manifests
remain usable without rebuilding or retransferring the dataset. This restart is not a controlled ablation of those changes or a
bit-for-bit recreation of the historical source tree.

## Frozen selection and preparation

`configs/force_broad147_v1.json` freezes source identities and hashes:

| Partition | Clips | Reference time | Purpose |
| --- | ---: | ---: | --- |
| Train | 147 | 94.18 min | 118 HDM recordings, 25 short mocap references, 4 synthetic contact fixtures |
| Eval | 50 | 34.20 min | Existing HDM held-out recordings, kept out of training |
| Eval panel | 11 | 6.91 min | One recording from each family represented in the 50-clip split |

The panel is a subset of eval, selected by a fixed filename hash without using
performance. Train includes walking/running, starts/stops, turns, reaching,
object-interaction poses, crouch/rise, kicks/punches, dancing, workout/sport,
standing/sway and sole/toe contact geometry. Object loads are not simulated.
Mirrored copies and five HDM-derived short repeats are omitted rather than used
to inflate the count. The complete 118-recording set includes 38 recordings
previously filtered for low historical training completion. Their prior results
and preparation warnings are diagnostics; all selected motions are exported.

Keep the established retargeting/limit/collision preparation, then apply
`scripts/repair_force_com.py` independently to every train/eval source using a
**25 mm planned horizontal COM target cap**, six IK iterations and the existing
smooth spline formulation. This is half the earlier 50 mm cap. Root height,
root orientation, upper-body paths and timing remain fixed; root XY and leg
posture may change while feet softly follow their moving reference paths.
No manual support timing or planted-foot XY locks are added.

The target cap is not a claim about the realized COM displacement; output
manifests record actual COM/foot changes, collision/speed diagnostics and solver
status. The existing amplitude selection uses remeasured centroidal balance,
with zero correction available. Failed corrections retain their original clip.
Array corruption/missing inputs are operational errors. A lower offline balance
score and a successful loader check do not establish improved policy tracking.

Rebuild on a machine with the prepared source libraries available:

```bash
# The local rl_lab environment has MuJoCo, SciPy, NumPy, OSQP and PyTorch.
conda run -n rl_lab python scripts/prepare_force_broad147_com.py --workers 8
```

This single command prepares the original selection automatically in
`retargeted_motion/force_broad147_v1_pre_com/`, then tunes the full dataset and creates `retargeted_motion/force_broad147_v1/{train,eval,eval_panel}`. Training
uses the latter. Worker logs and full geometric/balance diagnostics are in the
preparation work directory. `--reuse-parts` verifies and merges completed
worker results without recomputing repairs. Existing changed output files are
never silently overwritten.

## Launch and review

Copy the complete corrected `retargeted_motion/force_broad147_v1/` directory to
the server, alongside the code/config changes. The prepared motion bundle and its intermediate copies are Git-ignored and
transferred separately. The frozen recipes and Python entry point remain versioned.
Training uses real NPZ files and does not need the source mocap or preparation
cache. No additional source download is needed for this first run.

```bash
conda activate hybridmimic
# Authenticate with an existing W&B login/API-key environment, or wandb login.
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

The command explicitly selects `Tracking-WBC-FORCE-T1-v0`, the corrected train
directory, `cuda:0`, 4,096 environments, seed 42, W&B project `hybrid_mimic` and
10,000 updates (983,040,000 transitions at 24 steps/update). It configures writable
XDG/Warp caches. Trailing CLI/Hydra arguments can change the budget. The default
is a server run; the dataset build does not start training. Its run name is
`force_broad147_capchange015`. The [updated 30-motion instructions](../retargeted_motion/training_showcase30_repaired_v1/README.md)
use Beta v1 and the same current -0.15 cap-change weight. The historical
lift-ablation command in the main README explicitly retains -0.10.

After this first run, inspect per-motion training completion and tracking before
selecting deterministic reviews. Use the actual repaired training NPZs from
`retargeted_motion/force_broad147_v1/train`, verifying their hashes against the
training manifest. Reuse verified evaluation results and report completion and
tracking separately. Comparisons with historical runs must identify changed
references or clip durations; selected reviews do not estimate overall success.

Evaluate `retargeted_motion/force_broad147_v1/eval_panel` separately for the
initial generalization check. It covers all 11 families available in the held-out
split, not every training skill. Keep all 50 eval recordings available for a
later broader review. Their source/subject-sequence groups remain disjoint from
training, including all repeated takes and derivatives. Subjects and action types
can overlap: this tests recording generalization, not unseen subjects or novel
action classes. These holdouts have been inspected previously and are not a
fresh untouched test set.

The former showcase-only held-out first-kick excerpt from
`HDM_bk_03-02_02_120_stageii` is now a training-source example. Report completion,
positional tracking, unloading and clearance separately. Keep shallow 5–20 mm
lift as a diagnostic instead of using it alone to decide which motions belong
in the next training version. COM-corrected eval targets differ from historical
uncorrected targets; comparisons must state that change.

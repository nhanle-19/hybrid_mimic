# Historical 30-motion selection with updated references

This directory contains 30 independent, byte-identical copies from
`retargeted_motion/force_broad147_v1/train`, selected by the motion identities in
`retargeted_motion/training_showcase30/manifest.json`. The manifest records the old
and updated filenames, hashes, durations, and repair provenance for every motion.

The selection has 28 matching filenames. The two historical dance excerpts map
to the updated full recordings with the same original source and source hash:

| Old selection | Updated file | Old duration | Updated duration |
| --- | --- | ---: | ---: |
| `34_dance_mm.npz` | `HDM_mm_03-01_01_120_stageii.npz` | 7.98 s | 65.38 s |
| `35_dance_tr.npz` | `HDM_tr_03-01_01_120_stageii.npz` | 7.98 s | 78.82 s |
| `20_side_step_left.npz` | Same filename | 6.44 s | 9.14 s |
| `21_side_step_right.npz` | Same filename | 4.78 s | 8.32 s |
| `26_walk_to_crouch.npz` | Same filename | 6.82 s | 7.08 s |

All other durations match. The updated right-turn payload is unchanged from the
old selection. No additional cropping, resampling, or repair was applied here.
This compares the updated dataset versions; the duration and excerpt changes
mean it does not isolate COM repair alone or guarantee identical episode counts.

For current v1 (Hybrid MPO) and v2 (search/distillation), use the
[new learner commands](../../README.md#force-v1-and-v2-new-learners).

The following archived Beta PPO recipe uses the old run's GPU/environment counts
and the current -0.15 cap-change penalty:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
WANDB_API_KEY="$WANDB_API_KEY" CUDA_VISIBLE_DEVICES=0,1,2 python train.py --num_gpus 3 \
  --task Tracking-WBC-FORCE-BETA-T1-v0 \
  --motion_dir retargeted_motion/training_showcase30_repaired_v1 \
  --num_envs 2048 --max_iterations 8000 --device cuda:0 --headless \
  --reference_mode points --seed 42 --start_from_beginning_probability 0.2 \
  --logger wandb --log_project_name hybrid_mimic \
  --run_name force_beta_showcase30_repaired_capchange015 \
  agent.resume=false agent.num_steps_per_env=24 \
  env.force_sampling.enabled=false env.rewards.action_change.weight=-0.15
```

Authenticate W&B with `wandb login` if needed. The command starts a fresh run with
3 GPUs, 2,048 environments per GPU, 24 steps per environment, an 8,000-update
budget, fixed posture gains, and uniform clip selection throughout. This is
6,144 environments and 147,456 transitions per update. Compare checkpoint 6,000
with the previously evaluated old checkpoint 6,000. Beta sampling and the stronger
cap-change penalty are additional changes from that historical Gaussian run;
matching GPU/environment counts does not make this an NPZ-only comparison.

For an explicit historical policy/reward comparison, change the task to
`Tracking-WBC-FORCE-T1-v0`, the run name to `force_showcase30_repaired_dec9_recipe`,
and the cap-change override to `env.rewards.action_change.weight=-0.1`.
Current implementation fixes and the documented reference-duration changes still
remain; this does not restore a historical source tree.

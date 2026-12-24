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

From the repository root:

```bash
conda activate hybridmimic
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/train_force_showcase30_repaired.sh
```

The launcher sets writable repository-local caches and uses W&B project
`hybrid_mimic`; authenticate with `wandb login` if needed. It starts a fresh
`Tracking-WBC-FORCE-T1-v0` Gaussian PPO run with the December 9 recipe: 3 GPUs,
2,048 environments per GPU, 24 steps per environment, an 8,000-update budget,
uniform clip selection throughout, and cap-change weight -0.1. This is 6,144
environments and 147,456 transitions per update. Compare checkpoint 6,000 with
the previously evaluated old checkpoint 6,000. Current implementation fixes
remain in place; this does not restore a historical source tree.

Use `bash scripts/train_force_showcase30_repaired.sh --dry-run` to inspect the
command without starting training. Trailing arguments override defaults.

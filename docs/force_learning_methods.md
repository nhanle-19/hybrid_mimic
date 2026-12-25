# FORCE learning methods

V1 (`Tracking-WBC-FORCE-T1-v1`) is Hybrid MPO. V2
(`Tracking-WBC-FORCE-T1-v2`) is simulator sequence search plus distillation.
Both require fresh training. The old Beta/PPO policy is retained under
`Tracking-WBC-FORCE-BETA-T1-v0`; do not load its checkpoint into the new v1.

## Shared policy and physical objective

The actor chooses one of 256 joint corner patterns, or repeats its previous
pattern. Bit 0–3 corresponds to the left sole and bit 4–7 to the right sole.
A latent diagonal Normal supplies eight magnitudes, mapped through sigmoid.
Inactive corners are exactly zero. Repeating holds only the pattern; magnitudes
remain feedback-controlled at every 20 ms step. No hand-coded phase timing or
minimum hold time is imposed. Initialization favors double support, left/right
whole-foot release, and persistence, while retaining all other patterns.

The existing QP decoder receives `u=0` for inactive caps and `u=0.1+0.9*cap`
otherwise. Each cap still limits a corner's normal force to at most one nominal
body weight. Fixed posture gains, robot geometry and solver constraints remain
shared with v0. Physical clearance and measured normal load are appended to
observations. The **last nine inputs** are previous decoded caps and a validity
bit; reset them to zero at episode boundaries. Normalization is embedded in the
actor and deliberately excludes those nine memory inputs. Deterministic
inference uses the most likely discrete action and latent means.

Both methods use the existing scalar physical reward. Relative to v0:

| Weight | v1 | v2 | Purpose |
|---|---:|---:|---|
| Physical swing-clearance deficit | −0.2 | −0.3 | Reward actual lift, including shallow missed lifts |
| Direct swing-cap penalty | −0.05 | −0.05 | Weak unloading guidance |
| Reference-grounded zero-cap penalty | 0 | 0 | Allow anticipatory unloading |
| Cap change | −0.15 | −0.15 | Retain temporal smoothing |

Measured swing load (−0.5), support deficit (−0.4), sole tracking (−0.4),
COM tracking (−0.25), completion and failure terms retain their existing values.
The usual lift metric still requires actual sole clearance and low measured
load; zero predicted caps alone do not qualify. These weights are initial
settings for testing, not validated optima.

## V1: Hybrid MPO

The implementation follows the sampled E-step and constrained M-step of
[Hybrid MPO](https://arxiv.org/abs/2001.00449): target-policy samples receive
softmax weights from Q values, then weighted maximum likelihood improves the
categorical and continuous policies. Learned positive dual variables control
the E-step temperature and separate categorical, mean and scale KL penalties.

Policy evaluation here uses **three-step TD with twin Q networks**, rather than
the paper's Retrace evaluator. Targets average four target-policy actions;
policy improvement samples twenty. Both target networks use Polyak updates.
No bootstrap crosses a failure or motion boundary into a reset state. Replay
contains actual decoded caps, observations, rewards and n-step discounts.
V1 retains the existing physical/reset domain randomization and sensor errors.

Defaults: 24 simulator steps per iteration, 16 learning updates of 256 replay
samples, 50,000 CPU replay transitions, 1,024-transition warmup. Policy and Q
networks each use two 256-unit hidden layers. These are configurable under
`agent.policy` and `agent.algorithm`.

## V2: automatic sequence search and distillation

Each group contains 16 simulator environments. All candidates reset to the
same reference frame with nominal physics and deterministic state readings.
The runner checks that their initial observations agree. It does not restore
arbitrary PhysX snapshots or assume arbitrary states are reproducibly branchable.
Training samples reference phases across clips, including frame-zero starts.

Cross-entropy search proposes pattern overrides and continuous residuals around
a frozen feedback policy over 64 control steps (1.28 s). Patterns are held over
four-step chunks; the student's feedback magnitudes remain active throughout.
Three rounds update proposals from the top four candidates. Every round
includes the unchanged student and the best previously found sequence.
Search uses discounted simulator rewards, including termination costs. A
candidate stops contributing rewards and labels at its first termination.

Only trajectories that improve on the unchanged student's return enter the
teacher replay. The student learns categorical decisions and active magnitudes
with supervised losses; repeated patterns become repeat-action targets. No
gradient through the simulator is required. Search candidates' completion/lift
metrics are labeled `SearchCandidates/`: **they are not student-policy success
rates**. Evaluate the exported student separately, without search at inference.

Defaults: 50,000 teacher frames in CPU replay and 32 distillation updates of 256
frames per search cycle. No improving teacher means no new labels. Multi-GPU
updates wait until every rank has some teacher data. The current paired-search
implementation rejects domain randomization and sensor/reset noise; adding
those requires matching perturbations across candidates first.

This is a practical CEM/search-and-distill implementation, not a reproduction
of a particular contact-planning paper. Short-window improvement does not
guarantee whole-motion success; distillation can also lose teacher performance.

## Compute, checkpoints and evaluation

With the same environment count, a default v2 iteration uses `3 × 64 = 192`
simulation steps per environment, versus v1's 24: **eight times the simulator
work per iteration**. V2 therefore defaults to 1,000 cycles, versus v1's 8,000
iterations, giving the same total simulator-step budget at equal environment
counts. Those iterations are different units of learning. Compare
wall time, total simulated steps and standalone physical lift—not iteration
numbers. Both deployed actors require one small network evaluation per control
step; v2 does not run search during evaluation or deployment. No speed or
success advantage over PPO is established by functional smoke tests.

Multi-GPU collection uses local replay, synchronized gradient updates and
globally merged observation statistics. Checkpoints include network/target
weights, dual variables, optimizers, counters, configuration and normalization.
Replay is omitted by default; resumed training warms replay again. Set
`agent.save_replay=true` to save the rank-zero replay as well. Resuming does not
restore simulator state, pending n-step trajectories or exact random sequences.
Resume with the saved policy and algorithm settings. Native checkpoints reject
mismatched learners or observation dimensions. ONNX exports embed normalization
and document the cap encoding and memory inputs.

Both learners print the familiar iteration block with throughput, collection/search
and learning times, method-specific losses, elapsed time, ETA, and physical FORCE
metrics. Missing measurements display `n/a`. V2 explicitly labels candidate
diagnostics so they cannot be mistaken for standalone student performance.

The native paths avoid redundant target-actor forwards, per-loss GPU-to-CPU
transfers and per-parameter gradient collectives. V2 preallocates candidate
trajectories and releases them between search rounds. Headless v2 training also
skips its unused critic observations; the saved layout and checkpoint format are
preserved. Explicit diagnostics, recorders and GUI paths retain all observation
groups. Periodic and final saves share a single export when they coincide.

Launch commands are in the [README](../README.md#force-v1-and-v2-new-learners).
For evaluation, first verify the selected run's saved motion directory and
the repaired NPZ hashes against its manifest. Pass that directory or a verified
subset explicitly, for example:

```bash
conda activate hybridmimic
export XDG_CACHE_HOME="$PWD/.cache"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp/1.5.0"
mkdir -p "$WARP_CACHE_PATH"
WANDB_API_KEY="$WANDB_API_KEY" python scripts/eval_force_motion_suite.py --task Tracking-WBC-FORCE-T1-v1 --checkpoint <latest-v1-checkpoint> --motions <verified-repaired-motion-directory> --output <new-result-directory>
```

Use v2's task and latest checkpoint for its student. Report completion, tracking,
and physical swing lift separately; distinguish trained from held-out motions.
A selected difficult subset cannot establish success across all training clips.
The target of over 50% physical lift requires a substantive training/evaluation
experiment; successful unit and smoke tests establish implementation behavior.

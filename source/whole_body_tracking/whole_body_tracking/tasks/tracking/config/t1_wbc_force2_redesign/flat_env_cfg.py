"""Reward redesign workspace sharing FORCE's controller, observations and sampler."""
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg
from whole_body_tracking.utils.force2_physical_rewards import PhysicalRewardCfg
from whole_body_tracking.utils.force_sampling import ForceSamplingCfg
from ..t1_wbc_force2.flat_env_cfg import T1WBCForceRandomizedEnvCfg, T1WBCForceEnvEvalCfg
from ..t1_wbc_force2.observations import reference_foot_height_difference_window
from .rewards_cfg import WBCForceRewardsCfg
from .reward_terms import reference_motion_complete
from .observations import reference_clearance_window


def configure_physical_rewards(cfg):
    cfg.rewards = WBCForceRewardsCfg()
    # The training runner uses rollout aggregates, not the legacy per-step log.
    cfg.actions.wbc_force.log_step_diagnostics = False
    # Physical terms are rates themselves; no inherited FORCE 2.5 multiplier.
    cfg.force_reward_rate = 1.
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.reference_clearance = ObservationTermCfg(
            func=reference_clearance_window, params={'offsets': (0, 1, 3, 5, 10)},
            history_length=0, scale=10.)
        group.reference_foot_height_difference = ObservationTermCfg(
            func=reference_foot_height_difference_window, params={'offsets': (0, 1, 3, 5, 10)},
            history_length=0, scale=10.)


@configclass
class T1WBCForce2EnvCfg(T1WBCForceRandomizedEnvCfg):
    physical_reward: PhysicalRewardCfg = PhysicalRewardCfg()
    force_sampling: ForceSamplingCfg = ForceSamplingCfg(length_weighted_after_iterations=5000)

    def __post_init__(self):
        super().__post_init__()
        # Parent setup creates FORCE rewards; replace them with our own terms.
        configure_physical_rewards(self)
        self.terminations.motion_complete.func = reference_motion_complete


@configclass
class T1WBCForce2EnvEvalCfg(T1WBCForceEnvEvalCfg):
    physical_reward: PhysicalRewardCfg = PhysicalRewardCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_physical_rewards(self)

from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg
from ..t1_wbc_force2.flat_env_cfg import (T1WBCForceEnvCfg, T1WBCForceRandomizedEnvCfg,
                                        T1WBCForceEnvEvalCfg)
from .observations import physical_contact_feedback, previous_cap_memory
from .motion import WBCForceSearchMotion


def configure_learning(cfg, method):
    cfg.force_learning_method = method
    # Reuse the exact bounded decoder and QP; the distribution is now hybrid.
    cfg.actions.wbc_force.controller.action_mapping = 'beta'
    cfg.actions.wbc_force.controller.learned_posture_gains = False
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.physical_contact_feedback = ObservationTermCfg(func=physical_contact_feedback)
        # Keep this LAST. The actor deliberately excludes it from normalization.
        group.previous_cap_memory = ObservationTermCfg(func=previous_cap_memory)
    cfg.rewards.swing_clearance.weight = -.2 if method == 'hybrid_mpo' else -.3
    cfg.rewards.swing_force.weight = -.05
    # Permit anticipatory unloading; measured support, balance and tracking
    # still penalize removing support at the wrong time.
    cfg.rewards.false_zero.weight = 0.
    cfg.rewards.action_change.weight = -.15


@configclass
class T1WBCForceMPOEnvCfg(T1WBCForceRandomizedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_learning(self, 'hybrid_mpo')


@configclass
class T1WBCForceMPOEvalCfg(T1WBCForceEnvEvalCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_learning(self, 'hybrid_mpo')


@configclass
class T1WBCForceSearchEnvCfg(T1WBCForceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_learning(self, 'search_distill')
        # Paired candidate scores require identical nominal resets/physics.
        self.commands.motion.class_type = WBCForceSearchMotion
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False


@configclass
class T1WBCForceSearchEvalCfg(T1WBCForceEnvEvalCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_learning(self, 'search_distill')

from isaaclab.utils import configclass
from ..t1_wbc_force2.flat_env_cfg import T1WBCForceRandomizedEnvCfg, T1WBCForceEnvEvalCfg


def configure_beta(cfg):
    cfg.actions.wbc_force.controller.action_mapping = 'beta'
    cfg.actions.wbc_force.controller.learned_posture_gains = False


@configclass
class T1WBCForceBetaEnvCfg(T1WBCForceRandomizedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_beta(self)


@configclass
class T1WBCForceBetaEnvEvalCfg(T1WBCForceEnvEvalCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_beta(self)

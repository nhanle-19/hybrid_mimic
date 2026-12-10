"""Start from current FORCE PPO settings, with a separate experiment directory."""
from isaaclab.utils import configclass
from ...t1_wbc_force2.agents.rsl_rl_ppo_cfg import ForcePPORunnerCfg


@configclass
class Force2PPORunnerCfg(ForcePPORunnerCfg):
    experiment_name = 'force2'

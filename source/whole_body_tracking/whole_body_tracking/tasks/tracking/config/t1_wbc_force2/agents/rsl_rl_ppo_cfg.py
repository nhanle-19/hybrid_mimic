from isaaclab.utils import configclass
import rsl_rl.modules
from whole_body_tracking.utils.bounded_actor_critic import BoundedMeanActorCritic
from whole_body_tracking.utils.fixed_std_actor_critic import FixedStdActorCritic
from whole_body_tracking.utils.force_ppo import ForceMeanRegularizationCfg
from ...t1_wbc_acc.agents.rsl_rl_ppo_cfg import T1WBCACCPPORunnerCfg


# This RSL-RL version resolves policy names in its runner's rsl_rl namespace.
# Loading the task config registers the class for training and every play script.
rsl_rl.modules.BoundedMeanActorCritic = BoundedMeanActorCritic
rsl_rl.modules.FixedStdActorCritic = FixedStdActorCritic


@configclass
class ForcePPORunnerCfg(T1WBCACCPPORunnerCfg):
    """Gaussian FORCE v0, separated from the Beta FORCE v1 experiment."""
    experiment_name = 'force'
    policy = T1WBCACCPPORunnerCfg().policy.replace(
        class_name='rsl_rl.modules.FixedStdActorCritic', init_noise_std=1.0, noise_std_type='scalar')
    force_mean_regularization: ForceMeanRegularizationCfg = ForceMeanRegularizationCfg(coefficient=0.)

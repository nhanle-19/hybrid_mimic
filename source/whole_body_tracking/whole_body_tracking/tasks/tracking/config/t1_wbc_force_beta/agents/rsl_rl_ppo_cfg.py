import rsl_rl.modules
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg
from whole_body_tracking.utils.beta_actor_critic import BetaActorCritic
from ...t1_wbc_force2.agents.rsl_rl_ppo_cfg import ForcePPORunnerCfg


rsl_rl.modules.BetaActorCritic = BetaActorCritic


@configclass
class BetaPolicyCfg(RslRlPpoActorCriticCfg):
    class_name = 'rsl_rl.modules.BetaActorCritic'
    initial_concentration: float = 1.1
    max_concentration: float = 1000.


@configclass
class ForceBetaPPORunnerCfg(ForcePPORunnerCfg):
    experiment_name = 'force_beta'
    policy = BetaPolicyCfg(
        actor_hidden_dims=[1024, 512, 256, 256], critic_hidden_dims=[1024, 512, 256, 256],
        activation='elu', init_noise_std=1.,
    )
    # Unlike v0's fixed Gaussian noise, Beta entropy is trainable. Keep its
    # incentive weak so rewarding zero caps can concentrate samples near zero.
    algorithm = ForcePPORunnerCfg().algorithm.replace(entropy_coef=0.001)

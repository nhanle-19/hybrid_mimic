"""FORCE2 reward redesign; preserve all existing FORCE/FORCE2 v0 tasks."""
import gymnasium as gym
from . import flat_env_cfg


for task_id, cfg in [
    ('Tracking-WBC-FORCE2-T1-v1', flat_env_cfg.T1WBCForce2EnvCfg),
    ('Tracking-WBC-FORCE2-T1-Eval-v1', flat_env_cfg.T1WBCForce2EnvEvalCfg),
]:
    gym.register(
        id=task_id, entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={'env_cfg_entry_point': cfg,
                'rsl_rl_cfg_entry_point': f'{__name__}.agents.rsl_rl_ppo_cfg:Force2PPORunnerCfg'},
    )

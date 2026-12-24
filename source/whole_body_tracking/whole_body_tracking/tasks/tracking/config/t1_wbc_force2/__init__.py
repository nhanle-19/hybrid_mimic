import gymnasium as gym
from . import flat_env_cfg

# FORCE v0: full domain randomization and
# fixed posture gains. Evaluation uses the matching nominal environment.
for task_id, cfg in [('Tracking-WBC-FORCE-T1-v0', flat_env_cfg.T1WBCForceRandomizedEnvCfg),
                     ('Tracking-WBC-FORCE-T1-Eval-v0', flat_env_cfg.T1WBCForceEnvEvalCfg)]:
    gym.register(id=task_id, entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
                 kwargs={'env_cfg_entry_point': cfg,
                         'rsl_rl_cfg_entry_point': f'{__name__}.agents.rsl_rl_ppo_cfg:ForcePPORunnerCfg'})

# FORCE2 task IDs are retired. This package still supplies shared FORCE code.

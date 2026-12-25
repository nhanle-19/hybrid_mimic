"""FORCE v1 Hybrid MPO and v2 automatic sequence search/distillation."""
import gymnasium as gym
from . import flat_env_cfg

for version, train, evaluate, runner in (
    (1, flat_env_cfg.T1WBCForceMPOEnvCfg, flat_env_cfg.T1WBCForceMPOEvalCfg, 'ForceMPORunnerCfg'),
    (2, flat_env_cfg.T1WBCForceSearchEnvCfg, flat_env_cfg.T1WBCForceSearchEvalCfg, 'ForceSearchRunnerCfg'),
):
    for suffix, cfg in (('', train), ('-Eval', evaluate)):
        gym.register(id=f'Tracking-WBC-FORCE-T1{suffix}-v{version}',
                     entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
                     kwargs={'env_cfg_entry_point': cfg,
                             'rsl_rl_cfg_entry_point': f'{__name__}.agents.runner_cfg:{runner}'})

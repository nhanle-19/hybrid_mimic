"""Public task routing and method-specific configuration isolation."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import torch

from isaaclab.utils import configclass

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/t1_wbc_force_learning'


def definitions(path, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, str(path), 'exec'), namespace)


def test_method_configs_and_registrations_preserve_base():
    class Base:
        def __init__(self):
            self.actions = NS(wbc_force=NS(controller=NS(action_mapping='sigmoid', learned_posture_gains=False)))
            self.observations = NS(policy=NS(enable_corruption=True), critic=NS(enable_corruption=False))
            self.rewards = NS(swing_clearance=NS(weight=0), swing_force=NS(weight=-.1),
                              false_zero=NS(weight=-.1), action_change=NS(weight=-.15))
            self.commands = NS(motion=NS(class_type=object))
        def __post_init__(self):
            pass
    scope = dict(configclass=lambda cls: cls, ObservationTermCfg=NS, T1WBCForceEnvCfg=Base,
                 T1WBCForceRandomizedEnvCfg=Base, T1WBCForceEnvEvalCfg=Base,
                 physical_contact_feedback=lambda _: None, previous_cap_memory=lambda _: None,
                 WBCForceSearchMotion=type('SearchMotion', (), {}))
    definitions(CONFIG/'flat_env_cfg.py', scope)
    mpo, search, base = (scope['T1WBCForceMPOEnvCfg'](), scope['T1WBCForceSearchEnvCfg'](), Base())
    mpo.__post_init__()
    search.__post_init__()
    assert base.actions.wbc_force.controller.action_mapping == 'sigmoid'
    assert base.rewards.swing_clearance.weight == 0
    for cfg in (mpo, search):
        assert cfg.actions.wbc_force.controller.action_mapping == 'beta'
        assert list(vars(cfg.observations.policy))[-1] == 'previous_cap_memory'
        assert cfg.rewards.action_change.weight == -.15 and cfg.rewards.false_zero.weight == 0
    assert mpo.rewards.swing_clearance.weight == -.2
    assert search.rewards.swing_clearance.weight == -.3
    assert not search.observations.policy.enable_corruption
    registry = {}
    definitions(CONFIG/'__init__.py', dict(__name__='learning', flat_env_cfg=NS(**scope),
        gym=NS(register=lambda **kwargs: registry.update({kwargs['id']: kwargs['kwargs']}))))
    assert set(registry) == {'Tracking-WBC-FORCE-T1-v1', 'Tracking-WBC-FORCE-T1-Eval-v1',
                             'Tracking-WBC-FORCE-T1-v2', 'Tracking-WBC-FORCE-T1-Eval-v2'}
    assert registry['Tracking-WBC-FORCE-T1-v1']['rsl_rl_cfg_entry_point'].endswith('ForceMPORunnerCfg')
    assert registry['Tracking-WBC-FORCE-T1-v2']['rsl_rl_cfg_entry_point'].endswith('ForceSearchRunnerCfg')


def test_native_configs_are_complete_and_independent():
    scope = dict(configclass=configclass)
    definitions(CONFIG/'agents/runner_cfg.py', scope)
    mpo, search = scope['ForceMPORunnerCfg'](), scope['ForceSearchRunnerCfg']()
    mpo.validate()
    search.validate()
    assert mpo.learner == 'hybrid_mpo' and search.learner == 'search_distill'
    assert mpo.algorithm.class_name == 'HybridMPO'
    assert search.algorithm.class_name == 'SearchDistillation'
    assert mpo.logger == search.logger == 'wandb'
    assert mpo.wandb_project == search.wandb_project == 'hybrid_mimic'
    assert search.max_iterations*search.algorithm.rounds*search.algorithm.horizon == mpo.max_iterations*mpo.num_steps_per_env
    search.policy.hidden_dims[0] = 1
    assert mpo.policy.hidden_dims == [256, 256]


def test_reset_has_no_previous_interval_load():
    action = NS(dynamics=NS(mass=torch.tensor([2.]), gravity=torch.tensor([0., 0., -10.])),
                cfg=NS(controller=NS(ground_height=0.)))
    history = torch.zeros(2, 10, 1, 1, 3)
    history[..., 2] = 40.
    env = NS(command_manager=NS(get_term=lambda _: None), action_manager=NS(get_term=lambda _: action),
             scene=NS(sensors={f'{side}_foot_ground_contact': NS(data=NS(force_matrix_w_history=history))
                               for side in ('left', 'right')}), episode_length_buf=torch.tensor([0, 1]))
    scope = dict(torch=torch, _reference_tracking_geometry=lambda *args: (None, None, None, None, None),
                 _actual_tracking_geometry=lambda *args: (torch.zeros(2, 3), torch.full((2, 2, 4, 3), .01)))
    definitions(CONFIG/'observations.py', scope)
    values = scope['physical_contact_feedback'](env)
    torch.testing.assert_close(values[:, :2], torch.full((2, 2), .01))
    torch.testing.assert_close(values[:, 2:], torch.tensor([[0., 0.], [2., 2.]]))

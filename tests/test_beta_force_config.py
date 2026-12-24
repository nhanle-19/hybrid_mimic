"""Validate real configclass inheritance and public task/launcher contracts."""
import argparse
import ast
import importlib.util
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/whole_body_tracking/whole_body_tracking'
CONFIG = SOURCE/'tasks/tracking/config'
sys.path.insert(0, str(SOURCE/'utils'))


def execute_definitions(path, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, str(path), 'exec'), namespace)


def test_real_isaac_policy_configs_are_separate_and_complete(monkeypatch):
    from isaaclab.utils import configclass
    import rsl_rl.modules
    from beta_actor_critic import BetaActorCritic
    from bounded_actor_critic import BoundedMeanActorCritic
    from fixed_std_actor_critic import FixedStdActorCritic
    from force_ppo import ForceMeanRegularizationCfg
    root = Path(importlib.util.find_spec('isaaclab_rl').submodule_search_locations[0])/'rsl_rl'
    # Load the installed configuration API without its simulator vector wrapper.
    package = ModuleType('beta_test_isaac_cfg')
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ('rnd_cfg', 'symmetry_cfg', 'rl_cfg'):
        spec = importlib.util.spec_from_file_location(package.__name__+'.'+name, root/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    namespace = dict(vars(module), configclass=configclass, rsl_rl=rsl_rl,
                     BetaActorCritic=BetaActorCritic, BoundedMeanActorCritic=BoundedMeanActorCritic,
                     FixedStdActorCritic=FixedStdActorCritic, ForceMeanRegularizationCfg=ForceMeanRegularizationCfg)
    for folder in ('t1', 't1_wbc_acc', 't1_wbc_force2', 't1_wbc_force_beta'):
        execute_definitions(CONFIG/folder/'agents/rsl_rl_ppo_cfg.py', namespace)
    old, new = namespace['ForcePPORunnerCfg'](), namespace['ForceBetaPPORunnerCfg']()
    old.validate()
    new.validate()
    assert old.experiment_name == 'force' and new.experiment_name == 'force_beta'
    assert old.policy.class_name.endswith('FixedStdActorCritic')
    assert new.policy.class_name.endswith('BetaActorCritic')
    assert new.logger == 'wandb' and new.wandb_project == 'hybrid_mimic'
    assert new.force_mean_regularization.coefficient == 0.
    assert new.algorithm.entropy_coef == .001 and old.algorithm.entropy_coef == .005
    settings = new.policy.to_dict()
    settings.pop('class_name')
    settings.update(actor_hidden_dims=[16], critic_hidden_dims=[16])
    actor = BetaActorCritic(3, 3, 8, **settings)
    assert actor.num_actions == 8


def test_registration_and_beta_config_preserve_shared_v0(monkeypatch):
    from isaaclab.utils import configclass
    @configclass
    class Base:
        actions = NS(wbc_force=NS(controller=NS(action_mapping='sigmoid', learned_posture_gains=False)))
        def __post_init__(self):
            self.parent_initialized = True
    namespace = dict(configclass=configclass, T1WBCForceRandomizedEnvCfg=Base, T1WBCForceEnvEvalCfg=Base)
    execute_definitions(CONFIG/'t1_wbc_force_beta/flat_env_cfg.py', namespace)
    for name in ('T1WBCForceBetaEnvCfg', 'T1WBCForceBetaEnvEvalCfg'):
        cfg = namespace[name]()
        assert cfg.parent_initialized
        assert cfg.actions.wbc_force.controller.action_mapping == 'beta'
    assert Base().actions.wbc_force.controller.action_mapping == 'sigmoid'
    registry = {}
    def register(**kwargs):
        registry[kwargs['id']] = kwargs['kwargs']
    module = NS(**namespace)
    for name in ('T1WBCForceRandomizedEnvCfg', 'T1WBCForceEnvEvalCfg'):
        setattr(module, name, Base)
    for folder in ('t1_wbc_force2', 't1_wbc_force2_redesign', 't1_wbc_force_beta'):
        execute_definitions(CONFIG/folder/'__init__.py',
                            dict(__name__=folder, gym=NS(register=register), flat_env_cfg=module))
    assert set(registry) == {'Tracking-WBC-FORCE-T1-v0', 'Tracking-WBC-FORCE-T1-Eval-v0',
                             'Tracking-WBC-FORCE-T1-v1', 'Tracking-WBC-FORCE-T1-Eval-v1'}
    assert registry['Tracking-WBC-FORCE-T1-v1']['env_cfg_entry_point'] is namespace['T1WBCForceBetaEnvCfg']


def test_beta_launcher_selects_v1_wandb_and_allows_overrides():
    command = subprocess.check_output(['bash', str(ROOT/'scripts/train_force_beta.sh'), '--dry-run'], text=True)
    parser = argparse.ArgumentParser()
    for flag in ('task', 'run_name', 'logger', 'log_project_name', 'device'):
        parser.add_argument('--'+flag)
    args, _ = parser.parse_known_args(shlex.split(command)[2:])
    assert args.task == 'Tracking-WBC-FORCE-T1-v1'
    assert args.logger == 'wandb' and args.log_project_name == 'hybrid_mimic'
    assert args.device == 'cuda:0' and args.run_name.startswith('force_beta_')
    assert 'agent.resume=false' in command and 'env.rewards.action_change.weight=-0.15' in command
    assert not (ROOT/'scripts/train_force2.sh').exists()


@pytest.mark.parametrize('mapping', ['sigmoid', 'beta'])
def test_evaluator_rejects_wrong_checkpoint_action_mapping(mapping):
    import math
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'configure_checkpoint_feedback')
    namespace = dict(math=math)
    exec(compile(ast.Module(body=[helper], type_ignores=[]), '<checkpoint>', 'exec'), namespace)
    restore = namespace[helper.name]
    controller = NS(action_mapping=mapping)
    saved = dict(com_position_gain=0., pelvis_weight=5., action_mapping=mapping)
    restore(controller, saved)
    saved['action_mapping'] = 'sigmoid' if mapping == 'beta' else 'beta'
    with pytest.raises(ValueError, match='action mapping differs'):
        restore(controller, saved)

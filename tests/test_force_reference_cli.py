"""Exercise reference selection and checkpoint restoration without Isaac Sim."""
import argparse
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_MODULE = 'whole_body_tracking.tasks.tracking.config.t1_wbc_force2.observations'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = load('force_reference_cli', ROOT/'scripts/rsl_rl/cli_args.py')


@pytest.fixture
def observations(monkeypatch):
    module = load(REFERENCE_MODULE, ROOT/'source/whole_body_tracking'/
                  'whole_body_tracking/tasks/tracking/config/t1_wbc_force2/observations.py')
    monkeypatch.setitem(sys.modules, REFERENCE_MODULE, module)
    return module


class Group(NS):
    def to_dict(self):
        return {key: vars(value).copy() for key, value in vars(self).items()}


def config(observations):
    return NS(observations=NS(**{
        name: Group(reference=NS(func=observations.reference_window,
                                params={'offsets': (0, 1, 3, 5, 10)}, history_length=0),
                    reference_momentum=NS(func=observations.reference_momentum_window,
                                          params={'offsets': (0, 1, 3, 5, 10)}, history_length=0),
                    reference_foot_height_difference=NS(func=observations.reference_foot_height_difference_window,
                        params={'offsets': (0, 1, 3, 5, 10)}, history_length=0, scale=10.),
                    actual_state=NS(history_length=5))
        for name in ('policy', 'critic')}))


@pytest.mark.parametrize('mode', [None, 'points', 'full'])
def test_cli_selects_both_networks_and_preserves_other_observation_settings(observations, mode):
    parser = argparse.ArgumentParser()
    cli.add_reference_args(parser)
    args = parser.parse_args([] if mode is None else ['--reference_mode', mode])
    cfg = config(observations)
    before = {name: group.to_dict() for name, group in vars(cfg.observations).items()}
    cli.update_reference_cfg(cfg, args)
    function = observations.full_reference_window if mode == 'full' else observations.reference_window
    for name, group in vars(cfg.observations).items():
        before[name]['reference']['func'] = function
        assert group.to_dict() == before[name]
    observations.configure_reference_mode(cfg, 'points')
    assert cfg.observations.policy.reference.func is observations.reference_window
    assert cfg.observations.critic.reference.func is observations.reference_window


def test_cli_rejects_invalid_mode_and_incompatible_tasks_before_mutating(observations):
    parser = argparse.ArgumentParser()
    cli.add_reference_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(['--reference_mode', 'unknown'])
    cfg = config(observations)
    cfg.observations.critic.reference.func = object()
    with pytest.raises(ValueError, match='requires the current FORCE/FORCE2'):
        cli.update_reference_cfg(cfg, parser.parse_args(['--reference_mode', 'full']))
    assert cfg.observations.policy.reference.func is observations.reference_window
    # No flag leaves other task layouts untouched.
    cli.update_reference_cfg(NS(), parser.parse_args([]))


@pytest.fixture
def evaluation_helpers():
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in ('normalized', 'configure_checkpoint_observations')]
    namespace = {}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), '<checkpoint_reference>', 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('mode', ['points', 'full'])
@pytest.mark.parametrize('has_momentum', [False, True])
@pytest.mark.parametrize('has_height_difference', [False, True])
def test_evaluator_restores_saved_reference_mode_and_checks_other_fields(observations, evaluation_helpers,
                                                                       mode, has_momentum, has_height_difference):
    training = config(observations)
    observations.configure_reference_mode(training, mode)
    saved = {'observations': {name: group.to_dict() for name, group in vars(training.observations).items()}}
    if not has_momentum:
        for group in saved['observations'].values():
            group.pop('reference_momentum')
    if not has_height_difference:
        for group in saved['observations'].values():
            group.pop('reference_foot_height_difference')
    # The evaluator reads string scalars from BaseLoader, not Python callables.
    saved = yaml.load(yaml.safe_dump(evaluation_helpers['normalized'](saved)), Loader=yaml.BaseLoader)
    configure = evaluation_helpers['configure_checkpoint_observations']
    cfg = config(observations)
    configure(cfg, saved)
    configure(cfg, saved)
    for name, group in vars(cfg.observations).items():
        assert group.reference.func is getattr(training.observations, name).reference.func
        assert hasattr(group, 'reference_momentum') == has_momentum
        assert hasattr(group, 'reference_foot_height_difference') == has_height_difference

    cfg = config(observations)
    cfg.observations.critic.reference.params = {'offsets': (0, 1)}
    with pytest.raises(ValueError, match='observations differ: critic'):
        configure(cfg, saved)
    for group in vars(cfg.observations).values():
        assert group.reference.func is observations.reference_window
        assert hasattr(group, 'reference_momentum')  # No partial updates on failure.
        assert hasattr(group, 'reference_foot_height_difference')


@pytest.mark.parametrize('mismatch', ['missing', 'scale', 'offsets'])
def test_evaluator_rejects_incompatible_height_difference(observations, evaluation_helpers, mismatch):
    cfg = config(observations)
    saved = {'observations': {name: group.to_dict() for name, group in vars(cfg.observations).items()}}
    group = cfg.observations.policy
    if mismatch == 'missing':
        del group.reference_foot_height_difference
    elif mismatch == 'scale':
        group.reference_foot_height_difference.scale = 1.
    else:
        group.reference_foot_height_difference.params = {'offsets': (0, 1)}
    with pytest.raises(ValueError, match='observations differ: policy'):
        evaluation_helpers['configure_checkpoint_observations'](cfg, saved)

"""Compare FORCE's telemetry-free managers against installed Isaac Lab code."""
import ast
import __future__
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('force_training_runtime',
    ROOT/'source/whole_body_tracking/whole_body_tracking/utils/force_training_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def installed_manager(name):
    spec = importlib.util.find_spec('isaaclab')
    if spec is None or spec.origin is None:
        pytest.skip('Isaac Lab source is required for manager parity')
    filename = {'RewardManager': 'reward_manager.py', 'TerminationManager': 'termination_manager.py',
                'ObservationManager': 'observation_manager.py'}[name]
    path = Path(spec.origin).parent/'managers'/filename
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('compute', 'reset', 'get_term')]
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


@pytest.fixture
def managers(monkeypatch):
    reward, termination = installed_manager('RewardManager'), installed_manager('TerminationManager')
    module = ModuleType('isaaclab.managers')
    module.RewardManager, module.TerminationManager = reward, termination
    monkeypatch.setitem(sys.modules, 'isaaclab.managers', module)
    return reward, termination


def environment(managers):
    reward, termination = (cls() for cls in managers)
    env = NS(cfg=NS(actions=NS(wbc_force=NS(record_diagnostics=False, log_step_diagnostics=False))),
             sim=NS(has_gui=lambda: False), recorder_manager=NS(active_terms=[]),
             reward_manager=reward, termination_manager=termination,
             _wbc_force_metrics=object(), max_episode_length_s=10., tick=0)
    reward._env = env
    class Reward:
        def __init__(self):
            self.calls = 0
            self.resets = []
            self.state = torch.arange(6, dtype=torch.float32)*.13

        def __call__(self, env, offset):
            self.calls += 1
            self.state += .07
            return self.state+offset

        def reset(self, env_ids):
            self.resets.append(torch.arange(6)[env_ids].tolist())
            self.state[env_ids] = 0.

    terms = [Reward(), Reward()]
    disabled = lambda *_: pytest.fail('Zero-weight reward was evaluated')
    reward._term_names = ['positive', 'disabled', 'negative']
    reward._term_cfgs = [NS(func=terms[0], weight=.37, params={'offset': .17}),
                         NS(func=disabled, weight=0., params={}),
                         NS(func=terms[1], weight=-1.13, params={'offset': -.19})]
    reward._class_term_cfgs = [reward._term_cfgs[0], reward._term_cfgs[2]]
    reward._reward_buf = torch.zeros(6)
    reward._step_reward = torch.zeros(6, 3)
    reward._episode_sums = {name: torch.zeros(6) for name in reward._term_names}
    termination._env = env
    termination._term_names = ['failure', 'boundary']
    termination._term_name_to_term_idx = {'failure': 0, 'boundary': 1}
    termination._term_cfgs = [
        NS(func=lambda env: (torch.arange(6)+env.tick)%3 == 0, params={}, time_out=False),
        NS(func=lambda env: (torch.arange(6)+env.tick)%4 == 0, params={}, time_out=True)]
    termination._class_term_cfgs = [NS(func=Reward())]
    termination._truncated_buf = torch.zeros(6, dtype=torch.bool)
    termination._terminated_buf = torch.zeros(6, dtype=torch.bool)
    # Isaac Lab 2.2 keeps a dict; newer releases pack terms into a tensor.
    termination._term_dones = (torch.zeros(6, 2, dtype=torch.bool)
        if '_term_name_to_term_idx' in termination.get_term.__func__.__code__.co_names
        else {name: torch.zeros(6, dtype=torch.bool) for name in termination._term_names})
    termination._last_episode_dones = torch.zeros(6, 2, dtype=torch.bool)
    return env


def test_rewards_termination_flags_and_stateful_partial_resets_match_isaac(managers):
    original, optimized = environment(managers), environment(managers)
    assert runtime.disable_unused_force_episode_logs(optimized)
    assert not runtime.disable_unused_force_episode_logs(NS(cfg=NS(actions=NS())))
    for tick in range(7):
        original.tick = optimized.tick = tick
        r0 = original.reward_manager.compute(.02).clone()
        r1 = optimized.reward_manager.compute(.02).clone()
        torch.testing.assert_close(r1, r0, atol=0, rtol=0)
        torch.testing.assert_close(optimized.termination_manager.compute(), original.termination_manager.compute())
        for name in ('_truncated_buf', '_terminated_buf', '_term_dones'):
            torch.testing.assert_close(getattr(optimized.termination_manager, name),
                                       getattr(original.termination_manager, name))
        for name in original.termination_manager._term_names:
            torch.testing.assert_close(optimized.termination_manager.get_term(name),
                                       original.termination_manager.get_term(name))
        ids = None if tick == 6 else torch.tensor([tick%6])
        for name in ('reward_manager', 'termination_manager'):
            a, b = getattr(original, name), getattr(optimized, name)
            assert a.reset(ids)
            assert b.reset(ids) == {}
            for ca, cb in zip(a._class_term_cfgs, b._class_term_cfgs):
                assert ca.func.resets == cb.func.resets
                assert ca.func.calls == cb.func.calls
                torch.testing.assert_close(ca.func.state, cb.func.state, atol=0, rtol=0)
    assert optimized.reward_manager._step_reward.count_nonzero() == 0
    assert all(x.count_nonzero() == 0 for x in optimized.reward_manager._episode_sums.values())


@pytest.mark.parametrize('mode', ['recording', 'step_logs', 'gui', 'recorder', 'no_force_metrics', 'custom_manager'])
def test_installation_keeps_explicit_diagnostics_and_custom_managers(managers, mode):
    env = environment(managers)
    if mode == 'recording':
        env.cfg.actions.wbc_force.record_diagnostics = True
    elif mode == 'step_logs':
        env.cfg.actions.wbc_force.log_step_diagnostics = True
    elif mode == 'gui':
        env.sim.has_gui = lambda: True
    elif mode == 'recorder':
        env.recorder_manager.active_terms = ['trajectory']
    elif mode == 'no_force_metrics':
        del env._wbc_force_metrics
    else:
        class CustomRewardManager(managers[0]):
            pass
        env.reward_manager.__class__ = CustomRewardManager
    before = env.reward_manager.compute.__func__, env.termination_manager.compute.__func__
    assert not runtime.disable_unused_force_episode_logs(env)
    assert before == (env.reward_manager.compute.__func__, env.termination_manager.compute.__func__)


def test_search_skips_critic_computation_but_preserves_policy_history_and_layout(monkeypatch):
    manager_type = installed_manager('ObservationManager')
    module = ModuleType('isaaclab.managers')
    module.ObservationManager = manager_type
    monkeypatch.setitem(sys.modules, 'isaaclab.managers', module)
    def manager():
        result = manager_type()
        result._group_obs_term_names = result.active_terms = {'policy': ['state'], 'critic': ['privileged']}
        result.calls, result.histories = [], dict(policy=0, critic=0)
        def compute(group, update_history=False):
            result.calls.append(group)
            result.histories[group] += int(update_history)
            return torch.tensor([result.histories[group]])
        result.compute_group = compute
        return result
    original, optimized = manager(), manager()
    env = NS(cfg=NS(force_learning_method='search_distill', actions=NS(wbc_force=NS(record_diagnostics=False))),
             sim=NS(has_gui=lambda: False), recorder_manager=NS(active_terms=[]), observation_manager=optimized)
    assert runtime.disable_unused_search_critic(env)
    for update in (False, True, False, True):
        expected, actual = original.compute(update), optimized.compute(update)
        assert set(actual) == {'policy'}
        torch.testing.assert_close(actual['policy'], expected['policy'])
    assert optimized.calls == ['policy']*4
    assert optimized.active_terms == original.active_terms
    assert optimized._obs_buffer['policy'] is actual['policy']
    for method, diagnostics, gui, recorder in (
        ('hybrid_mpo', False, False, []), ('search_distill', True, False, []),
        ('search_distill', False, True, []), ('search_distill', False, False, ['record']),
    ):
        env.cfg.force_learning_method = method
        env.cfg.actions.wbc_force.record_diagnostics = diagnostics
        env.sim.has_gui = lambda: gui
        env.recorder_manager.active_terms = recorder
        env.observation_manager = manager()
        assert not runtime.disable_unused_search_critic(env)

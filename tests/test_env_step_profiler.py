"""Bounded profiling must preserve steps, restore methods, and survive errors."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'env_step_profiler_test',
    ROOT / 'source/whole_body_tracking/whole_body_tracking/utils/env_step_profiler.py',
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def noop(*args, **kwargs):
    pass


class Command:
    cfg = NS(motion_file='fixture.npz', start_from_beginning_probability=0.)
    motion = NS(num_clips=1, time_step_total=100)
    _adaptive_sampling = staticmethod(noop)
    _update_metrics = staticmethod(noop)
    _update_command = staticmethod(noop)

    def _resample_command(self):
        self._adaptive_sampling()


class Environment:
    device = 'cpu'
    num_envs = 1
    cfg = NS(sim=NS(dt=.002), decimation=10)

    def __init__(self):
        self.calls = 0
        self.command = Command()
        self.action_manager = NS(process_action=noop, apply_action=noop)
        self.scene = NS(write_data_to_sim=noop, update=noop, sensors={})
        self.sim = NS(step=noop, forward=noop, render=noop, has_gui=lambda: False,
                      has_rtx_sensors=lambda: False)
        self.command_manager = NS(get_term=lambda name: self.command,
                                  compute=lambda: self.command._resample_command())
        self.termination_manager = NS(compute=noop)
        self.reward_manager = NS(compute=noop)
        self.observation_manager = NS(compute=noop)
        self.event_manager = NS(apply=noop)

    def _reset_idx(self):
        self.command._resample_command()

    def step(self, action):
        self.calls += 1
        self.sim.step()
        self._reset_idx()
        self.command_manager.compute()
        if action == 'raise':
            raise RuntimeError('environment error')
        return action, self.calls


def test_profile_is_bounded_preserves_results_and_restores_methods(tmp_path):
    env = Environment()
    original_step, original_physics = env.step, env.sim.step
    original_reset = env.command._resample_command
    output = tmp_path / 'profile.json'
    profiler = module.EnvStepProfiler(env, output, steps=2, warmup_steps=1)
    for i in range(4):
        assert env.step(i) == (i, i + 1)
        assert not output.exists()
    assert env.step(4) == (4, 5)
    assert env.step == original_step
    assert env.sim.step == original_physics
    assert env.command._resample_command == original_reset
    report = json.loads(output.read_text())
    assert report['metadata']['num_envs'] == 1
    assert report['stages']['physics']['calls'] == 2
    assert report['stages']['motion_resample_command']['calls'] == 4
    for row in report['stages'].values():
        assert 0 <= row['exclusive_seconds'] <= row['seconds']
    assert env.step(5) == (5, 6)
    assert profiler.step_count == 5
    assert not profiler.originals


def test_profile_restores_methods_when_environment_raises(tmp_path):
    env = Environment()
    original_step, original_physics = env.step, env.sim.step
    module.EnvStepProfiler(env, tmp_path / 'profile.json', steps=1, warmup_steps=0)
    env.step('baseline')
    with pytest.raises(RuntimeError, match='environment error'):
        env.step('raise')
    assert env.step == original_step
    assert env.sim.step == original_physics
    assert not (tmp_path / 'profile.json').exists()

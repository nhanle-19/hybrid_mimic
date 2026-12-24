"""Clip-length schedule and its integration with the existing FORCE sampler."""
import ast
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'
spec = importlib.util.spec_from_file_location('force_sampling_test_module', SOURCE/'utils/force_sampling.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Config, probabilities = module.ForceSamplingCfg, module.clip_sampling_probabilities


@pytest.mark.parametrize('iteration,expected,weighted', [
    (0, [.5, .5], False), (2999, [.5, .5], False),
    (3000, [1/11, 10/11], True), (7999, [1/11, 10/11], True)])
def test_exact_switch_and_length_ratio(iteration, expected, weighted):
    p, actual = probabilities([100, 1000], iteration, Config())
    assert p.tolist() == pytest.approx(expected)
    assert actual == weighted


def test_disable_and_immediate_switch_and_single_clip():
    assert probabilities([1, 10], 9000, Config(enabled=False))[0].tolist() == [.5, .5]
    assert probabilities([1, 10], 0, Config(length_weighted_after_iterations=0))[0].tolist() == pytest.approx([1/11, 10/11])
    assert probabilities([1], 3000, Config())[0].tolist() == [1.]


@pytest.mark.parametrize('lengths,iteration,threshold', [
    ([], 0, 3000), ([0, 1], 0, 3000), ([float('nan')], 0, 3000),
    ([1], -1, 3000), ([1], 2.5, 3000), ([1], True, 3000),
    ([1], 0, -1), ([1], 0, 1.5), ([1], 0, False)])
def test_invalid_schedule_rejected(lengths, iteration, threshold):
    with pytest.raises(ValueError): probabilities(lengths, iteration, Config(length_weighted_after_iterations=threshold))


def motion_class(motion):
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2/motion.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))

    class Parent:
        def __init__(self, cfg, env):
            self.cfg, self._env, self.motion, self.device = cfg, env, motion, 'cpu'
            self.kernel = torch.ones(1)
            self.time_steps = torch.zeros(env.num_envs, dtype=torch.long)
            self.bin_count = int(motion.time_step_total*env.step_dt)+1
            self.bin_failed_count = torch.zeros(self.bin_count)
            self._current_bin_failed = torch.zeros(self.bin_count)
            self.metrics = {k: torch.zeros(env.num_envs) for k in
                            ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin')}

        def _update_command(self):
            self.time_steps += 1

        def _update_metrics(self):
            self.tracking_metrics_updated = True

        def _update_relative_reference(self):
            self.relative_reference_updated = True

    from test_wbc_force_learning import sampling_method
    Parent._adaptive_sampling = sampling_method()

    namespace = dict(WBCACCTrainingMotion=Parent, torch=torch, math=math, os=os,
                     ForceSamplingCfg=Config, clip_sampling_probabilities=probabilities)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<force2_motion>', 'exec'), namespace)
    return namespace['WBCForceTrainingMotion']


@pytest.mark.parametrize('iteration,expected_long', [(2999, .5), (3000, 10/11)])
def test_real_sampler_clip_weights_survive_phase_failure_imbalance(tmp_path, iteration, expected_long):
    from test_motion_library import write_clip, library
    write_clip(tmp_path/'a.npz', 100)
    write_clip(tmp_path/'b.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    count = 40000
    env = NS(num_envs=count, step_dt=.02, cfg=NS(force_sampling=Config()),
             termination_manager=NS(terminated=torch.zeros(count, dtype=torch.bool)))
    command = motion_class(motion)(cfg, env)
    command.bin_failed_count[-1] = 1.e6
    history = command.bin_failed_count.clone()
    command.set_sampling_iteration(iteration)
    torch.manual_seed(42)
    command._adaptive_sampling(torch.arange(count))
    clips = motion.frame_clip_ids[command.time_steps]
    assert clips.double().mean().item() == pytest.approx(expected_long, abs=.015)
    torch.testing.assert_close(command.bin_failed_count, history)
    for clip in (0, 1):
        local = command.time_steps[clips == clip]-motion.clip_starts[clip]
        assert (local == 0).double().mean().item() == pytest.approx(.2, abs=.025)
        assert ((local >= 0) & (local < motion.clip_lengths[clip]-1)).all()
    command.time_steps = torch.tensor([99, 1099, 100, 0])
    env.episode_length_buf = torch.tensor([10, 10, 0, 0])
    command._update_command()
    assert command.time_steps.tolist() == [99, 1099, 100, 0]


def test_warmup_preserves_original_sampling_exactly(tmp_path):
    from test_motion_library import write_clip, library, motion_class as original_class
    write_clip(tmp_path/'a.npz', 100)
    write_clip(tmp_path/'b.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    env = NS(num_envs=20000, step_dt=.02, cfg=NS(force_sampling=Config()),
             termination_manager=NS(terminated=torch.zeros(20000, dtype=torch.bool)))
    original, updated = original_class(motion)(cfg, env), motion_class(motion)(cfg, env)
    for command in (original, updated):
        command.bin_failed_count[-1] = 100.
        torch.manual_seed(13)
        command._adaptive_sampling(torch.arange(env.num_envs))
    torch.testing.assert_close(updated.time_steps, original.time_steps)


def test_compact_diagnostics_preserve_sampling_and_rng_exactly(tmp_path):
    from test_motion_library import write_clip, library
    write_clip(tmp_path/'a.npz', 100)
    write_clip(tmp_path/'b.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    env = NS(num_envs=200, step_dt=.02, cfg=NS(force_sampling=Config()),
             termination_manager=NS(terminated=torch.zeros(200, dtype=torch.bool)))
    cls = motion_class(motion)
    original = cls(cfg, env)
    env.cfg.physical_reward = object()
    env.cfg.actions = NS(wbc_force=NS(record_diagnostics=False))
    compact = cls(cfg, env)
    for command in (original, compact):
        command.bin_failed_count[-1] = 100.
        command.set_sampling_iteration(4000)
        torch.manual_seed(13)
        command._adaptive_sampling(torch.arange(env.num_envs))
        command.rng_after = torch.random.get_rng_state()
    torch.testing.assert_close(compact.time_steps, original.time_steps, atol=0, rtol=0)
    assert torch.equal(compact.rng_after, original.rng_after)
    compact._update_metrics()
    assert not hasattr(compact, 'tracking_metrics_updated')


@pytest.mark.parametrize('clip_count', [1, 3])
@pytest.mark.parametrize('iteration', [0, 6000])
def test_force_discarded_metrics_do_not_change_sampling_or_failure_history(tmp_path, clip_count, iteration):
    from test_motion_library import write_clip, library
    for i in range(clip_count):
        write_clip(tmp_path/f'{i}.npz', 100*(i+1))
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    env = NS(num_envs=2048, step_dt=.02, cfg=NS(force_sampling=Config(),
        actions=NS(wbc_force=NS(record_diagnostics=False, log_step_diagnostics=True))),
        termination_manager=NS(terminated=torch.arange(2048)%3 == 0))
    cls = motion_class(motion)
    original = cls(cfg, env)
    env.cfg.actions.wbc_force.log_step_diagnostics = False
    optimized = cls(cfg, env)
    for command in (original, optimized):
        command.set_sampling_iteration(iteration)
        command.bin_failed_count[-1] = 100.
        command.time_steps[:] = torch.arange(2048)%motion.time_step_total
        torch.manual_seed(19)
        for _ in range(3):
            command._adaptive_sampling(torch.arange(0, 2048, 2))
        command.rng_after = torch.random.get_rng_state()
    torch.testing.assert_close(optimized.time_steps, original.time_steps, atol=0, rtol=0)
    torch.testing.assert_close(optimized._current_bin_failed, original._current_bin_failed, atol=0, rtol=0)
    assert torch.equal(optimized.rng_after, original.rng_after)
    assert optimized.metrics == {}
    assert original.metrics
    optimized._update_metrics()
    optimized._update_relative_reference()
    assert not hasattr(optimized, 'tracking_metrics_updated')
    assert not hasattr(optimized, 'relative_reference_updated')
    optimized.cfg.debug_vis = True
    optimized._update_relative_reference()
    assert optimized.relative_reference_updated


def test_explicit_recording_restores_legacy_motion_diagnostics(tmp_path):
    from test_motion_library import write_clip, library
    write_clip(tmp_path/'a.npz', 100)
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    env = NS(num_envs=2, step_dt=.02, cfg=NS(force_sampling=Config(),
        actions=NS(wbc_force=NS(record_diagnostics=True, log_step_diagnostics=False))))
    command = motion_class(motion)(cfg, env)
    command._update_metrics()
    command._update_relative_reference()
    assert command.metrics and command.tracking_metrics_updated and command.relative_reference_updated


def runner_fixture():
    class Command:
        def __init__(self):
            self.weighted = False
            self.seen = []

        def set_sampling_iteration(self, iteration):
            self.p, weighted = probabilities([100, 1000], iteration, Config())
            changed = weighted != self.weighted
            self.weighted, self.iteration = weighted, iteration
            return changed

        def log_force_sampling(self):
            self.seen.append((self.iteration, self.weighted))

    class Base:
        def learn(self, iterations, init_at_random_ep_len=False):
            for i in range(self.current_learning_iteration, self.current_learning_iteration+iterations):
                self._single_update()
                self.current_learning_iteration = i

        def save(self, path, infos=None):
            self.saved = (self.current_learning_iteration, infos)

        def load(self, path, load_optimizer=True):
            self.current_learning_iteration, infos = self.saved
            return infos

    tree = ast.parse((SOURCE/'utils/my_on_policy_runner.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionOnPolicyRunner')
    namespace = dict(OnPolicyRunner=Base, VecEnv=object)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<runner_schedule>', 'exec'), namespace)
    runner = namespace['MotionOnPolicyRunner'].__new__(namespace['MotionOnPolicyRunner'])
    command = Command()
    resets = []
    runner.env = NS(unwrapped=NS(command_manager=NS(get_term=lambda _: command)), reset=lambda: resets.append(True))
    runner._local_update = lambda: {'loss': 0.}
    runner.current_learning_iteration = runner._force_sampling_iteration = 0
    runner.is_distributed = False
    runner.logger_type = 'tensorboard'
    return runner, command, resets


def test_runner_switches_after_exactly_three_thousand_updates_and_restores_count():
    runner, command, resets = runner_fixture()
    runner.current_learning_iteration = runner._force_sampling_iteration = 2998
    runner.learn(3)
    assert command.seen == [(2998, False), (2999, False), (3000, True)]
    assert not resets  # Do not cut in-flight episodes at the schedule boundary.
    runner.save('unused', {'other': 7})
    assert runner.saved[1] == {'other': 7, 'force_sampling_next_iteration': 3001}
    resumed, resumed_command, resumed_resets = runner_fixture()
    resumed.saved = runner.saved
    resumed.load('unused')
    resumed.learn(1)
    assert resumed_command.seen == [(3001, True)]
    assert len(resumed_resets) == 1  # Initial wrapper reset predates checkpoint loading.


@pytest.mark.parametrize('iteration,weighted', [(2998, False), (2999, True), (7999, True)])
def test_legacy_checkpoint_resumes_at_correct_stage(iteration, weighted):
    runner, command, resets = runner_fixture()
    runner.saved = (iteration, None)
    runner.load('unused')
    runner.learn(1)
    assert command.seen == [(iteration+1, weighted)]
    assert bool(resets) == weighted


def test_non_force_runner_remains_compatible():
    runner, command, resets = runner_fixture()
    runner.env.unwrapped.command_manager.get_term = lambda _: NS()
    runner.learn(2)
    runner.save('unused', {'other': 7})
    assert runner.saved[1] == {'other': 7}
    assert not resets


def test_distributed_update_advances_the_same_schedule_on_every_rank(monkeypatch):
    runner, command, _ = runner_fixture()
    globals_ = runner._distributed_update.__func__.__globals__
    monkeypatch.setitem(globals_, 'torch', torch)
    monkeypatch.setitem(globals_, 'dist', NS(all_reduce=lambda value: value.mul_(2),
                                           ReduceOp=NS(MIN=0, MAX=1, SUM=2)))
    runner.device, runner.gpu_world_size = 'cpu', 2
    runner._force_sampling_iteration = 2999
    command.set_sampling_iteration(2999)
    command.motion = NS(frame_clip_ids=torch.tensor([0, 1]), num_clips=2)
    command.time_steps = torch.tensor([0, 1])
    assert runner._distributed_update() == {'loss': 0.}
    assert command.seen == [(2999, False)]
    assert command.weighted and command.iteration == 3000

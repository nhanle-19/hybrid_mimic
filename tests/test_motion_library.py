"""Mixed motion boundaries, independent normalization, and balanced sampling."""
import ast
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/whole_body_tracking/whole_body_tracking'
spec = importlib.util.spec_from_file_location('motion_library_test', SOURCE/'utils/motion_library.py')
library = importlib.util.module_from_spec(spec)
spec.loader.exec_module(library)


def write_clip(path, frames, value=0., fps=50., names=('a', 'b'), **metadata):
    np.savez(path, fps=fps, joint_pos=np.full((frames, 2), value), joint_vel=np.zeros((frames, 2)),
             body_pos_w=np.zeros((frames, 2, 3)), body_quat_w=np.tile([1., 0., 0., 0.], (frames, 2, 1)),
             body_lin_vel_w=np.zeros((frames, 2, 3)), body_ang_vel_w=np.zeros((frames, 2, 3)),
             joint_names=np.asarray(names), body_names=np.asarray(['left_foot_link', 'right_foot_link']), **metadata)


def test_floor_padding_is_per_clip_metadata_with_legacy_zero_default(tmp_path):
    write_clip(tmp_path/'a.npz', 2, constant_floor_lift_m=.003)
    write_clip(tmp_path/'b.npz', 3, constant_floor_lift_m=.006)
    write_clip(tmp_path/'c.npz', 1)
    motion = library.MotionLibrary(tmp_path)
    torch.testing.assert_close(motion.clip_floor_lift_m[motion.frame_clip_ids],
                               torch.tensor([.003, .003, .006, .006, .006, 0.]))
    assert torch.count_nonzero(motion._body_pos_w) == 0
    single = library.MotionLibrary(tmp_path/'b.npz')
    torch.testing.assert_close(single.clip_floor_lift_m, torch.tensor([.006]))


@pytest.mark.parametrize('offset', [-.001, np.nan, np.inf, [.003], [.003, .006]])
def test_invalid_floor_padding_is_rejected(tmp_path, offset):
    write_clip(tmp_path/'a.npz', 2, constant_floor_lift_m=offset)
    with pytest.raises(ValueError, match='constant_floor_lift_m'):
        library.MotionLibrary(tmp_path)


def test_library_preserves_clip_boundaries_and_clamps_lookahead(tmp_path):
    write_clip(tmp_path/'a.npz', 3, value=1.)
    write_clip(tmp_path/'b.npz', 5, value=100.)
    motion = library.MotionLibrary(tmp_path)
    assert motion.clip_slices == [(0, 3), (3, 8)]
    ids = motion.window_indices(torch.tensor([1, 2, 3, 7]), [-3, 0, 1, 10])
    assert ids.tolist() == [[0, 1, 2, 2], [0, 2, 2, 2], [3, 3, 4, 7], [4, 7, 7, 7]]
    assert motion.joint_pos[ids[:2]].max() == 1.
    assert motion.joint_pos[ids[2:]].min() == 100.


@pytest.mark.parametrize('kwargs,message', [({'fps': 60.}, 'frame rates'),
    ({'names': ('b', 'a')}, 'ordering'), ({'frames': 0}, 'nonempty'), ({'value': np.nan}, 'finite')])
def test_library_rejects_incompatible_clips(tmp_path, kwargs, message):
    write_clip(tmp_path/'a.npz', 3)
    options = dict(frames=4)
    options.update(kwargs)
    write_clip(tmp_path/'b.npz', **options)
    with pytest.raises(ValueError, match=message):
        library.MotionLibrary(tmp_path)


def test_empty_directory_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        library.MotionLibrary(tmp_path)


def motion_class(motion):
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force/motion.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))

    class Parent:
        def __init__(self, cfg, env):
            self.cfg, self._env, self.motion, self.device = cfg, env, motion, 'cpu'
            self.kernel = torch.ones(1)
            self.time_steps = torch.zeros(env.num_envs, dtype=torch.long)
            self.metrics = {k: torch.zeros(env.num_envs) for k in
                            ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin')}

        def _update_command(self):
            self.time_steps += 1

    ns = dict(WBCACCTrainingMotion=Parent, torch=torch, math=math)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<multi_motion>', 'exec'), ns)
    return ns['WBCForceTrainingMotion']


def flat_library_methods():
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1/motion.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlatMotionCommand')
    names = {'_configure_motion_library_sampling', '_adaptive_library_sampling'}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {'torch': torch, 'math': math, 'Sequence': list}
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<flat_multi_motion>', 'exec'), namespace)
    return namespace


def test_equal_clip_sampling_survives_length_and_failure_imbalance(tmp_path):
    write_clip(tmp_path/'a.npz', 100)
    write_clip(tmp_path/'b.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
    env = NS(num_envs=20000, step_dt=.02, termination_manager=NS(terminated=torch.zeros(20000, dtype=torch.bool)))
    cmd = motion_class(motion)(cfg, env)
    cmd.bin_failed_count[-1] = 1.e6
    torch.manual_seed(42)
    cmd._adaptive_sampling(torch.arange(env.num_envs))
    clips = motion.frame_clip_ids[cmd.time_steps]
    assert abs(float(clips.float().mean())-.5) < .02
    for clip in (0, 1):
        local = cmd.time_steps[clips == clip]-motion.clip_starts[clip]
        assert abs(float((local == 0).float().mean())-.2) < .03
        assert (local < motion.clip_lengths[clip]).all()
    # Environments at endpoints hold there; newly reset ones execute frame zero.
    cmd.time_steps = torch.tensor([99, 1099, 100, 0])
    env.episode_length_buf = torch.tensor([10, 10, 0, 0])
    cmd._update_command()
    assert cmd.time_steps.tolist() == [99, 1099, 100, 0]


def test_flat_sampler_balances_clips_and_never_crosses_boundaries(tmp_path):
    write_clip(tmp_path/'short.npz', 100)
    write_clip(tmp_path/'long.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    methods = flat_library_methods()
    env_count = 20000
    cmd = NS(
        motion=motion,
        device='cpu',
        cfg=NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1),
        kernel=torch.ones(1),
        time_steps=torch.zeros(env_count, dtype=torch.long),
        _env=NS(termination_manager=NS(terminated=torch.zeros(env_count, dtype=torch.bool))),
        metrics={key: torch.zeros(env_count) for key in
                 ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin')},
    )
    methods['_configure_motion_library_sampling'](cmd, .02)
    cmd.bin_failed_count[-1] = 1.e6
    torch.manual_seed(7)
    methods['_adaptive_library_sampling'](cmd, torch.arange(env_count))
    clips = motion.frame_clip_ids[cmd.time_steps]
    assert abs(float(clips.float().mean()) - .5) < .02
    for clip in (0, 1):
        local = cmd.time_steps[clips == clip] - motion.clip_starts[clip]
        assert abs(float((local == 0).float().mean()) - .2) < .03
        assert (local < motion.clip_lengths[clip]).all()


def test_flat_sampler_keeps_per_clip_probability_normalized(tmp_path):
    write_clip(tmp_path/'short.npz', 100)
    write_clip(tmp_path/'long.npz', 1000)
    motion = library.MotionLibrary(tmp_path)
    methods = flat_library_methods()
    count = 50000
    cmd = NS(
        motion=motion,
        device='cpu',
        cfg=NS(start_from_beginning_probability=0., adaptive_uniform_ratio=.1, adaptive_kernel_size=1),
        kernel=torch.ones(1),
        time_steps=torch.zeros(count, dtype=torch.long),
        _env=NS(termination_manager=NS(terminated=torch.zeros(count, dtype=torch.bool))),
        metrics={key: torch.zeros(count) for key in
                 ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin')},
    )
    methods['_configure_motion_library_sampling'](cmd, .02)
    cmd.bin_failed_count[-1] = 1.e6
    torch.manual_seed(11)
    methods['_adaptive_library_sampling'](cmd, torch.arange(count))
    sampled_clips = motion.frame_clip_ids[cmd.time_steps]
    proportions = torch.bincount(sampled_clips, minlength=2).float() / count
    assert torch.allclose(proportions, torch.tensor([.5, .5]), atol=.015)


def test_flat_task_enables_motion_library_command():
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1/motion.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlatMotionCommand')
    assignment = next(n for n in cls.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'supports_motion_library' for t in n.targets))
    assert ast.literal_eval(assignment.value) is True


def command_update_classes(force_path='t1_wbc_force/motion.py'):
    """Exercise the real parent/child update chain without launching the simulator."""
    tree = ast.parse((SOURCE/'tasks/tracking/mdp/commands.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionCommand')
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in
                {'_advance_time_steps', '_update_command', '_update_relative_reference', '_resample_command', '_adaptive_sampling'}]
    namespace = {
        'torch': torch, 'math': math, 'Sequence': list,
        # These fixtures use identity orientations; geometry is not under test.
        'quat_inv': lambda q: q,
        'quat_mul': lambda a, b: b,
        'yaw_quat': lambda q: q,
        'quat_apply': lambda q, v: v,
        'sample_uniform': lambda low, high, shape, device=None: low + (high-low)*torch.rand(shape, device=device),
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<motion_update>', 'exec'), namespace)
    namespace['WBCACCTrainingMotion'] = namespace['MotionCommand']
    for path in ('t1/motion.py', force_path):
        tree = ast.parse((SOURCE/'tasks/tracking/config'/path).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<motion_subclass>', 'exec'), namespace)
    return namespace


def update_fixture(cls, motion, frames):
    cmd = cls.__new__(cls)
    cmd.motion = motion
    cmd.time_steps = torch.tensor(frames)
    count = len(frames)
    cmd.device = 'cpu'
    cmd.cfg = NS(body_names=['root'], adaptive_alpha=.001)
    cmd.anchor_pos_w = cmd.robot_anchor_pos_w = torch.zeros(count, 3)
    cmd.anchor_quat_w = cmd.robot_anchor_quat_w = torch.tensor([[1., 0., 0., 0.]] * count)
    cmd.body_pos_w = cmd.anchor_pos_w[:, None]
    cmd.body_quat_w = cmd.anchor_quat_w[:, None]
    cmd.bin_failed_count = torch.zeros(1)
    cmd._current_bin_failed = torch.zeros(1)
    return cmd


def test_flat_updates_reset_each_clip_at_its_own_boundary(tmp_path):
    for name in ('a', 'b', 'c'):
        write_clip(tmp_path/f'{name}.npz', 3)
    motion = library.MotionLibrary(tmp_path)
    classes = command_update_classes()
    cmd = update_fixture(classes['FlatMotionCommand'], motion, [0, 2, 3, 5, 8])
    resets = []

    def resample(ids):
        resets.append((ids.tolist(), cmd.time_steps[ids].tolist()))
        cmd.time_steps[ids] = 0

    cmd._resample_command = resample
    cmd._update_command()
    assert resets == [([1, 3, 4], [2, 5, 8])]
    assert cmd.time_steps.tolist() == [1, 0, 4, 0, 0]


@pytest.mark.parametrize('force_path,skip_metrics', [
    ('t1_wbc_force/motion.py', False),
    ('t1_wbc_force2/motion.py', False),
    ('t1_wbc_force2/motion.py', True),
])
def test_force_frame_zero_starts_do_not_resample_again_in_parent(tmp_path, force_path, skip_metrics):
    for name in ('a', 'b', 'c'):
        write_clip(tmp_path/f'{name}.npz', 3)
    motion = library.MotionLibrary(tmp_path)
    classes = command_update_classes(force_path)
    cmd = update_fixture(classes['WBCForceTrainingMotion'], motion, [0, 3, 6, 4])
    assert classes['WBCForceTrainingMotion']._resample_command is classes['MotionCommand']._resample_command
    cmd._skip_legacy_metrics = skip_metrics
    cmd.bin_failed_count.fill_(2.)
    cmd._current_bin_failed.fill_(3.)
    cmd._env = NS(episode_length_buf=torch.tensor([0, 0, 0, 5]))
    resets = []
    cmd._resample_command = lambda ids: resets.extend(ids.tolist())
    cmd._update_command()
    assert resets == []
    assert cmd.time_steps.tolist() == [0, 3, 6, 5]
    torch.testing.assert_close(cmd.bin_failed_count, torch.tensor([2.001]))
    assert not cmd._current_bin_failed.any()
    cmd._env.episode_length_buf += 1
    cmd._update_command()
    assert resets == []
    assert cmd.time_steps.tolist() == [1, 4, 7, 5]
    torch.testing.assert_close(cmd.bin_failed_count, torch.tensor([2.001*.999]))


def test_flat_single_clip_uses_baseline_sampling_reset_and_advance(tmp_path):
    write_clip(tmp_path/'a.npz', 100)
    motion = library.MotionLibrary(tmp_path/'a.npz')
    classes = command_update_classes()
    base, flat = classes['MotionCommand'], classes['FlatMotionCommand']
    assert flat._resample_command is base._resample_command
    outcomes = []
    for cls in (base, flat):
        cmd = update_fixture(cls, motion, [0, 98, 99])
        cmd.cfg = NS(start_from_beginning_probability=.2, adaptive_uniform_ratio=.1, adaptive_kernel_size=1)
        cmd.kernel = torch.ones(1)
        cmd.bin_count = 3
        cmd.bin_failed_count = torch.tensor([1., 2., 3.])
        cmd._current_bin_failed = torch.zeros(3)
        cmd._env = NS(termination_manager=NS(terminated=torch.tensor([False, True, False])))
        cmd.metrics = {k: torch.zeros(3) for k in ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin')}
        ended = cmd._advance_time_steps()
        torch.manual_seed(42)
        cmd._adaptive_sampling(torch.arange(3))
        outcomes.append((ended, cmd.time_steps, cmd._current_bin_failed))
    for actual, expected in zip(outcomes[1], outcomes[0]):
        torch.testing.assert_close(actual, expected)


def test_bundled_motions_have_expected_identity_and_order():
    motion = library.MotionLibrary(ROOT/'retargeted_motion/training_list')
    config = json.loads((ROOT/'configs/contact_training_sources.json').read_text())
    originals = config['retained_originals'] + [r['name'] for r in config['sources']]
    expected = sorted(name+suffix for name in originals for suffix in ('', '_mirrored'))
    assert motion.clip_names == expected
    assert len(expected) == 68
    assert not any('narrow_sway' in name for name in expected)
    assert not {'03_standing', '03_standing_mirrored'} & set(expected)
    manifest = json.loads((ROOT/'retargeted_motion/training_list/manifest.json').read_text())
    assert motion.clip_lengths.tolist() == [r['frames'] for r in manifest['motions']]
    assert motion.time_step_total == manifest['total_frames']
    for stem in originals:
        left, right = (motion.clip_names.index(stem+suffix) for suffix in ('', '_mirrored'))
        assert motion.clip_lengths[left] == motion.clip_lengths[right]
    with np.load(motion.clip_paths[motion.clip_names.index('02_tilted_sway')]) as sway:
        assert sway['tilted_side'].item() == 'left'
        assert sway['tilt_deg'].item() == 15.
    with np.load(motion.clip_paths[motion.clip_names.index('02_tilted_sway_mirrored')]) as sway:
        assert sway['tilted_side'].item() == 'right'
        assert sway['tilt_deg'].item() == 15.

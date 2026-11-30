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


def write_clip(path, frames, value=0., fps=50., names=('a', 'b')):
    np.savez(path, fps=fps, joint_pos=np.full((frames, 2), value), joint_vel=np.zeros((frames, 2)),
             body_pos_w=np.zeros((frames, 2, 3)), body_quat_w=np.tile([1., 0., 0., 0.], (frames, 2, 1)),
             body_lin_vel_w=np.zeros((frames, 2, 3)), body_ang_vel_w=np.zeros((frames, 2, 3)),
             joint_names=np.asarray(names), body_names=np.asarray(['left_foot_link', 'right_foot_link']))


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


def base_library_methods():
    tree = ast.parse((SOURCE/'tasks/tracking/mdp/commands.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionCommand')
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
    methods = base_library_methods()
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
    methods = base_library_methods()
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


def test_flat_resample_materializes_only_reset_environments():
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1/motion.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlatMotionCommand')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_resample_command')

    def sample_uniform(low, high, shape, device=None):
        return torch.zeros(shape, device=device)

    namespace = {
        'torch': torch,
        'sample_uniform': sample_uniform,
        'quat_from_euler_xyz': lambda x, y, z: torch.stack((torch.ones_like(x), x, y, z), dim=-1),
        'quat_mul': lambda delta, value: value,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<flat_resample>', 'exec'), namespace)
    writes = {}
    robot = NS(
        data=NS(soft_joint_pos_limits=torch.tensor([[[-10., 10.], [-10., 10.]]] * 4)),
        write_joint_state_to_sim=lambda pos, vel, env_ids: writes.update(joint=(pos, vel, env_ids)),
        write_root_state_to_sim=lambda state, env_ids: writes.update(root=(state, env_ids)),
    )
    motion = NS(
        body_pos_w=torch.arange(30., dtype=torch.float).reshape(5, 2, 3),
        body_quat_w=torch.tensor([[[1., 0., 0., 0.]] * 2] * 5),
        body_lin_vel_w=torch.zeros(5, 2, 3),
        body_ang_vel_w=torch.zeros(5, 2, 3),
        joint_pos=torch.arange(10., dtype=torch.float).reshape(5, 2),
        joint_vel=torch.zeros(5, 2),
    )
    cmd = NS(
        time_steps=torch.tensor([0, 1, 2, 3]), motion=motion, robot=robot, device='cpu', ankle_joint_ids=[0, 1],
        cfg=NS(pose_range={}, velocity_range={}, joint_position_range=(0., 0.)),
        _env=NS(scene=NS(env_origins=torch.zeros(4, 3))),
        _adaptive_sampling=lambda env_ids: None,
    )
    env_ids = torch.tensor([1, 3])
    namespace['_resample_command'](cmd, env_ids)
    assert writes['joint'][0].shape == (2, 2)
    assert torch.equal(writes['joint'][0], motion.joint_pos[[1, 3]])
    assert torch.equal(writes['joint'][2], env_ids)
    assert writes['root'][0].shape == (2, 13)
    assert torch.equal(writes['root'][1], env_ids)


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

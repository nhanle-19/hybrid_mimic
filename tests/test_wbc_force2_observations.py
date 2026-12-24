"""FORCE2 reference geometry and nominal QP momentum without privileged state."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


observations = load('force2_observations', SOURCE/'tasks/tracking/config/t1_wbc_force2/observations.py')
MotionLibrary = load('force2_motion_library', SOURCE/'utils/motion_library.py').MotionLibrary
BODY_FIELDS = (('_body_pos_w', 3), ('_body_quat_w', 4),
               ('_body_lin_vel_w', 3), ('_body_ang_vel_w', 3))
BODY_NAMES = [f'b{i}' for i in range(24)]
BODY_NAMES[5], BODY_NAMES[18] = 'right_foot_link', 'left_foot_link'


@pytest.fixture(autouse=True)
def geometry_modules(monkeypatch):
    # Load the analytical helpers without importing Isaac Sim's task registry.
    for name in ('wbc_acc_contact_policy', 'wbc_acc_torch_model'):
        full_name = 'whole_body_tracking.utils.'+name
        monkeypatch.setitem(sys.modules, full_name, load(full_name, SOURCE/'utils'/f'{name}.py'))


def make_motion():
    motion = NS(time_step_total=12,
                joint_pos=torch.arange(12*23).reshape(12, 23).float(),
                joint_vel=torch.arange(12*23).reshape(12, 23).float()+1000)
    coordinates = torch.arange(12*24*3).reshape(12, 24, 3).float()
    motion._body_pos_w = coordinates/1000
    motion._body_lin_vel_w = coordinates/200
    motion._body_ang_vel_w = coordinates/500-.4
    angle = torch.arange(12)[:, None]*.07+torch.arange(24)[None]*.03
    motion._body_quat_w = torch.zeros(12, 24, 4)
    motion._body_quat_w[..., 0] = torch.cos(angle/2)
    motion._body_quat_w[..., 2] = torch.sin(angle/2)
    return motion


def make_env(motion, frames):
    command = NS(motion=motion, time_steps=torch.tensor(frames), robot_anchor_body_index=7,
                 robot=NS(body_names=BODY_NAMES))
    # Dynamics and motion use different body orderings, as in the real task.
    model = NS(body_names=BODY_NAMES[::-1], mass=(torch.arange(24).double()+1)/10,
               com_local=(torch.arange(72).reshape(24, 3).double()%5-2)*.01)
    return NS(device='cpu', command_manager=NS(get_term=lambda _: command),
              action_manager=NS(get_term=lambda _: NS(dynamics=model)))


def contact_frame(env, frame):
    """Independent NumPy construction for the pitch-only test references."""
    motion = env.command_manager.get_term('motion').motion
    model = env.action_manager.get_term('wbc_force').dynamics
    position = motion._body_pos_w[frame].numpy().astype(np.float64)
    quat = motion._body_quat_w[frame].numpy().astype(np.float64)
    rotations, body_com, masses = [], [], []
    for index, name in enumerate(BODY_NAMES):
        angle = 2*np.arctan2(quat[index, 2], quat[index, 0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        rotations.append(rotation)
        model_index = model.body_names.index(name)
        masses.append(model.mass[model_index].item())
        body_com.append(position[index]+rotation@model.com_local[model_index].numpy())
    com = np.average(body_com, axis=0, weights=masses)
    corners = np.array([[-.1015, -.05, -.03], [-.1015, .05, -.03],
                        [.1215, -.05, -.03], [.1215, .05, -.03]])
    result = []
    for name in ('left_foot_link', 'right_foot_link'):
        index = BODY_NAMES.index(name)
        for corner in corners:
            offset = rotations[index]@corner
            velocity = (motion._body_lin_vel_w[frame, index].numpy()
                        +np.cross(motion._body_ang_vel_w[frame, index].numpy(), offset))
            result.extend(np.concatenate((position[index]+offset-com, velocity)))
    return torch.tensor(result, dtype=motion._body_pos_w.dtype)


@pytest.mark.parametrize('start', [0, 10, 11])
def test_current_reference_preserved_and_future_contains_com_relative_corners(start):
    motion = make_motion()
    env = make_env(motion, [start])
    result = observations.reference_window(env)
    assert result.shape == (1, 59+4*48)
    current = torch.cat((motion.joint_pos[start], motion.joint_vel[start],
                         *(getattr(motion, name)[start, 7] for name, _ in BODY_FIELDS)))
    torch.testing.assert_close(result[0, :59], current)
    for i, offset in enumerate((1, 3, 5, 10)):
        torch.testing.assert_close(result[0, 59+i*48:59+(i+1)*48], contact_frame(env, min(start+offset, 11)))


def test_future_joint_fields_cannot_leak_and_current_joints_remain():
    motion = make_motion()
    env = make_env(motion, [0])
    before = observations.reference_window(env)
    motion.joint_pos[1:] = float('nan')
    motion.joint_vel[1:] = float('nan')
    env.robot_state = torch.full((1, 100), float('nan'))
    torch.testing.assert_close(observations.reference_window(env), before)
    motion.joint_pos[0, 2] += 7.
    after = observations.reference_window(env)
    assert after[0, 2] == before[0, 2]+7.
    torch.testing.assert_close(after[:, 59:], before[:, 59:])


def test_future_only_window_does_not_read_joint_arrays():
    motion = make_motion()
    del motion.joint_pos, motion.joint_vel
    env = make_env(motion, [0, 11])
    result = observations.reference_window(env, offsets=(1, 3))
    assert result.shape == (2, 96)
    torch.testing.assert_close(result[0], torch.cat((contact_frame(env, 1), contact_frame(env, 3))))
    torch.testing.assert_close(result[1], contact_frame(env, 11).repeat(2))


def test_reference_translation_does_not_supply_floor_height():
    motion = make_motion()
    env = make_env(motion, [0, 7])
    before = observations.reference_window(env, offsets=(1, 3))
    # Translate every frame independently, including vertical translation.
    motion._body_pos_w += torch.arange(12)[:, None, None]*torch.tensor([.3, -.2, .7])
    env.scene = NS(terrain=NS(ground_height=999.), env_origins=torch.full((2, 3), float('nan')))
    env.command_manager.get_term('motion').robot.data = NS(body_pos_w=torch.full((2, 24, 3), float('nan')))
    torch.testing.assert_close(observations.reference_window(env, offsets=(1, 3)), before)


@pytest.mark.parametrize('offsets', [(0, 1, 3, 5, 10), (10, 0, 1, 0)])
def test_foot_height_difference_matches_com_relative_corner_minima(offsets):
    env = make_env(make_motion(), [0, 10, 11])
    expected = []
    for start in (0, 10, 11):
        row = []
        for offset in offsets:
            corners = contact_frame(env, min(start+offset, 11)).reshape(2, 4, 6)
            row.append(corners[0, :, 2].min()-corners[1, :, 2].min())
        expected.append(torch.stack(row))
    # The explicit cue itself does not need the COM model or measured state.
    del env.action_manager
    result = observations.reference_foot_height_difference_window(env, offsets)
    assert result.shape == (3, len(offsets))
    torch.testing.assert_close(result, torch.stack(expected))
    with pytest.raises(ValueError, match='nonnegative'):
        observations.reference_foot_height_difference_window(env, offsets=(-1,))


def test_foot_height_difference_needs_only_reference_feet_and_is_translation_invariant():
    motion = make_motion()
    env = make_env(motion, [0, 7])
    before = observations.reference_foot_height_difference_window(env)
    del env.action_manager, motion.joint_pos, motion.joint_vel
    del motion._body_lin_vel_w, motion._body_ang_vel_w
    others = [i for i in range(24) if i not in (5, 18)]
    motion._body_pos_w[:, others] = float('nan')
    motion._body_quat_w[:, others] = float('nan')
    motion._body_pos_w += torch.arange(12)[:, None, None]*torch.tensor([.3, -.2, .7])
    env.scene = NS(terrain=NS(ground_height=999.), env_origins=torch.full((2, 3), float('nan')))
    env.command_manager.get_term('motion').robot.data = NS(body_pos_w=torch.full((2, 24, 3), float('nan')))
    torch.testing.assert_close(observations.reference_foot_height_difference_window(env), before,
                               atol=1e-6, rtol=1e-5)


def test_foot_height_difference_ignores_supported_toe_roll_and_preserves_lift_side():
    motion = make_motion()
    motion._body_pos_w.zero_()
    motion._body_quat_w.zero_()
    motion._body_quat_w[..., 0] = 1.
    angle = torch.linspace(0., .8, 12)
    motion._body_quat_w[:, 18, 0] = torch.cos(angle/2)
    motion._body_quat_w[:, 18, 2] = torch.sin(angle/2)
    # Keep the left toe and the flat right sole at the same height.
    motion._body_pos_w[:, 18, 2] = .1215*torch.sin(angle)+.03*torch.cos(angle)
    motion._body_pos_w[:, 5, 2] = .03
    env = make_env(motion, list(range(12)))
    observe = observations.reference_foot_height_difference_window
    torch.testing.assert_close(observe(env, (0,)), torch.zeros(12, 1))
    assert motion._body_pos_w[-1, 18, 2]-motion._body_pos_w[-1, 5, 2] > .05
    motion._body_pos_w[:, 18, 2] += .04
    torch.testing.assert_close(observe(env, (0,)), torch.full((12, 1), .04))
    motion._body_pos_w[:, 5, 2] += .09
    torch.testing.assert_close(observe(env, (0,)), torch.full((12, 1), -.05))


def test_corner_velocity_includes_rotation_and_keeps_world_translation():
    motion = make_motion()
    motion._body_lin_vel_w.zero_()
    motion._body_ang_vel_w.zero_()
    motion._body_ang_vel_w[:, 18] = torch.tensor([1., 2., 3.])
    env = make_env(motion, [0])
    before = observations.reference_window(env, offsets=(1,)).reshape(2, 4, 6)
    torch.testing.assert_close(before.flatten(), contact_frame(env, 1))
    assert before[0, :, 3:].abs().sum() > 0
    assert before[1, :, 3:].count_nonzero() == 0
    boost = torch.tensor([.5, -.3, .2])
    motion._body_lin_vel_w += boost
    after = observations.reference_window(env, offsets=(1,)).reshape(2, 4, 6)
    torch.testing.assert_close(after[..., :3], before[..., :3])
    torch.testing.assert_close(after[..., 3:], before[..., 3:]+boost)


def test_current_only_reference_does_not_require_contact_model():
    env = make_env(make_motion(), [0])
    del env.action_manager
    assert observations.reference_window(env, offsets=(0,)).shape == (1, 59)


def test_reference_cache_reuses_geometry_across_windows_and_invalidates_edits(monkeypatch):
    motion = make_motion()
    env = make_env(motion, [0, 10])
    original = observations._compute_contact_reference
    calls = []
    def compute(*args):
        calls.append(args[-1].clone())
        return original(*args)
    monkeypatch.setattr(observations, '_compute_contact_reference', compute)
    observations.reference_window(env)
    assert len(calls) == 1
    command = env.command_manager.get_term('motion')
    command.time_steps[:] = torch.tensor([1, 11])
    result = observations.reference_window(env)
    assert len(calls) == 1  # The critic and later steps reuse the same per-frame cache.
    torch.testing.assert_close(result[0, 59:107], contact_frame(env, 2))
    # A manager may scale an observation in place; cached values stay unscaled.
    result.mul_(10.)
    torch.testing.assert_close(observations.reference_window(env)[0, 59:107], contact_frame(env, 2))
    motion._body_pos_w[:, 18, 2] += .02
    result = observations.reference_window(env)
    assert len(calls) == 2
    torch.testing.assert_close(result[0, 59:107], contact_frame(env, 2))
    env.action_manager.get_term('wbc_force').dynamics.mass[0] *= 2.
    result = observations.reference_window(env)
    assert len(calls) == 3
    torch.testing.assert_close(result[0, 59:107], contact_frame(env, 2))


def test_height_cache_reuses_foot_geometry_and_invalidates_orientation(monkeypatch):
    model = sys.modules['whole_body_tracking.utils.wbc_acc_torch_model']
    original = model.rotation_xyzw
    calls = []
    def rotate(quat):
        calls.append(quat.shape)
        return original(quat)
    monkeypatch.setattr(model, 'rotation_xyzw', rotate)
    motion = make_motion()
    env = make_env(motion, [0])
    before = observations.reference_foot_height_difference_window(env)
    observations.reference_foot_height_difference_window(env, offsets=(1, 5))
    assert len(calls) == 1
    motion._body_quat_w[:, 18] = torch.tensor([1., 0., 0., 0.])
    after = observations.reference_foot_height_difference_window(env)
    assert len(calls) == 2 and not torch.allclose(after, before)


def test_unversioned_inference_references_keep_live_selected_frame_behavior():
    with torch.inference_mode():
        motion = make_motion()
        env = make_env(motion, [0])
        before = observations.reference_foot_height_difference_window(env)
        motion._body_pos_w[:, 18, 2] += .03
        after = observations.reference_foot_height_difference_window(env)
        torch.testing.assert_close(after, before+.03)
        assert not hasattr(env, '_force2_height_difference_cache')


@pytest.mark.parametrize('offsets', [(0, 1, 3, 5, 10), (10, 0, 1, 0), (1, 3)])
def test_full_reference_keeps_joint_and_root_fields_at_every_offset(offsets):
    motion = make_motion()
    env = make_env(motion, [0, 10, 11])
    del env.action_manager  # No contact/COM model or measured state is needed.
    for name, _ in BODY_FIELDS:
        getattr(motion, name)[:, :7] = float('nan')
        getattr(motion, name)[:, 8:] = float('nan')
    result = observations.full_reference_window(env, offsets=offsets)
    assert result.shape == (3, 59*len(offsets))
    for row, start in enumerate((0, 10, 11)):
        for column, offset in enumerate(offsets):
            frame = min(start+offset, 11)
            expected = torch.cat((motion.joint_pos[frame], motion.joint_vel[frame],
                                 *(getattr(motion, name)[frame, 7] for name, _ in BODY_FIELDS)))
            torch.testing.assert_close(result[row, column*59:(column+1)*59], expected)
    with pytest.raises(ValueError, match='nonnegative'):
        observations.full_reference_window(env, offsets=(-1,))


def test_full_reference_exposes_future_joint_changes_while_points_does_not():
    env = make_env(make_motion(), [0])
    motion = env.command_manager.get_term('motion').motion
    points_before = observations.reference_window(env)
    full_before = observations.full_reference_window(env)
    motion.joint_pos[3, 4] += 7.
    motion.joint_vel[5, 6] -= 9.
    torch.testing.assert_close(observations.reference_window(env), points_before)
    expected = full_before.clone()
    expected[0, 2*59+4] += 7.
    expected[0, 3*59+23+6] -= 9.
    torch.testing.assert_close(observations.full_reference_window(env), expected)


@pytest.mark.parametrize('mode', ['points', 'full', 'height_difference'])
def test_lookahead_clamps_within_each_motion_clip(tmp_path, mode):
    source = make_motion()
    for name, frames in [('a', slice(0, 3)), ('b', slice(3, 12))]:
        values = {key: getattr(source, key)[frames].numpy() for key in ('joint_pos', 'joint_vel')}
        values.update({key[1:]: getattr(source, key)[frames].numpy() for key, _ in BODY_FIELDS})
        np.savez(tmp_path/f'{name}.npz', fps=50., **values,
                 joint_names=np.asarray([f'j{i}' for i in range(23)]),
                 body_names=np.asarray(BODY_NAMES))
    motion = MotionLibrary(tmp_path)
    env = make_env(motion, [1, 2, 3, 11])
    function = {'points': observations.reference_window, 'full': observations.full_reference_window,
                'height_difference': observations.reference_foot_height_difference_window}[mode]
    result = function(env)
    for row, start in enumerate((1, 2, 3, 11)):
        end = 2 if start < 3 else 11
        if mode == 'height_difference':
            for column, offset in enumerate((0, 1, 3, 5, 10)):
                corners = contact_frame(env, min(start+offset, end)).reshape(2, 4, 6)
                torch.testing.assert_close(result[row, column], corners[0, :, 2].min()-corners[1, :, 2].min())
            continue
        for i, offset in enumerate((1, 3, 5, 10)):
            frame = min(start+offset, end)
            if mode == 'points':
                torch.testing.assert_close(result[row, 59+i*48:59+(i+1)*48], contact_frame(env, frame))
            else:
                expected = torch.cat((motion.joint_pos[frame], motion.joint_vel[frame],
                                     *(getattr(motion, name)[frame, 7] for name, _ in BODY_FIELDS)))
                torch.testing.assert_close(result[row, (i+1)*59:(i+2)*59], expected)


def test_force2_configuration_uses_contact_lookahead_for_both_networks():
    # Exercise the configuration function without launching Isaac Sim.
    import ast
    from copy import deepcopy
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2/flat_env_cfg.py').read_text())
    configure = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'configure_wbc_force')
    namespace = dict(reference_window=observations.reference_window,
                     reference_momentum_window=observations.reference_momentum_window,
                     estimated_root_joint_state=observations.estimated_root_joint_state,
                     WBCForceActionsCfg=lambda: NS(wbc_force=NS()),
                     WBCForceRewardsCfg=lambda: NS(), ObservationTermCfg=NS, TerminationTermCfg=NS,
                     actual_root_joint_state=object(), qp_failed=object())
    exec(compile(ast.Module(body=[configure], type_ignores=[]), '<force2_config>', 'exec'), namespace)
    group = NS(history_length=1, reference=NS(func=None, params={'root_only': True}))
    cfg = NS(actions=NS(wbc_acc=NS(record_diagnostics=False, standing_only=False)),
             observations=NS(policy=deepcopy(group), critic=deepcopy(group)), terminations=NS(),
             decimation=10, scene=NS(left_foot_ground_contact=NS(), right_foot_ground_contact=NS()))
    namespace['configure_wbc_force'](cfg)
    assert cfg.force_reward_rate == 2.5
    assert cfg.actions.wbc_force.log_step_diagnostics is False
    for side in ('left', 'right'):
        sensor = getattr(cfg.scene, f'{side}_foot_ground_contact')
        assert sensor.history_length == 10 and sensor.update_period == 0.
    for group in (cfg.observations.policy, cfg.observations.critic):
        assert group.reference.func is observations.reference_window
        assert group.reference.params == {'offsets': (0, 1, 3, 5, 10)}
        assert group.reference.history_length == 0
        assert group.history_length is None
        assert group.actual_state.history_length == 5
        assert group.reference_momentum.func is observations.reference_momentum_window
        assert group.reference_momentum.params == group.reference.params
        assert group.reference_momentum.history_length == 0
    assert cfg.observations.policy.actual_state.func is observations.estimated_root_joint_state
    assert cfg.observations.critic.actual_state.func is namespace['actual_root_joint_state']


def test_force2_v1_appends_height_difference_to_both_networks():
    import ast
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2_redesign/flat_env_cfg.py').read_text())
    configure = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == 'configure_physical_rewards')
    namespace = dict(reference_clearance_window=object(),
                     reference_foot_height_difference_window=observations.reference_foot_height_difference_window,
                     WBCForceRewardsCfg=NS, ObservationTermCfg=NS)
    exec(compile(ast.Module(body=[configure], type_ignores=[]), '<force2_v1_config>', 'exec'), namespace)
    cfg = NS(actions=NS(wbc_force=NS()),
             observations=NS(**{name: NS(reference=object(), actual_state=object(), reference_momentum=object())
                               for name in ('policy', 'critic')}))
    before = {name: vars(group).copy() for name, group in vars(cfg.observations).items()}
    namespace['configure_physical_rewards'](cfg)
    assert cfg.actions.wbc_force.log_step_diagnostics is False
    for name, group in vars(cfg.observations).items():
        for key, value in before[name].items():
            assert getattr(group, key) is value
        gap = group.reference_foot_height_difference
        assert gap.func is observations.reference_foot_height_difference_window
        assert gap.params == group.reference_clearance.params == {'offsets': (0, 1, 3, 5, 10)}
        assert gap.history_length == 0
        assert gap.scale == group.reference_clearance.scale == 10.


@pytest.fixture
def momentum_env():
    """Exercise the real QP reference-cache builder without importing Isaac Sim."""
    import ast
    from types import MethodType
    from unittest.mock import Mock

    model_module = sys.modules['whole_body_tracking.utils.wbc_acc_torch_model']
    contacts = sys.modules['whole_body_tracking.utils.wbc_acc_contact_policy']
    model = model_module.WBCACCTorchModel()
    generator = torch.Generator().manual_seed(45)
    q = torch.randn((12, 30), generator=generator, dtype=torch.float64)*.2
    q[:, 6] = 1.
    q[:, 3:7] /= q[:, 3:7].norm(dim=-1, keepdim=True)
    v = torch.randn((12, 29), generator=generator, dtype=torch.float64)*.4
    state = model.state(q, v)
    # Reverse simulator body/joint order to exercise both index mappings.
    names = model.body_names[::-1]
    motion = NS(time_step_total=12, fps=50., clip_slices=[(0, 12)],
                joint_pos=q[:, 7:].flip(-1).float(), joint_vel=v[:, 6:].flip(-1).float(),
                _body_pos_w=torch.stack([state['frames'][name]['position'] for name in names], 1).float(),
                _body_quat_w=torch.zeros(12, 24, 4),
                _body_lin_vel_w=torch.stack([state['frames'][name]['velocity'][:, :3] for name in names], 1).float(),
                _body_ang_vel_w=torch.stack([state['frames'][name]['velocity'][:, 3:] for name in names], 1).float())
    # The cache builder consumes only the trunk quaternion, plus joint q/v.
    motion._body_quat_w[:, names.index('Trunk')] = q[:, [6, 3, 4, 5]].float()
    command = NS(motion=motion, time_steps=torch.tensor([0, 10, 11]))
    env = NS(device='cpu', command_manager=NS(get_term=lambda _: command))
    action = NS(dynamics=model, _env=env, _asset=NS(body_names=names),
                pin_to_sim=list(range(23))[::-1], references=None)
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_acc/wbc_acc_gpu_action.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'WBCACCGPUAction')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_reference_states')
    namespace = dict(torch=torch, rotation_xyzw=model_module.rotation_xyzw, mv=model_module.mv,
                     FEET=contacts.FEET, finite_difference=contacts.finite_difference)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<qp_reference_cache>', 'exec'), namespace)
    action._reference_states = Mock(wraps=MethodType(namespace['_reference_states'], action))
    env.action_manager = NS(get_term=lambda _: action)
    return env


def test_momentum_uses_qp_cache_and_centroidal_matrix(momentum_env):
    env = momentum_env
    action = env.action_manager.get_term('wbc_force')
    assert action.references is None
    result = observations.reference_momentum_window(env)
    assert result.shape == (3, 30)
    assert result.dtype == torch.float32
    action._reference_states.assert_called_once()
    state = action.dynamics.state(action.references['q'], action.references['v'])
    expected = (state['Ag']@state['v'][..., None]).squeeze(-1)
    for row, start in enumerate((0, 10, 11)):
        for col, offset in enumerate((0, 1, 3, 5, 10)):
            torch.testing.assert_close(result[row, col*6:(col+1)*6], expected[min(start+offset, 11)].float())
    # State/physics randomization must not enter these reference observations.
    env.scene = NS(robot=NS(data=torch.full((3, 24, 6), float('nan'))))
    torch.testing.assert_close(observations.reference_momentum_window(env), result)
    action._reference_states.assert_called_once()


def test_momentum_world_axes_com_origin_and_uniform_velocity_boost(momentum_env):
    env = momentum_env
    command = env.command_manager.get_term('motion')
    action = env.action_manager.get_term('wbc_force')
    before = observations.reference_momentum_window(env).reshape(3, 5, 6)
    # Moving the world origin leaves both momentum vectors unchanged.
    command.motion._body_pos_w += torch.tensor([2., -3., 4.])
    action.references = None
    shifted = observations.reference_momentum_window(env).reshape(3, 5, 6)
    torch.testing.assert_close(shifted, before, atol=2e-6, rtol=1e-5)
    # A world-frame velocity boost adds M*dv to linear momentum, and leaves
    # angular momentum about COM unchanged. Trunk orientation varies by frame.
    boost = torch.tensor([.5, -.3, .2])
    command.motion._body_lin_vel_w += boost
    action.references = None
    boosted = observations.reference_momentum_window(env).reshape(3, 5, 6)
    torch.testing.assert_close(boosted[..., :3], before[..., :3]+action.dynamics.mass.sum().float()*boost)
    torch.testing.assert_close(boosted[..., 3:], before[..., 3:], atol=2e-6, rtol=1e-5)


def test_momentum_captures_joint_motion_with_stationary_trunk(momentum_env):
    env = momentum_env
    motion = env.command_manager.get_term('motion').motion
    motion._body_lin_vel_w.zero_()
    motion._body_ang_vel_w.zero_()
    momentum = observations.reference_momentum_window(env).reshape(3, 5, 6)
    assert momentum[..., :3].abs().max() > .01
    assert momentum[..., 3:].abs().max() > .01
    motion.joint_vel.zero_()
    env.action_manager.get_term('wbc_force').references = None
    assert observations.reference_momentum_window(env).count_nonzero() == 0


def test_momentum_window_respects_clip_boundaries_and_offset_order(tmp_path):
    source = make_motion()
    for name, frames in [('a', slice(0, 3)), ('b', slice(3, 12))]:
        values = {key: getattr(source, key)[frames].numpy() for key in ('joint_pos', 'joint_vel')}
        values.update({key[1:]: getattr(source, key)[frames].numpy() for key, _ in BODY_FIELDS})
        np.savez(tmp_path/f'{name}.npz', fps=50., **values,
                 joint_names=np.asarray([f'j{i}' for i in range(23)]), body_names=np.asarray(BODY_NAMES))
    motion = MotionLibrary(tmp_path)
    env = make_env(motion, [1, 2, 3, 11])
    momentum = torch.arange(72).reshape(12, 6).double()
    action = NS(references={'momentum': momentum})
    env.action_manager = NS(get_term=lambda _: action)
    result = observations.reference_momentum_window(env, offsets=(10, 0, 1)).reshape(4, 3, 6)
    for row, start in enumerate((1, 2, 3, 11)):
        end = 2 if start < 3 else 11
        expected = torch.stack([momentum[min(start+offset, end)] for offset in (10, 0, 1)]).float()
        torch.testing.assert_close(result[row], expected)
    with pytest.raises(ValueError, match='nonnegative'):
        observations.reference_momentum_window(env, offsets=(-1,))

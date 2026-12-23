"""FORCE balance objectives, position invariance, and archived ablations."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_wbc_acc_gpu import cfg, threads, standing_state
from wbc_acc_control import build_reference_tasks
from wbc_acc_gpu_control import reference_tasks, relative_com_momentum_rate
from wbc_acc_torch_model import WBCACCTorchModel
from wbc_force_gpu_control import WBCCornerForcePDGPUQP, encode_force_capacities

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def force_cfg(cfg):
    path = ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/t1_wbc_force2/controller_cfg.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    for field in cls.body:
        if isinstance(field, ast.AnnAssign):
            setattr(cfg, field.target.id, ast.literal_eval(field.value))
    cfg.learned_posture_gains = False
    return cfg


@pytest.fixture
def momentum_only_cfg(force_cfg):
    force_cfg.relative_com_position_gain = 0.
    force_cfg.pelvis_weight = 0.
    force_cfg.foot_point_swing_weight = 0.
    force_cfg.foot_point_support_weight = 0.
    return force_cfg


def solve(state, reference, cfg, backend='batched'):
    caps = encode_force_capacities(state['q'].new_full((len(state['q']), 8), .8), 8)
    masks = torch.ones((len(caps), 2, 4), dtype=torch.bool)
    result = WBCCornerForcePDGPUQP(cfg, backend=backend).solve(
        state, reference, caps, masks, caps.new_full((len(caps), 23), 60.))
    assert not result['failed'].any()
    assert result['residual'].max() < 2e-5
    assert (result['torque'].abs() <= 60.+2e-5).all()
    return result


def test_training_feedback_matches_successful_evaluation_target(force_cfg):
    assert force_cfg.com_position_gain == 0.
    assert force_cfg.relative_com_position_gain == 40.
    assert (force_cfg.pelvis_weight, force_cfg.pelvis_position_gain, force_cfg.pelvis_velocity_gain) == (5., 60., 12.)
    model = WBCACCTorchModel()
    state = standing_state(model)
    q = state['q'].clone()
    q[:, 7:] += torch.linspace(-.005, .005, 23)
    q[:, 3:7] = q.new_tensor([math.sin(.015), 0., 0., math.cos(.015)])
    reference = model.state(q, state['v'])
    expected_cfg = copy.copy(force_cfg)
    expected_cfg.relative_com_position_gain = 0.
    wrapped = dict(reference, momentum_rate=relative_com_momentum_rate(state, reference, 40.))
    expected = solve(state, wrapped, expected_cfg)
    actual = solve(state, reference, force_cfg)
    for key in ('desired_rate', 'torque', 'acceleration', 'point_forces'):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=0.)
    no_pelvis = copy.copy(force_cfg)
    no_pelvis.pelvis_weight = 0.
    assert (solve(state, reference, no_pelvis)['torque']-actual['torque']).norm() > .01


def test_balance_qp_without_cartesian_tracking_ignores_independent_global_translations(force_cfg):
    # Absolute sole-point tracking intentionally responds to this translation.
    force_cfg.foot_point_swing_weight = 0.
    force_cfg.foot_point_support_weight = 0.
    model = WBCACCTorchModel()
    state = standing_state(model)
    reference_q = state['q'].clone()
    reference_q[:, 7:] += .002
    reference = model.state(reference_q, state['v'])
    expected = solve(state, reference, force_cfg)
    actual_q = state['q'].clone()
    actual_q[:, :3] += actual_q.new_tensor([8., -12., 4.])
    reference_q[:, :3] += reference_q.new_tensor([-3., 6., -2.])
    actual = solve(model.state(actual_q, state['v']), model.state(reference_q, state['v']), force_cfg)
    for key in ('desired_rate', 'torque', 'acceleration', 'point_forces'):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize('anchor_index', [0, 1])
def test_production_feedback_matches_independent_cpu_path(force_cfg, anchor_index):
    model = WBCACCTorchModel()
    state = standing_state(model)
    q = state['q'].clone()
    q[:, 7:] += .003
    q[:, 3:7] = q.new_tensor([math.sin(.02), 0., 0., math.cos(.02)])
    reference = model.state(q, state['v']+.02)
    feet = ('left_foot_link', 'right_foot_link')
    reference['frames'][feet[anchor_index]]['velocity'][:, :3] = 0.
    reference['frames'][feet[1-anchor_index]]['velocity'][:, :3] = .1
    rate, tasks = reference_tasks(state, reference, q.new_zeros((1, 8)), force_cfg,
                                 torch.ones((1, 2), dtype=torch.bool))
    def numpy_state(value):
        if isinstance(value, dict):
            return {key: numpy_state(item) for key, item in value.items()}
        if isinstance(value, torch.Tensor):
            return value[0].numpy() if value.ndim else value.item()
        return value
    offline_cfg = copy.copy(force_cfg)
    offline_cfg.contact_weight_min = .1
    expected_rate, expected_tasks = build_reference_tasks(
        numpy_state(state), numpy_state(reference), np.zeros(2), offline_cfg)
    np.testing.assert_allclose(rate[0].numpy(), expected_rate, atol=1e-10)
    assert [task.name for task in expected_tasks] == ['posture', 'pelvis_orientation']
    assert len(tasks) == 2
    for actual, expected in zip(tasks, expected_tasks):
        np.testing.assert_allclose(actual[0][0].numpy(), expected.jacobian, atol=1e-10)
        np.testing.assert_allclose(actual[1][0].numpy(), expected.target_minus_bias, atol=1e-10)
        assert actual[2] == expected.weight


@pytest.mark.parametrize('backend', ['batched', 'osqp'])
def test_cartesian_reference_is_unnecessary_and_cannot_change_force_qp(momentum_only_cfg, backend, monkeypatch):
    if backend == 'osqp':
        import osqp
        original_setup = osqp.OSQP.setup

        def deterministic_setup(self, **kwargs):
            # Automatic rho-update intervals depend on wall time. Pin only this
            # strict repeatability test; identical QPs otherwise can converge to
            # slightly different numerical solutions under different CPU load.
            return original_setup(self, **dict(kwargs, adaptive_rho_interval=25))

        monkeypatch.setattr(osqp.OSQP, 'setup', deterministic_setup)
    state = standing_state(WBCACCTorchModel())
    # A momentum/posture controller requires no reference COM or body frames.
    reference = {k: state[k].clone() for k in ('q', 'v', 'momentum')}
    reference['q'][:, 7:] += torch.linspace(-.003, .003, 23)
    expected = solve(state, reference, momentum_only_cfg, backend)

    changed = copy.deepcopy(state)
    changed.update(reference)
    changed['q'] = reference['q'].clone()
    changed['q'][:, :3] += changed['q'].new_tensor([50., -20., 3.])
    changed['q'][:, 3:7] = changed['q'].new_tensor([0., 0., 1., 0.])
    changed['com'] += changed['com'].new_tensor([-40., 25., 6.])
    changed['frames']['Trunk']['rotation'][:] = torch.diag(state['q'].new_tensor([-1., -1., 1.]))
    changed['frames']['Trunk']['velocity'] += 100.
    for foot in ('left_foot_link', 'right_foot_link'):
        changed['frames'][foot]['position'] += 100.
        changed['frames'][foot]['velocity'] += 100.
    actual = solve(state, changed, momentum_only_cfg, backend)
    for key in ('desired_rate', 'torque', 'acceleration', 'point_forces'):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=0.)


def test_global_translation_of_measured_state_does_not_change_qp(momentum_only_cfg):
    model = WBCACCTorchModel()
    state = standing_state(model)
    reference = {k: state[k].clone() for k in ('q', 'v', 'momentum')}
    reference['q'][:, 7:] += .002
    expected = solve(state, reference, momentum_only_cfg)
    q = state['q'].clone()
    q[:, :3] += q.new_tensor([8., -12., 4.])
    translated = model.state(q, state['v'])
    actual = solve(translated, reference, momentum_only_cfg)
    for key in ('desired_rate', 'torque', 'acceleration', 'point_forces'):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=1e-7)


def test_momentum_and_joint_posture_still_drive_the_qp(momentum_only_cfg):
    state = standing_state(WBCACCTorchModel())
    reference = {k: state[k].clone() for k in ('q', 'v', 'momentum')}
    baseline = solve(state, reference, momentum_only_cfg)
    reference['momentum'] += state['q'].new_tensor([[.4, -.2, .1, .02, -.03, .01]])
    momentum = solve(state, reference, momentum_only_cfg)
    torch.testing.assert_close(momentum['desired_rate'], state['q'].new_tensor([[4., -2., 1., .3, -.45, .15]]))
    assert (momentum['torque']-baseline['torque']).norm() > .01
    reference['q'][:, 7:] += torch.linspace(-.005, .005, 23)
    posture = solve(state, reference, momentum_only_cfg)
    torch.testing.assert_close(posture['desired_rate'], momentum['desired_rate'])
    assert (posture['torque']-momentum['torque']).norm() > .01


def test_offline_and_batched_feedback_match_without_com_or_pelvis(momentum_only_cfg):
    state = standing_state(WBCACCTorchModel())
    reference = {k: state[k].clone() for k in ('q', 'v', 'momentum')}
    reference['q'][:, 7:] += .003
    reference['v'][:, 6:] += .02
    reference['momentum'] += .1
    rate, tasks = reference_tasks(state, reference, state['q'].new_zeros((1, 8)),
                                 momentum_only_cfg, torch.ones((1, 2), dtype=torch.bool))
    current_np = {k: state[k][0].numpy() for k in ('M', 'q', 'v', 'momentum')}
    reference_np = {k: v[0].numpy() for k, v in reference.items()}
    # The independent ACC reader also validates its legacy positive soft-contact
    # weight interval, although no contact objective is constructed here.
    offline_cfg = copy.copy(momentum_only_cfg)
    offline_cfg.contact_weight_min = .1
    expected_rate, expected_tasks = build_reference_tasks(current_np, reference_np, np.zeros(2), offline_cfg)
    np.testing.assert_allclose(rate[0].numpy(), expected_rate)
    assert len(tasks) == len(expected_tasks) == 1
    assert expected_tasks[0].name == 'posture'
    np.testing.assert_allclose(tasks[0][0][0].numpy(), expected_tasks[0].jacobian)
    np.testing.assert_allclose(tasks[0][1][0].numpy(), expected_tasks[0].target_minus_bias)


def checkpoint_feedback():
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'configure_checkpoint_feedback')
    namespace = {'math': math}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), '<checkpoint_feedback>', 'exec'), namespace)
    return namespace['configure_checkpoint_feedback']


def test_reference_rate_requests_acceleration_at_zero_momentum_error(momentum_only_cfg):
    state = standing_state(WBCACCTorchModel())
    reference = {k: state[k].clone() for k in ('q', 'v', 'momentum')}
    baseline = solve(state, reference, momentum_only_cfg)
    reference['momentum_rate'] = state['q'].new_tensor([[4., -2., 1., .3, -.45, .15]])
    result = solve(state, reference, momentum_only_cfg)
    torch.testing.assert_close(result['desired_rate'], reference['momentum_rate'])
    assert (result['torque']-baseline['torque']).norm() > .01
    offline_cfg = copy.copy(momentum_only_cfg)
    offline_cfg.contact_weight_min = .1
    rate, tasks = build_reference_tasks(
        {k: state[k][0].numpy() for k in ('M', 'q', 'v', 'momentum')},
        {k: v[0].numpy() for k, v in reference.items()}, np.zeros(2), offline_cfg)
    np.testing.assert_allclose(rate, reference['momentum_rate'][0].numpy())
    assert len(tasks) == 1


def test_feedforward_derivative_does_not_cross_clip_boundaries():
    from wbc_acc_contact_policy import finite_difference
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'configure_momentum_feedforward')
    namespace = {'torch': torch, 'math': math, 'finite_difference': finite_difference}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), '<feedforward>', 'exec'), namespace)
    configure = namespace['configure_momentum_feedforward']
    # Two linear ramps separated by a discontinuity, then a one-frame clip.
    values = torch.tensor([0., .02, .04, 100., 99.96, 99.92, -20.], dtype=torch.float64)

    class Term:
        references = None

        def _reference_states(self):
            self.references = {'momentum': values[:, None].repeat(1, 6)}

    motion = SimpleNamespace(fps=50., clip_slices=[(0, 3), (3, 6), (6, 7)])
    disabled = Term()
    original = disabled._reference_states
    configure(disabled, motion, 0.)
    assert disabled._reference_states == original
    term = Term()
    configure(term, motion, 1.)
    term._reference_states()
    expected = torch.tensor([1., 1., 1., -2., -2., -2., 0.], dtype=torch.float64)
    torch.testing.assert_close(term.references['momentum_rate'], expected[:, None].repeat(1, 6))
    torch.testing.assert_close(term.references['momentum'][:, 0], values)
    # Rebuilding references must not double-add the feedforward.
    term._reference_states()
    torch.testing.assert_close(term.references['momentum_rate'][:, 0], expected)
    for bad in (-1., float('inf'), float('nan')):
        with pytest.raises(ValueError):
            configure(Term(), motion, bad)


def tilt_helpers():
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in ('tilt_momentum_rate', 'configure_momentum_tilt')]
    namespace = {'torch': torch, 'math': math}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), '<tilt>', 'exec'), namespace)
    return namespace


def test_tilt_correction_restores_roll_and_does_not_require_heading_or_position():
    from wbc_acc_torch_model import rotation_xyzw
    helper = tilt_helpers()['tilt_momentum_rate']
    def frame(rotation):
        return {'frames': {'Trunk': {'rotation': rotation}}}
    angle = .2
    roll = rotation_xyzw(torch.tensor([[math.sin(angle/2), 0., 0., math.cos(angle/2)]], dtype=torch.float64))
    yaw = rotation_xyzw(torch.tensor([[0., 0., math.sin(.7), math.cos(.7)]], dtype=torch.float64))
    upright = torch.eye(3, dtype=torch.float64)[None]
    expected = torch.tensor([[0., 0., 0., -60.*math.sin(angle), 0., 0.]], dtype=torch.float64)
    # Inputs intentionally contain no COM, root translation, velocities or joints.
    torch.testing.assert_close(helper(frame(roll), frame(upright), 60.), expected)
    torch.testing.assert_close(helper(frame(roll), frame(yaw), 60.), expected)
    torch.testing.assert_close(helper(frame(yaw), frame(upright), 60.), torch.zeros_like(expected))
    rotated = helper(frame(yaw@roll), frame(upright), 60.)
    torch.testing.assert_close(rotated[:, 3:], (yaw@expected[:, 3:, None]).squeeze(-1))
    assert abs(rotated[0, 5]) < 1e-12
    # Arbitrary translations, even independently changed, cannot alter the target.
    state, reference = frame(roll), frame(upright)
    state['com'], reference['com'] = torch.randn(1, 3)*100, torch.randn(1, 3)*100
    torch.testing.assert_close(helper(state, reference, 60.), expected)


def test_tilt_wrapper_keeps_feedforward_and_reference_immutable(momentum_only_cfg):
    helpers = tilt_helpers()
    state = standing_state(WBCACCTorchModel())
    reference = copy.deepcopy(state)
    reference['momentum_rate'] = torch.ones_like(state['momentum'])
    original_rate = reference['momentum_rate'].clone()
    reference['frames']['Trunk']['rotation'] = torch.eye(3, dtype=torch.float64)[None]
    observed = []
    def capture(s, r, *args, **kwargs):
        observed.append(r)
        return reference_tasks(s, r, state['q'].new_zeros((1, 8)), momentum_only_cfg,
                               torch.ones((1, 2), dtype=torch.bool))
    term = SimpleNamespace(solver=SimpleNamespace(solve=capture))
    helpers['configure_momentum_tilt'](term, 0.)
    assert term.solver.solve is capture
    helpers['configure_momentum_tilt'](term, 60.)
    rate, tasks = term.solver.solve(state, reference)
    torch.testing.assert_close(rate, original_rate+helpers['tilt_momentum_rate'](state, reference, 60.))
    torch.testing.assert_close(reference['momentum_rate'], original_rate)
    assert observed[-1] is not reference
    assert len(tasks) == 1  # Joint posture only; no separate orientation task.
    for invalid in (-1., float('inf'), float('nan')):
        with pytest.raises(ValueError):
            helpers['configure_momentum_tilt'](term, invalid)


@pytest.mark.parametrize('anchor', ['midpoint', 'slower_reference_foot'])
def test_relative_com_feedback_ignores_independent_global_translations(anchor):
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'configure_relative_com']
    ns = {'torch': torch, 'math': math, 'FEET': ('left_foot_link', 'right_foot_link'),
          'relative_com_momentum_rate': relative_com_momentum_rate}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), '<relative_com>', 'exec'), ns)
    state = standing_state(WBCACCTorchModel())
    reference = copy.deepcopy(state)
    reference['com'][:, 0] += .01
    expected = ns['relative_com_momentum_rate'](state, reference, 40., anchor)
    assert expected[0, 0] > 0
    torch.testing.assert_close(expected[0, 0], state['mass']*.4)
    assert expected[:, 1:].count_nonzero() == 0
    for value, shift in ((state, [100., -20., 40.]), (reference, [-300., 60., -12.])):
        shift = value['com'].new_tensor(shift)
        value['com'] += shift
        for frame in value['frames'].values():
            frame['position'] += shift
    torch.testing.assert_close(ns['relative_com_momentum_rate'](state, reference, 40., anchor), expected,
                               atol=1e-10, rtol=1e-10)
    reference['momentum_rate'] = torch.ones_like(expected)
    saved_rate = reference['momentum_rate'].clone()
    def capture(s, r):
        return r['momentum_rate']
    term = SimpleNamespace(solver=SimpleNamespace(solve=capture))
    ns['configure_relative_com'](term, 0., anchor)
    assert term.solver.solve is capture
    ns['configure_relative_com'](term, 40., anchor)
    torch.testing.assert_close(term.solver.solve(state, reference), saved_rate+expected)
    torch.testing.assert_close(reference['momentum_rate'], saved_rate)
    for invalid in (-1., float('inf'), float('nan')):
        with pytest.raises(ValueError):
            ns['configure_relative_com'](term, invalid)


def test_slower_reference_foot_selects_same_side_for_both_com_vectors():
    feet = ('left_foot_link', 'right_foot_link')
    com = torch.zeros((3, 3), dtype=torch.float64)
    state = dict(com=com.clone(), mass=2., frames={})
    reference = dict(com=com.clone(), frames={})
    for i, foot in enumerate(feet):
        position = com.clone()
        position[:, 0] = (.1, -.2)[i]
        state['frames'][foot] = dict(position=position)  # No actual speed is needed.
        velocity = torch.zeros((3, 6), dtype=torch.float64)
        velocity[:, 0] = torch.tensor(([.1, .8, .2], [.8, .1, .2])[i])
        velocity[:, 3:] = (1000., 0.)[i]  # Angular speed must not affect selection.
        reference['frames'][foot] = dict(position=com.clone(), velocity=velocity)
    rate = relative_com_momentum_rate(state, reference, 4., 'slower_reference_foot')
    expected = torch.zeros((3, 6), dtype=torch.float64)
    expected[:, 0] = torch.tensor([.8, -1.6, .8])  # Left, right, exact tie -> left.
    torch.testing.assert_close(rate, expected)
    reference['com_anchor_index'] = torch.ones(3, dtype=torch.long)
    rate = relative_com_momentum_rate(state, reference, 4., 'slower_reference_foot')
    expected[:, 0] = -1.6
    torch.testing.assert_close(rate, expected)


def test_reference_support_hysteresis_holds_near_ties_and_restarts_at_clip_boundary():
    tree = ast.parse((ROOT/'scripts/rsl_rl/eval_force_contacts.py').read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'reference_support_indices')
    ns = {'torch': torch, 'math': math}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), '<support_indices>', 'exec'), ns)
    velocities = torch.zeros((6, 2, 6), dtype=torch.float64)
    velocities[:, :, 0] = torch.tensor([[.1, .11], [.11, .1], [.14, .1],
                                       [.1, .11], [.115, .1], [.14, .1]], dtype=torch.float64)
    select = ns['reference_support_indices']
    torch.testing.assert_close(select(velocities, [(0, 3), (3, 6)], 0.), torch.tensor([0, 1, 1, 0, 1, 1]))
    torch.testing.assert_close(select(velocities, [(0, 3), (3, 6)], .02), torch.tensor([0, 0, 1, 0, 0, 1]))
    torch.testing.assert_close(select(velocities, [(0, 6)], .02), torch.tensor([0, 0, 1, 1, 1, 1]))
    for invalid in (-1., float('inf'), float('nan')):
        with pytest.raises(ValueError):
            select(velocities, [(0, 6)], invalid)


@pytest.mark.parametrize('com_gain,pelvis_weight', [(40., 5.), (0., 0.)])
def test_checkpoint_replay_restores_recorded_objectives(com_gain, pelvis_weight):
    controller = SimpleNamespace(com_position_gain=-1., pelvis_weight=-1.)
    checkpoint_feedback()(controller, {'com_position_gain': com_gain, 'pelvis_weight': pelvis_weight})
    assert controller.com_position_gain == com_gain
    assert controller.pelvis_weight == pelvis_weight


@pytest.mark.parametrize('saved_gain', [None, 0., 40.])
def test_checkpoint_relative_feedback_is_opt_in_for_archived_runs(saved_gain):
    controller = SimpleNamespace(relative_com_position_gain=40.)
    saved = {'com_position_gain': 0., 'pelvis_weight': 5.}
    if saved_gain is not None:
        saved['relative_com_position_gain'] = saved_gain
    checkpoint_feedback()(controller, saved)
    expected = 0. if saved_gain is None else saved_gain
    assert controller.relative_com_position_gain == saved['relative_com_position_gain'] == expected
    legacy = {'com_position_gain': 40., 'pelvis_weight': 5.}
    checkpoint_feedback()(SimpleNamespace(), legacy)
    assert 'relative_com_position_gain' not in legacy


@pytest.mark.parametrize('bad', [-1., float('nan'), float('inf')])
@pytest.mark.parametrize('field', ['com_position_gain', 'pelvis_weight', 'relative_com_position_gain'])
def test_checkpoint_replay_rejects_invalid_feedback(field, bad):
    saved = {'com_position_gain': 0., 'pelvis_weight': 0., field: bad}
    with pytest.raises(ValueError, match='Invalid training controller setting'):
        checkpoint_feedback()(SimpleNamespace(), saved)

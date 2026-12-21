"""Cartesian task geometry, reference gating, QP integration, and replay compatibility."""
import ast
import copy
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
import pytest
import torch

from test_wbc_acc_gpu import cfg, threads, standing_state, WBCACCModel, WBCACCTorchModel, DEVICES
from test_wbc_force_objectives import force_cfg, checkpoint_feedback, ROOT
from wbc_acc_gpu_control import FEET, select_state
from wbc_acc_torch_model import mv
from wbc_force_gpu_control import WBCCornerForcePDGPUQP, encode_force_capacities
from wbc_foot_point_tracking import FOOT_POINT_TRACKING_DEFAULTS, sole_point_state


def compact_reference(state):
    ref = {key: state[key].clone() for key in ('q', 'v', 'com', 'momentum')}
    ref['frames'] = {name: {key: value[key].clone() for key in ('position', 'rotation', 'velocity')}
                     for name, value in state['frames'].items()}
    return ref


def solve(solver, state, ref, caps=None):
    n = len(state['q'])
    if caps is None:
        caps = state['q'].new_full((n, 8), .8)
    result = solver.solve(state, ref, encode_force_capacities(caps, 8),
        torch.ones((n, 2, 4), dtype=torch.bool), state['q'].new_full((n, 23), 60.))
    assert not result['failed'].any()
    return result


def test_disabled_task_preserves_archived_qp_exactly(force_cfg):
    for name, value in FOOT_POINT_TRACKING_DEFAULTS.items():
        setattr(force_cfg, name, value)
    model = WBCACCTorchModel()
    state = standing_state(model)
    ref = compact_reference(state)
    ref['q'][:, 7:] += .002
    expected_cfg = copy.copy(force_cfg)
    for name in FOOT_POINT_TRACKING_DEFAULTS:
        delattr(expected_cfg, name)
    old = solve(WBCCornerForcePDGPUQP(expected_cfg), state, ref)
    new = solve(WBCCornerForcePDGPUQP(force_cfg), state, ref)
    for key in ('torque', 'acceleration', 'point_forces', 'desired_rate'):
        torch.testing.assert_close(new[key], old[key], atol=0., rtol=0.)
    assert 'foot_point_tracking_weights' not in new


def test_training_defaults_enable_release_z_without_overrides(force_cfg):
    state = standing_state(WBCACCTorchModel())
    ref = compact_reference(state)
    ref['frames'][FEET[0]]['position'][:, 2] += .03
    solver = WBCCornerForcePDGPUQP(force_cfg)
    assert solver.foot_point_tracking_enabled
    assert solver.torque_smoothing_weight == 0.
    assert not force_cfg.learned_posture_gains
    result = solve(solver, state, ref)
    torch.testing.assert_close(result['foot_point_tracking_weights'], state['q'].new_tensor([[10., 1.]]))
    torch.testing.assert_close(result['foot_point_release_z_weights'], state['q'].new_tensor([[10., 0.]]))
    motion_tasks, _ = solver.additional_motion_tasks(state, ref)
    # The lifting foot uses release Z; its ordinary XY rows remain active.
    ordinary_left = motion_tasks[0][0].reshape(1, 4, 3, -1)
    assert ordinary_left[..., 2, :].count_nonzero() == 0
    assert ordinary_left[..., :2, :].count_nonzero() > 0
    # A zero wrench map leaves the new Z rows equal to the kinematic Jacobian.
    release_tasks = solver.additional_force_tasks(state, ref, state['M'].new_zeros((1, 29, 32)))
    assert release_tasks[0][0][..., :29].count_nonzero() > 0
    torch.testing.assert_close(release_tasks[0][2], state['q'].new_tensor([10./4.]))
    assert result['torque'].abs().max() <= 60.+2.e-5


def test_corner_kinematics_and_bias_match_independent_finite_differences(force_cfg):
    model, independent = WBCACCTorchModel(), WBCACCModel()
    state = standing_state(model)
    q = state['q'][0].numpy().copy()
    rng = np.random.default_rng(42)
    q[7:] += rng.normal(0., .05, 23)
    v = rng.normal(0., .2, 29)
    state = model.state(torch.tensor(q)[None], torch.tensor(v)[None])
    dt = 1.e-6
    minus = independent.state(pin.integrate(independent.model, q, -dt*v), v)
    plus = independent.state(pin.integrate(independent.model, q, dt*v), v)
    points = WBCCornerForcePDGPUQP(force_cfg).contact_points('cpu', torch.float64)
    for i, foot in enumerate(FEET):
        actual = sole_point_state(state['frames'][foot], points[i], dynamics=True)
        positions, velocities = [], []
        for endpoint in (minus, plus):
            frame = endpoint['frames'][foot]
            offsets = points[i].numpy() @ frame['rotation'].T
            positions.append(frame['position']+offsets)
            velocities.append(frame['velocity'][:3]+np.cross(frame['velocity'][3:], offsets))
        np.testing.assert_allclose(actual['velocity'][0], (positions[1]-positions[0])/(2*dt), atol=1.e-8)
        np.testing.assert_allclose(actual['bias'][0], (velocities[1]-velocities[0])/(2*dt), atol=1.e-8)
        torch.testing.assert_close(mv(actual['J'], state['v'][:, None]), actual['velocity'], atol=1.e-12, rtol=0.)


def test_reference_clearance_controls_weight_even_with_zero_or_full_caps(force_cfg):
    force_cfg.foot_point_support_weight = 2.
    force_cfg.foot_point_swing_weight = 10.
    state = standing_state(WBCACCTorchModel(), 3)
    ref = compact_reference(state)
    solver = WBCCornerForcePDGPUQP(force_cfg)
    points = solver.contact_points('cpu', torch.float64)
    heights = state['q'].new_tensor([.005, .0125, .02])
    for i, foot in enumerate(FEET):
        z = sole_point_state(ref['frames'][foot], points[i])['position'][..., 2].amin(-1)
        ref['frames'][foot]['position'][:, 2] += heights-z
    zero = solve(solver, state, ref, state['q'].new_zeros((3, 8)))
    full = solve(solver, state, ref, state['q'].new_ones((3, 8)))
    expected = state['q'].new_tensor([2., 6., 10.])[:, None].expand(-1, 2)
    torch.testing.assert_close(zero['foot_point_tracking_weights'], expected)
    for key in ('foot_point_reference_swing', 'foot_point_tracking_weights', 'foot_point_desired_acceleration'):
        torch.testing.assert_close(full[key], zero[key], atol=0., rtol=0.)
    assert zero['point_forces'].count_nonzero() == 0
    # Actual foot height changes tracking errors, never the reference phase/weight.
    raised = copy.deepcopy(state)
    for foot in FEET:
        raised['frames'][foot]['position'][:, 2] += .3
    _, diagnostics = solver.additional_motion_tasks(raised, ref)
    torch.testing.assert_close(diagnostics['foot_point_tracking_weights'], expected)


def test_support_task_tracks_reference_sliding_and_normalizes_four_corners(force_cfg):
    force_cfg.foot_point_support_weight = 8.
    force_cfg.foot_point_swing_weight = 20.
    state = standing_state(WBCACCTorchModel())
    ref = compact_reference(state)
    for foot in FEET:
        ref['frames'][foot]['position'][:, 0] += .01
        ref['frames'][foot]['velocity'][:, 0] = .2
    tasks, diagnostics = WBCCornerForcePDGPUQP(force_cfg).additional_motion_tasks(state, ref)
    expected = force_cfg.foot_point_position_gain*.01+force_cfg.foot_point_velocity_gain*.2
    torch.testing.assert_close(diagnostics['foot_point_desired_acceleration'][..., 0], torch.full((1, 2, 4), expected, dtype=torch.float64))
    assert len(tasks) == 2 and all(task[0].shape == (1, 12, 29) for task in tasks)
    for task in tasks:
        torch.testing.assert_close(task[2], torch.tensor([2.], dtype=torch.float64))


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_cartesian_task_changes_torque_and_reduces_its_tracking_residual(force_cfg, axis):
    # Isolate ordinary XYZ tracking from the default release-aware replacement.
    force_cfg.foot_point_swing_weight = 0.
    force_cfg.foot_point_support_weight = 0.
    force_cfg.foot_point_release_z_weight = 0.
    state = standing_state(WBCACCTorchModel())
    ref = compact_reference(state)
    ref['frames'][FEET[0]]['position'][:, axis] += .02
    ref['frames'][FEET[0]]['velocity'][:, axis] += .1
    caps = state['q'].new_tensor([[0., 0., 0., 0., .8, .8, .8, .8]])
    baseline = solve(WBCCornerForcePDGPUQP(force_cfg), state, ref, caps)
    force_cfg.foot_point_swing_weight = force_cfg.foot_point_support_weight = 100.
    solver = WBCCornerForcePDGPUQP(force_cfg)
    result = solve(solver, state, ref, caps)
    tasks, _ = solver.additional_motion_tasks(state, ref)
    def error(acceleration):
        return sum((mv(j, acceleration)-target).square().sum()*weight[0] for j, target, weight in tasks)
    assert error(result['acceleration']) < error(baseline['acceleration'])
    assert (result['torque']-baseline['torque']).abs().max() > .001
    assert result['point_forces'][:, 0].count_nonzero() == 0
    assert result['torque'].abs().max() <= 60.+2.e-5


def test_rotating_foot_points_request_yaw_correction(force_cfg):
    force_cfg.foot_point_support_weight = 10.
    state = standing_state(WBCACCTorchModel())
    ref = compact_reference(state)
    foot = FEET[0]
    ref['frames'][foot]['rotation'] = torch.tensor(pin.exp3(np.array([0., 0., .1])))[None] @ ref['frames'][foot]['rotation']
    ref['frames'][foot]['velocity'][:, 5] = .2
    _, d = WBCCornerForcePDGPUQP(force_cfg).additional_motion_tasks(state, ref)
    # The foot origin is unchanged; the corners still see orientation and angular-velocity errors.
    assert d['foot_point_position_error'][:, 0, :, :2].norm() > .001
    assert d['foot_point_velocity_error'][:, 0, :, :2].norm() > .001
    assert d['foot_point_desired_acceleration'][:, 0, :, :2].norm() > .1


def test_reference_floor_padding_does_not_create_false_swing_or_mutate_cache(force_cfg):
    force_cfg.foot_point_support_weight = 1.
    force_cfg.foot_point_swing_weight = 10.
    state = standing_state(WBCACCTorchModel(), 2)
    ref = compact_reference(state)
    padding = state['q'].new_tensor([.01, .04])
    ref['foot_point_floor_lift_m'] = padding
    for foot in FEET:
        ref['frames'][foot]['position'][:, 2] += padding
    before = copy.deepcopy(ref)
    _, d = WBCCornerForcePDGPUQP(force_cfg).additional_motion_tasks(state, ref)
    torch.testing.assert_close(d['foot_point_position_error'], torch.zeros_like(d['foot_point_position_error']), atol=1.e-15, rtol=0.)
    assert not d['foot_point_reference_swing'].any()
    for foot in FEET:
        torch.testing.assert_close(ref['frames'][foot]['position'], before['frames'][foot]['position'], atol=0., rtol=0.)


def test_runtime_reference_cache_retains_clip_floor_offsets_for_resets():
    path = ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/t1_wbc_force2/wbc_force_action.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'WBCForceAction')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_reference_states')
    class Base:
        def _reference_states(self):
            self.references = {'q': torch.zeros((4, 30), dtype=torch.float64)}
    node = ast.ClassDef(name='Action', bases=[ast.Name(id='Base', ctx=ast.Load())], keywords=[], body=[method], decorator_list=[])
    namespace = dict(Base=Base)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    term = namespace['Action']()
    motion = SimpleNamespace(clip_floor_lift_m=torch.tensor([.01, .04]), frame_clip_ids=torch.tensor([0, 0, 1, 1]))
    term._env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(motion=motion)))
    term.solver = SimpleNamespace(foot_point_tracking_enabled=True)
    term._reference_states()
    selected = select_state(term.references, torch.tensor([2, 0, 3]))
    torch.testing.assert_close(selected['foot_point_floor_lift_m'], torch.tensor([.04, .01, .04], dtype=torch.float64))


@pytest.mark.parametrize('saved_weights', [None, (10., 2., 0.), (10., 1., 10.)])
def test_checkpoint_restoration_distinguishes_old_and_enabled_runs(force_cfg, saved_weights):
    current = copy.copy(force_cfg)
    saved = dict(com_position_gain=0., pelvis_weight=5.)
    if saved_weights:
        saved.update(foot_point_swing_weight=saved_weights[0], foot_point_support_weight=saved_weights[1],
                     foot_point_position_gain=100., foot_point_velocity_gain=20.)
        if saved_weights[2]:
            saved['foot_point_release_z_weight'] = saved_weights[2]
    checkpoint_feedback()(current, saved)
    for name, default in FOOT_POINT_TRACKING_DEFAULTS.items():
        assert getattr(current, name) == saved[name]
        if saved_weights is None:
            assert saved[name] == default


@pytest.mark.parametrize('name', list(FOOT_POINT_TRACKING_DEFAULTS))
@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_invalid_settings_fail_before_solving(force_cfg, name, value):
    setattr(force_cfg, name, value)
    with pytest.raises(ValueError, match=name):
        WBCCornerForcePDGPUQP(force_cfg)


def test_degenerate_phase_interval_is_rejected(force_cfg):
    force_cfg.foot_point_swing_height_high = force_cfg.foot_point_swing_height_low
    with pytest.raises(ValueError, match='must exceed'):
        WBCCornerForcePDGPUQP(force_cfg)


def test_release_rows_match_forward_dynamics_after_removing_own_wrench(force_cfg):
    force_cfg.foot_point_swing_weight = 10.
    force_cfg.foot_point_support_weight = 1.
    force_cfg.foot_point_release_z_weight = 1000.
    state = standing_state(WBCACCTorchModel(), 2)
    ref = compact_reference(state)
    ref['frames'][FEET[0]]['position'][:, 2] += .03
    ref['frames'][FEET[1]]['position'][1, 2] += .03
    solver = WBCCornerForcePDGPUQP(force_cfg)
    points = solver.contact_points('cpu', torch.float64)
    mu = solver.friction
    rays = state['q'].new_tensor([[0., 0., -mu, mu], [mu, -mu, 0., 0.], [1., 1., 1., 1.]])
    kinematics = [sole_point_state(state['frames'][foot], points[i], dynamics=True)
                  for i, foot in enumerate(FEET)]
    jac = torch.stack([k['J'] for k in kinematics], 1)
    gmap = (jac.transpose(-1, -2)@rays).permute(0, 3, 1, 2, 4).reshape(2, 29, 32)
    result = solve(solver, state, ref)
    x = torch.cat((result['acceleration'], result['rho']), -1)
    generalized_torque = torch.cat((torch.zeros((2, 6), dtype=torch.float64), result['torque']), -1)
    tasks = solver.additional_force_tasks(state, ref, gmap)
    for i, (j, target, weight) in enumerate(tasks):
        other_rho = result['rho'].clone()
        other_rho[:, i*16:(i+1)*16] = 0.
        released_qdd = torch.linalg.solve(state['M'],
            (generalized_torque-state['bias']+mv(gmap, other_rho))[..., None]).squeeze(-1)
        expected = mv(kinematics[i]['J'][..., 2, :], released_qdd)
        torch.testing.assert_close(mv(j, x), expected, atol=2.e-7, rtol=0.)
        assert (j[..., 29+(1-i)*16:29+(2-i)*16] == 0).all()
    assert tasks[0][2].min() == 250.
    assert tasks[1][2][0] == 0.
    assert result['torque'].abs().max() <= 60.+2.e-5


def test_release_replaces_only_swing_z_and_zero_force_recovers_ordinary_acceleration(force_cfg):
    force_cfg.foot_point_swing_weight = 10.
    force_cfg.foot_point_support_weight = 1.
    force_cfg.foot_point_release_z_weight = 0.
    state = standing_state(WBCACCTorchModel(), 3)
    ref = compact_reference(state)
    ref['frames'][FEET[0]]['position'][:, 2] += torch.tensor([0., .0125, .03])
    old_solver = WBCCornerForcePDGPUQP(force_cfg)
    old, _ = old_solver.additional_motion_tasks(state, ref)
    force_cfg.foot_point_release_z_weight = 1000.
    new_solver = WBCCornerForcePDGPUQP(force_cfg)
    new, d = new_solver.additional_motion_tasks(state, ref)
    for foot in range(2):
        a, b = old[foot][0].reshape(3, 4, 3, 29), new[foot][0].reshape(3, 4, 3, 29)
        torch.testing.assert_close(a[..., :2, :], b[..., :2, :], atol=0., rtol=0.)
        torch.testing.assert_close(b[..., 2, :], a[..., 2, :]*(1-d['foot_point_reference_swing'][:, foot]).sqrt()[:, None, None])
    torch.testing.assert_close(old[1][0], new[1][0], atol=0., rtol=0.)
    # Disabled force columns cannot influence a release prediction, even if
    # their latent QP coefficients are nonzero.
    gmap = state['M'].new_zeros((3, 29, 32))
    release = new_solver.additional_force_tasks(state, ref, gmap)
    for j, target, weight in release:
        assert j[..., 29:].count_nonzero() == 0


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('release_weight', [0., 10., 1000.])
def test_shared_tasks_preserve_direct_mass_solve_qp_and_refresh_targets(force_cfg, device, release_weight):
    """Compare the optimized assembly to the original full force-ray solve."""
    force_cfg.foot_point_release_z_weight = release_weight
    model = WBCACCTorchModel(device)
    state = standing_state(model, 3)
    q = state['q'].clone()
    q[:, 7:] += .04*torch.sin(torch.arange(69, device=device).reshape(3, 23))
    velocity = .2*torch.cos(torch.arange(87, device=device).reshape(3, 29)).double()
    state = model.state(q, velocity)
    ref = compact_reference(state)
    ref['foot_point_floor_lift_m'] = q.new_tensor([0., .01, .04])
    solver = WBCCornerForcePDGPUQP(force_cfg)
    legacy = WBCCornerForcePDGPUQP(force_cfg)
    points = solver.contact_points(device, torch.float64)

    def direct_tasks(current, reference, gmap):
        motion, diagnostics = legacy.additional_motion_tasks(current, reference)
        release = []
        if release_weight:
            response = torch.linalg.solve(current['M'], gmap)
            for i, foot in enumerate(FEET):
                actual = sole_point_state(current['frames'][foot], points[i], dynamics=True)
                j = actual['J'][..., 2, :]
                forces = gmap.new_zeros((len(q), 4, 32))
                columns = slice(i*16, (i+1)*16)
                forces[..., columns] = -j@response[..., columns]
                target = diagnostics['foot_point_desired_acceleration'][:, i, :, 2]-actual['bias'][..., 2]
                release.append((torch.cat((j, forces), -1), target,
                                release_weight*diagnostics['foot_point_reference_swing'][:, i]/4.))
        return motion, release, diagnostics

    legacy.additional_tasks = direct_tasks
    caps = q.new_tensor([[.7]*8, [0.]*4+[.5]*4, [.4]*4+[0.]*4])
    actions = encode_force_capacities(caps, 8)
    masks = torch.ones((3, 2, 4), device=device, dtype=torch.bool)
    masks[0, 0, 0] = False
    for shift in (0., .02):
        # Reuse both controller objects while replacing/mutating reference data.
        # The release preparation must always belong to this solve.
        for i, foot in enumerate(FEET):
            height = sole_point_state(ref['frames'][foot], points[i])['position'][..., 2].amin(-1)
            ref['frames'][foot]['position'][:, 2] += q.new_tensor([0., .0125, .03])-height+ref['foot_point_floor_lift_m']+shift
            ref['frames'][foot]['velocity'][:, 0] += .1
        expected = legacy.solve(state, ref, actions, masks, q.new_full((3, 23), 60.))
        actual = solver.solve(state, ref, actions, masks, q.new_full((3, 23), 60.))
        assert not expected['failed'].any()
        torch.testing.assert_close(actual['failed'], expected['failed'])
        for key in ('torque', 'acceleration', 'point_forces'):
            torch.testing.assert_close(actual[key], expected[key], atol=2.e-7, rtol=1.e-8)
        for key in expected:
            if key.startswith('foot_point_'):
                torch.testing.assert_close(actual[key], expected[key], atol=0., rtol=0.)


def test_release_mass_factorization_failure_remains_visible_per_environment(force_cfg):
    state = standing_state(WBCACCTorchModel(), 2)
    ref = compact_reference(state)
    ref['frames'][FEET[0]]['position'][:, 2] += .03
    state['M'][0] = 0.
    solver = WBCCornerForcePDGPUQP(force_cfg)
    tasks = solver.additional_force_tasks(state, ref, state['q'].new_ones((2, 29, 32)))
    for jacobian, _, _ in tasks:
        assert not torch.isfinite(jacobian[0]).all()
        assert torch.isfinite(jacobian[1]).all()

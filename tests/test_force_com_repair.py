"""Independent geometry/centroidal checks for the offline reference optimizer."""
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from repair_force_com import (ReferenceModel, DEFAULT_MODEL, derivative,
                             second_derivative, solve_support, balance_score,
                             poses_from_values, export_values, validate_arrays, quadratic_solve)
from scipy import sparse


def static_signals(com_x):
    points = np.array([[[x, y, 0.] for x in (-.06, .06) for y in (-.03, .03)],
                       [[x, y+.2, .04] for x in (-.06, .06) for y in (-.03, .03)]])
    return dict(com=np.tile([com_x, 0., .5], (8, 1)), points=np.tile(points, (8, 1, 1, 1)),
                force=np.tile([0., 0., 10.*9.81], (8, 1)), moment=np.zeros((8, 3)))


def test_adjacent_curvature_has_no_alternating_null_mode():
    n, fps = 11, 50.
    time = np.arange(n)/fps
    np.testing.assert_allclose(derivative(n, fps)@time, 1., atol=1.e-14)
    np.testing.assert_allclose(second_derivative(n, fps)@(time**2), 2., atol=1.e-12)
    assert np.min(np.abs(second_derivative(n, fps)@((-1.)**np.arange(n)))) > fps**2


def test_feasible_iteration_limited_solution_is_retained_across_osqp_versions():
    identity = sparse.eye(3, format='csc')
    x, info = quadratic_solve(identity, np.ones(3), identity, np.full(3, -2.), np.full(3, 2.),
                             np.zeros(3), max_iterations=1)
    assert np.isfinite(x).all() and np.max(np.abs(x)) <= 2.
    assert info['status'].lower() == 'maximum iterations reached'
    assert not info['converged']


def test_static_support_moves_com_towards_available_foot_and_respects_friction():
    signals = static_signals(.1)
    _, _, before = solve_support(signals, 10., 50., 0., max_shift=0.)
    delta, forces, after = solve_support(signals, 10., 50., 0.)
    assert np.all(delta[:, 0] < -.005)
    assert np.max(np.abs(delta[:, 1])) < 1.e-6
    assert balance_score(after) < balance_score(before)*.4
    assert np.max(np.abs(forces[:, 1])) < 1.e-3
    assert np.min(forces[..., 2]) >= -1.e-3
    assert np.max(np.abs(forces[..., 0])+np.abs(forces[..., 1])-.6*forces[..., 2]) < 1.e-3


def test_supported_static_reference_is_preserved_and_world_translation_is_irrelevant():
    signals = static_signals(0.)
    delta, _, _ = solve_support(signals, 10., 50., 0.)
    assert np.max(np.abs(delta)) < 1.e-6
    shifted = {k: v.copy() for k, v in signals.items()}
    shifted['com'] += [3., -2., 0.]
    shifted['points'] += [3., -2., 0.]
    actual, _, _ = solve_support(shifted, 10., 50., 0.)
    np.testing.assert_allclose(actual, delta, atol=1.e-6)


def test_com_and_foot_jacobians_match_finite_difference_and_export_rebuilds_velocities():
    robot = ReferenceModel(mj.MjModel.from_xml_path(str(DEFAULT_MODEL)))
    source = dict(np.load(ROOT/'retargeted_motion/training_showcase30/20_side_step_left.npz', allow_pickle=False))
    poses = poses_from_values(source, robot.model)
    q = poses[150]
    com, points, jc, jp = robot.frame(q, jacobian=True)
    for i, qid in enumerate(robot.qids):
        minus, plus = q.copy(), q.copy()
        minus[qid] -= 1.e-6; plus[qid] += 1.e-6
        cm, pm = robot.frame(minus); cp, pp = robot.frame(plus)
        np.testing.assert_allclose(jc[:, i], (cp-cm)/2.e-6, atol=2.e-8)
        np.testing.assert_allclose(jp[..., i], (pp-pm)/2.e-6, atol=2.e-8)
    changed = poses.copy()
    changed[:, 0] += .001*np.sin(np.arange(len(poses))*.02)
    exported = export_values(source, changed, robot.model, 50.)
    validate_arrays(exported, source)
    np.testing.assert_allclose(exported['body_lin_vel_w'], np.gradient(exported['body_pos_w'].astype(float), .02, axis=0), atol=5.e-6)
    np.testing.assert_array_equal(exported['joint_names'], source['joint_names'])


def test_corrupt_input_shape_is_an_operational_error_even_without_a_separate_template():
    source = dict(np.load(ROOT/'retargeted_motion/training_showcase30/20_side_step_left.npz', allow_pickle=False))
    source['joint_vel'] = source['joint_vel'][:-1]
    with pytest.raises(ValueError, match='joint_vel'):
        validate_arrays(source, source)

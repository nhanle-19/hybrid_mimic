"""Geometric and preservation checks for the staged locomotion repair."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from repair_t1_foot_clearance import (
    DEFAULT_MODEL, DEFAULT_PLAN, ROOT, FootProjector, box_separation,
    clearance_envelope, export_values, poses_from_values, require_training_source,
)


def test_oriented_box_clearance_is_rigid_transform_invariant():
    centers = np.array([[0., 0., 0.], [0., .105, 0.]])
    rotations = np.tile(np.eye(3), (2, 1, 1))
    size = np.tile([.1115, .05, .015], (2, 1))
    assert box_separation(centers, rotations, size) == pytest.approx(.005)
    centers[1, 1] = .09
    assert box_separation(centers, rotations, size) == pytest.approx(-.01)
    r = Rotation.from_euler('xyz', [.4, -.6, 1.2]).as_matrix()
    assert box_separation(centers@r.T+3, r@rotations, size) == pytest.approx(-.01)


def test_smoothing_preserves_requested_clearance_at_collision_events():
    gap = np.full(80, .04)
    gap[30:37] = np.linspace(-.04, .002, 7)
    separation = gap.copy()
    target, active = clearance_envelope(gap, separation, 50., .005)
    assert np.all(target[30:37] >= .005-1e-12)
    assert active[29] and active[37]  # anticipates entry, tapers exit
    unchanged, active = clearance_envelope(np.full(30, .1), np.full(30, .1), 50., .005)
    np.testing.assert_array_equal(unchanged, .1)
    assert not active.any()


@pytest.fixture
def projector():
    if not DEFAULT_MODEL.exists():
        pytest.skip('Local USD-derived audit model is not available')
    return FootProjector(mj.MjModel.from_xml_path(str(DEFAULT_MODEL)))


# Reproduced intersecting-foot pose from the training-only HDM regression clip.
PEAK = np.array([1.0022699833, .4833372533, .6740435958,
                 .6131800413, -.0086812843, .0192953981, .7896597385,
                 0., 0., -.02914818, -1.3325014114, -.0340412185, -.8996114135,
                 -.4843521714, 1.0159850121, .007494261, .0000032161, .2311084419,
                 -.1612374932, -.1999999881, -.5414299369, .0608551763, .1438289285,
                 .0354094058, -.395686388, .1174067482, .6039580107, .3425834179,
                 .1089119688, .0705205426])


def test_corner_jacobian_matches_finite_difference(projector):
    q = PEAK.copy()
    _, _, jac = projector.measure(q, jacobian=True)
    for j, column in enumerate(projector.qids):
        plus, minus = q.copy(), q.copy()
        plus[column] += 1e-6; minus[column] -= 1e-6
        numeric = (projector.measure(plus)[0]-projector.measure(minus)[0])/2e-6
        np.testing.assert_allclose(jac[..., j], numeric, atol=1e-7)


def test_repair_separates_feet_without_lifting_root_or_changing_upper_body(projector):
    q = PEAK.copy()
    q[3:7] /= np.linalg.norm(q[3:7])
    before, distance, _ = projector.measure(q)
    assert distance < -.02
    axis = projector.lateral_axis()
    after, report = projector.project(q, np.zeros(12), axis, .005, True)
    points, distance, _ = projector.measure(after)
    assert report['constraint_violation_m'] < 1e-5
    assert distance >= .005-1e-6
    assert points[:, :, 2].min() >= -1e-6
    assert np.abs(points[:, :, 2].min(1)-before[:, :, 2].min(1)).max() <= .00201
    fixed = np.setdiff1d(np.arange(projector.model.nq), projector.qids)
    np.testing.assert_array_equal(after[fixed], q[fixed])
    assert np.max(np.abs(after-q)) < .2


def test_export_rebuilds_all_body_poses_and_velocities(projector):
    schema = json.loads((ROOT/'configs/hdm05_t1_export.json').read_text())
    n = 5
    template = dict(joint_names=np.asarray(schema['joint_names']), body_names=np.asarray(schema['body_names']),
                    joint_pos=np.zeros((n, 23)), joint_vel=np.zeros((n, 23)),
                    body_pos_w=np.zeros((n, 24, 3)), body_quat_w=np.zeros((n, 24, 4)),
                    body_lin_vel_w=np.zeros((n, 24, 3)), body_ang_vel_w=np.zeros((n, 24, 3)),
                    source_time_s=np.arange(n)/50, fps=np.array([50.]))
    poses = np.tile(PEAK, (n, 1)); poses[:, 0] += np.arange(n)*.01
    values = export_values(template, poses, projector.model, 50.)
    roundtrip = poses_from_values(values, projector.model)
    np.testing.assert_allclose(roundtrip[:, :3], poses[:, :3])
    np.testing.assert_allclose(roundtrip[:, 7:], poses[:, 7:])
    np.testing.assert_allclose(values['body_lin_vel_w'][:, :, 0], .5, atol=1e-10)
    np.testing.assert_allclose(values['body_ang_vel_w'], 0., atol=1e-10)
    np.testing.assert_array_equal(values['source_time_s'], template['source_time_s'])


def test_held_out_source_is_rejected_even_if_copied_into_training():
    plan = json.loads(DEFAULT_PLAN.read_text())
    digest = next(r['source_sha256'] for r in plan['recordings'] if r['split'] == 'eval')
    with pytest.raises(ValueError, match='Held-out source'):
        require_training_source(ROOT/'retargeted_motion/hdm05/train/copied.npz',
                                dict(source_motion_sha256=np.asarray(digest)))
    with pytest.raises(ValueError, match='Benchmark inputs'):
        require_training_source(ROOT/'retargeted_motion/hdm05/eval/heldout.npz', {})

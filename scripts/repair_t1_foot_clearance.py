"""Stage a conservative T1 foot-clearance repair on selected training motions.

Run with the GMR environment (conda activate rl_lab). This is a locomotion
repair experiment, not a replacement for contact-aware whole-body retargeting.
Root motion, upper-body joints, timing and source provenance are retained.
Only leg joints are optimized, using the actual USD-derived T1 foot boxes.
Reasonable sliding is allowed: no planted-foot XY locks are imposed, and
near-floor sliding metrics are diagnostic rather than acceptance thresholds.
Every saved frame and every interpolated midpoint is checked independently.
Candidates stay under outputs; active references and held-out clips are untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, Slerp

from audit_hdm05_quality import DEFAULT_MODEL, sole_motion
from prepare_hdm05 import ASSETS, DEFAULT_PLAN, ROOT, SCHEMA, atomic_json, atomic_npz, sha

DEFAULT_MOTIONS = [ROOT/'retargeted_motion/training_list'/name for name in (
    '18_stand_to_walk.npz', '20_side_step_left.npz', '21_side_step_right.npz',
    '32_forward_walk_bk.npz')]

ASSESSMENT_POLICY = dict(
    revision=2,
    sliding='Reasonable sliding is allowed. Near-floor sliding metrics are advisory, not automatic rejection criteria.',
    foot_xy_lock=False,
    review='Assess correction-induced displacement, abruptness, motion fidelity and tracking; a larger sliding fraction alone does not establish worse quality.',
)


def box_separation(centers, rotations, half_sizes):
    """Separating-axis gap for two oriented boxes; positive guarantees separation.

    Test face normals and edge cross products. The positive gap is a lower
    bound on Euclidean clearance, not a MuJoCo contact-manifold depth.
    """
    axes = np.concatenate((rotations[0].T, rotations[1].T,
                           np.cross(rotations[0].T[:, None], rotations[1].T[None]).reshape(-1, 3)))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-9]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    gaps = (np.abs(axes@(centers[0]-centers[1]))
            - np.abs(axes@rotations[0])@half_sizes[0]
            - np.abs(axes@rotations[1])@half_sizes[1])
    return float(gaps.max())


def clearance_envelope(gaps, separation, fps, margin):
    """Anticipate close passes and taper corrections on both sides of the event.

    Dilate farther than the smoothing kernel's radius: smoothing then cannot
    reduce the requested displacement at an original collision frame.
    """
    sigma = .04*fps
    radius = int(3*sigma+.5)+2
    deficit = np.where(separation < margin+.01, np.maximum(0., margin-gaps), 0.)
    envelope = gaussian_filter1d(maximum_filter1d(deficit, size=2*radius+1, mode='nearest'),
                                 sigma, truncate=3., mode='nearest')
    return gaps+envelope, envelope > 1e-8


class FootProjector:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.joint_ids = np.array([j for j in range(1, model.njnt)
                                   if any(s in model.joint(j).name for s in ('Hip', 'Knee', 'Ankle'))])
        if len(self.joint_ids) != 12:
            raise ValueError('Expected the twelve T1 leg joints')
        self.qids = model.jnt_qposadr[self.joint_ids]
        self.vids = model.jnt_dofadr[self.joint_ids]
        self.geoms = np.array([model.geom(side+'_foot_link_collision').id for side in ('left', 'right')])
        if not np.all(model.geom_type[self.geoms] == mj.mjtGeom.mjGEOM_BOX):
            raise ValueError('This repair requires the actual T1 box foot colliders')
        self.bodies = model.geom_bodyid[self.geoms]
        self.waist = model.body('Waist').id
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        self.vertices = signs[None]*model.geom_size[self.geoms, None]
        self.jacobian = np.zeros((3, model.nv))

    def measure(self, q, jacobian=False):
        self.data.qpos[:] = q
        mj.mj_fwdPosition(self.model, self.data)
        rotation = self.data.geom_xmat[self.geoms].reshape(2, 3, 3)
        center = self.data.geom_xpos[self.geoms]
        points = np.einsum('nij,nvj->nvi', rotation, self.vertices)+center[:, None]
        separation = box_separation(center, rotation, self.model.geom_size[self.geoms])
        jac = np.zeros((2, 8, 3, 12))
        if jacobian:
            for foot in range(2):
                for vertex in range(8):
                    mj.mj_jac(self.model, self.data, self.jacobian, None,
                              points[foot, vertex], self.bodies[foot])
                    jac[foot, vertex] = self.jacobian[:, self.vids]
        return points, separation, jac

    def lateral_axis(self, allow_bending=False):
        rotation = self.data.xmat[self.waist].reshape(3, 3)
        if not allow_bending and rotation[2, 2] < .65:
            raise ValueError('Non-upright motion requires a whole-body/contact-aware repair')
        axis = rotation[:, 1].copy()
        axis[2] = 0.
        if np.linalg.norm(axis) < 1e-6:
            # At a nearly horizontal local Y axis projection singularity, use
            # horizontal forward heading to recover left. Bending is not proof
            # of hand/knee support and must not discard a whole recording.
            axis = np.cross([0., 0., 1.], rotation[:, 0])
        return axis/np.linalg.norm(axis)

    def project(self, original, previous_correction, axis, target_gap, active, floor_constraint=True):
        points, _, _ = self.measure(original)
        height = points[:, :, 2].min(axis=1)
        last_x = last_value = None

        def evaluate(x):
            nonlocal last_x, last_value
            if last_x is None or not np.array_equal(x, last_x):
                candidate = original.copy()
                candidate[self.qids] += x
                actual, _, jac = self.measure(candidate, jacobian=True)
                # Corner tracking retains orientation and height as well as position.
                point_scale = np.array([.08, .08, .02])*np.sqrt(8)
                residual = np.r_[x/.3, (x-previous_correction)/.15, ((actual-points)/point_scale).ravel()]
                residual_jac = np.concatenate((np.eye(12)/.3, np.eye(12)/.15,
                                                (jac/point_scale[None, None, :, None]).reshape(-1, 12)))
                low = actual[:, :, 2].argmin(axis=1)
                h = actual[np.arange(2), low, 2]
                dh = jac[np.arange(2), low, 2]
                minimum = np.maximum(0., height-.002) if floor_constraint else height-.002
                constraints = np.r_[h-minimum, height+.002-h]
                constraint_jac = np.concatenate((dh, -dh))
                if active:
                    projected = actual@axis
                    left, right = projected[0].argmin(), projected[1].argmax()
                    gap = projected[0, left]-projected[1, right]
                    constraints = np.r_[constraints, gap-target_gap]
                    constraint_jac = np.concatenate((constraint_jac,
                                                     (axis@(jac[0, left]-jac[1, right]))[None]))
                last_x = x.copy()
                last_value = (float(residual@residual), 2*residual@residual_jac, constraints, constraint_jac)
            return last_value

        lower = np.maximum(self.model.jnt_range[self.joint_ids, 0]-original[self.qids], -.5)
        upper = np.minimum(self.model.jnt_range[self.joint_ids, 1]-original[self.qids], .5)
        with warnings.catch_warnings():
            # SLSQP clips trial steps before evaluation; final bounds are checked separately.
            warnings.filterwarnings('ignore', message='Values in x were outside bounds', category=RuntimeWarning)
            result = minimize(lambda x: evaluate(x)[0], np.clip(previous_correction, lower, upper),
                              jac=lambda x: evaluate(x)[1], method='SLSQP', bounds=list(zip(lower, upper)),
                              constraints=[dict(type='ineq', fun=lambda x: evaluate(x)[2],
                                                jac=lambda x: evaluate(x)[3])],
                              options=dict(maxiter=100, ftol=1e-7))
        candidate = original.copy()
        candidate[self.qids] += result.x
        violation = max(0., -float(evaluate(result.x)[2].min()))
        return candidate, dict(converged=bool(result.success), constraint_violation_m=violation,
                               iterations=int(result.nit), message=str(result.message))

    def repair(self, poses, fps, margin, best_effort=False):
        axes, gaps, separation = [], [], []
        for q in poses:
            points, distance, _ = self.measure(q)
            axis = self.lateral_axis(allow_bending=best_effort)
            projected = points@axis
            axes.append(axis)
            gaps.append(projected[0].min()-projected[1].max())
            separation.append(distance)
        targets, active = clearance_envelope(np.asarray(gaps), np.asarray(separation), fps, margin)
        correction = np.zeros(12)
        output, solver, fallback = [], [], []
        for i, q in enumerate(poses):
            candidate, record = self.project(q, correction, axes[i], targets[i], active[i],
                                             floor_constraint=not best_effort)
            invalid = not np.isfinite(candidate).all()
            if best_effort:
                # Retain an imperfect correction if it improves overlap. An
                # optimizer failure is a per-frame fallback, never a clip filter.
                gap = self.measure(candidate)[1] if not invalid else -np.inf
                if invalid or gap < min(separation[i], margin)-1e-5:
                    candidate = q.copy()
                    fallback.append(i)
            elif invalid or record['constraint_violation_m'] > 1e-5:
                raise ValueError(f'Unresolved constrained IK at frame {i}: {record}')
            correction = candidate[self.qids]-q[self.qids]
            output.append(candidate)
            solver.append(record)
        return np.asarray(output), dict(frames=len(solver), nonconverged=sum(not s['converged'] for s in solver),
                                        fallback_frames=fallback,
                                        max_constraint_violation_m=max(s['constraint_violation_m'] for s in solver))


def poses_from_values(values, model):
    root = values['body_names'].tolist().index('Trunk')
    joint_order = [values['joint_names'].tolist().index(model.joint(j).name) for j in range(1, model.njnt)]
    q = np.c_[values['body_pos_w'][:, root], values['body_quat_w'][:, root], values['joint_pos'][:, joint_order]].astype(float)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    if len(q) < 3 or not np.isfinite(q).all():
        raise ValueError('Expected at least three finite poses')
    return q


def export_values(template, poses, model, fps):
    """Recompute all FK/velocities without subsequent smoothing or floor lifting."""
    values = {k: v.copy() for k, v in template.items()}
    bodies = [model.body(n).id for n in values['body_names'].tolist()]
    joints = [model.joint(n).qposadr[0] for n in values['joint_names'].tolist()]
    data = mj.MjData(model)
    positions, quaternions = [], []
    for q in poses:
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        positions.append(data.xpos[bodies].copy())
        quaternions.append(data.xquat[bodies].copy())
    positions, quaternions = np.asarray(positions), np.asarray(quaternions)
    n = len(poses)
    rotations = Rotation.from_quat(quaternions[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, -1, 3, 3)
    prev, following = np.maximum(np.arange(n)-1, 0), np.minimum(np.arange(n)+1, n-1)
    relative = rotations[following]@rotations[prev].swapaxes(-1, -2)
    angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(n, -1, 3)
    angular *= (fps/(following-prev))[:, None, None]
    updated = dict(joint_pos=poses[:, joints], joint_vel=np.gradient(poses[:, joints], 1/fps, axis=0),
                   body_pos_w=positions, body_quat_w=quaternions,
                   body_lin_vel_w=np.gradient(positions, 1/fps, axis=0), body_ang_vel_w=angular)
    values.update({k: v.astype(template[k].dtype) for k, v in updated.items()})
    values['foot_clearance_repair'] = np.asarray('T1 box geometry; leg IK; unchanged root/timing; contact dynamics unverified')
    return values


def interleave_midpoints(poses):
    result = np.empty((2*len(poses)-1, poses.shape[1]))
    result[::2] = poses
    result[1::2] = (poses[:-1]+poses[1:])/2
    result[1::2, 3:7] = Slerp(np.arange(len(poses)), Rotation.from_quat(poses[:, [4, 5, 6, 3]]))(
        np.arange(len(poses)-1)+.5).as_quat()[:, [3, 0, 1, 2]]
    return result


def audit(projector, poses, fps, schema):
    model, state = projector.model, projector.data
    separation, height, foot, other, floor = [], [], [], [], []
    for q in interleave_midpoints(poses):
        points, gap, _ = projector.measure(q)
        separation.append(gap)
        height.append(points[:, :, 2].min(axis=1))
        depths = [0., 0., 0.]
        for contact in state.contact:
            kind = 2 if 0 in model.geom_bodyid[contact.geom] else 0 if set(contact.geom) == set(projector.geoms) else 1
            depths[kind] = max(depths[kind], -float(contact.dist))
        foot.append(depths[0]); other.append(depths[1]); floor.append(depths[2])
    order = [schema['joint_names'].index(model.joint(j).name) for j in range(1, model.njnt)]
    velocity = np.abs(np.diff(poses[:, 7:], axis=0))*fps
    limit_fraction = velocity/np.asarray(schema['velocity_limits_rad_s'])[order]
    joint_violation = np.maximum(model.jnt_range[1:, 0]-poses[:, 7:], poses[:, 7:]-model.jnt_range[1:, 1])
    metrics = dict(checked_frames_and_midpoints=len(separation), minimum_foot_clearance_m=min(separation),
                   maximum_foot_contact_depth_m=max(foot), maximum_other_self_contact_depth_m=max(other),
                   maximum_ground_contact_depth_m=max(floor), minimum_foot_height_m=float(np.min(height)),
                   maximum_joint_limit_violation_rad=max(0., float(joint_violation.max())),
                   maximum_joint_speed_limit_fraction=float(limit_fraction.max()),
                   maximum_leg_acceleration_rad_s2=float(np.abs(np.diff(poses[:, projector.qids], n=2, axis=0)).max()*fps**2))
    return metrics, dict(height=np.asarray(height), other=np.asarray(other), floor=np.asarray(floor))


def slip_proxy(values, fps):
    contacts = json.loads((ASSETS/'wbc_acc_contacts.json').read_text())['bodies']
    speed = []
    for foot in ('left_foot_link', 'right_foot_link'):
        i = values['body_names'].tolist().index(foot)
        _, s, m = sole_motion(values['body_pos_w'][:, i], values['body_quat_w'][:, i],
                              np.asarray(contacts[foot]['sole_vertices']), fps)
        speed.extend(s[m])
    return dict(near_floor_slip_fraction=float(np.mean(np.asarray(speed) > .2)) if speed else 0.,
                near_floor_speed_p95_m_s=float(np.percentile(speed, 95)) if speed else 0.)


def require_training_source(path, values):
    allowed = (ROOT/'retargeted_motion/training_list', ROOT/'retargeted_motion/hdm05/train')
    if not any(path.is_relative_to(folder.resolve()) for folder in allowed):
        raise ValueError(f'Benchmark inputs must come from training_list or hdm05/train: {path}')
    if DEFAULT_PLAN.exists():
        held_out = {r['source_sha256'] for r in json.loads(DEFAULT_PLAN.read_text())['recordings'] if r['split'] == 'eval'}
        if str(values.get('source_motion_sha256', np.asarray('')).item()) in held_out:
            raise ValueError('Held-out source is excluded from repair development')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motions', type=Path, nargs='+', default=DEFAULT_MOTIONS)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/motion_preparation/t1_foot_clearance_v1')
    parser.add_argument('--clearance-mm', type=float, default=5.)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'outputs'):
        parser.error('Repair candidates must remain under outputs, separate from active datasets')
    if not 1 <= args.clearance_mm <= 20:
        parser.error('clearance-mm must be between 1 and 20')
    description = json.loads(args.model.with_name('model.json').read_text())
    if description['model_sha256'] != sha(args.model) or description['source_dynamics_sha256'] != sha(ASSETS/'wbc_acc_dynamics.json'):
        raise ValueError('Stale collision model; regenerate with scripts/dsms_t1_model.py')
    for name, digest in description['source_usd_layers'].items():
        matches = list(ASSETS.rglob(name))
        if len(matches) != 1 or sha(matches[0]) != digest:
            raise ValueError(f'Stale source robot layer: {name}')
    model = mj.MjModel.from_xml_path(str(args.model))
    projector = FootProjector(model)
    schema = json.loads(SCHEMA.read_text())
    sources = [p.resolve() for p in args.motions]
    if len({p.name for p in sources}) != len(sources):
        raise ValueError('Duplicate output filenames')
    output.mkdir(parents=True, exist_ok=True)
    (output/'candidates').mkdir(exist_ok=True)
    rows = []
    for source in sources:
        started = time.monotonic()
        values = dict(np.load(source, allow_pickle=False))
        require_training_source(source, values)
        fps = float(values['fps'].item())
        if fps != 50.:
            raise ValueError('This benchmark expects 50 Hz references')
        original = poses_from_values(values, model)
        before, before_arrays = audit(projector, original, fps, schema)
        candidate, solver = projector.repair(original, fps, args.clearance_mm/1000)
        destination = output/'candidates'/source.name
        atomic_npz(destination, export_values(values, candidate, model, fps))
        # Audit the serialized consumer input, including interpolated midpoints.
        saved = dict(np.load(destination, allow_pickle=False))
        actual = poses_from_values(saved, model)
        after, after_arrays = audit(projector, actual, fps, schema)
        before.update(slip_proxy(values, fps)); after.update(slip_proxy(saved, fps))
        delta = actual[:, projector.qids]-original[:, projector.qids]
        height_change = float(np.abs(after_arrays['height'][::2]-before_arrays['height'][::2]).max())
        other_growth = float(np.max(after_arrays['other']-np.maximum(.003, before_arrays['other'])))
        floor_growth = float(np.max(after_arrays['floor']-np.maximum(.0002, before_arrays['floor'])))
        fixed = np.setdiff1d(np.arange(model.nq), projector.qids)
        checks = dict(foot_clearance=after['minimum_foot_clearance_m'] >= args.clearance_mm/1000-.001,
                      floor=after['minimum_foot_height_m'] >= -.0002,
                      joint_limits=after['maximum_joint_limit_violation_rad'] <= 2e-6,
                      joint_speeds=after['maximum_joint_speed_limit_fraction'] <= 1.00001,
                      root_and_upper_body=np.max(np.abs(actual[:, fixed]-original[:, fixed])) <= 2e-6,
                      foot_height=height_change <= .00201,
                      bounded_joint_change=np.max(np.abs(delta)) <= np.deg2rad(20),
                      other_collisions=other_growth <= .001 and floor_growth <= .0002,
                      acceleration=after['maximum_leg_acceleration_rad_s2'] <= max(100., 1.15*before['maximum_leg_acceleration_rad_s2']))
        checks = {k: bool(v) for k, v in checks.items()}
        sliding_review = dict(
            automatic_rejection=False,
            fraction_change_percentage_points=100*(after['near_floor_slip_fraction']-before['near_floor_slip_fraction']),
            speed_p95_change_m_s=after['near_floor_speed_p95_m_s']-before['near_floor_speed_p95_m_s'],
            note=ASSESSMENT_POLICY['sliding'],
        )
        row = dict(file=source.name, source=str(source.relative_to(ROOT)), source_sha256=sha(source),
                   candidate=str(destination.relative_to(ROOT)), candidate_sha256=sha(destination),
                   before=before, after=after, solver=solver, checks=checks, sliding_review=sliding_review,
                   passed_geometric_checks=all(checks.values()), max_leg_change_deg=float(np.rad2deg(np.abs(delta).max())),
                   max_foot_height_change_m=height_change, seconds=time.monotonic()-started)
        rows.append(row)
        atomic_json(output/'report.json', dict(version=1, script_sha256=sha(__file__), model_sha256=sha(args.model),
                    assessment_policy=ASSESSMENT_POLICY,
                    schema_sha256=sha(SCHEMA), plan_sha256=sha(DEFAULT_PLAN), clearance_mm=args.clearance_mm,
                    requested_sources=[str(p.relative_to(ROOT)) for p in sources], complete=len(rows) == len(sources),
                    recordings=rows, limitations='Selected training locomotion only. Reasonable sliding is allowed; no foot XY locks are imposed. Kinematic clearance does not establish dynamic tracking or suitability of the full HDM dataset. No active dataset or split was changed. Midpoints do not certify continuous swept-volume clearance.'))
        print(json.dumps(dict(file=source.name, passed=row['passed_geometric_checks'],
                              before_overlap_cm=100*before['maximum_foot_contact_depth_m'],
                              after_overlap_cm=100*after['maximum_foot_contact_depth_m'],
                              failed_checks=[k for k, ok in checks.items() if not ok], seconds=row['seconds'])), flush=True)
    if not all(r['passed_geometric_checks'] for r in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

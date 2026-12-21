"""Soft centroidal support repair of complete T1 motion references.

Run in hybridmimic or rl_lab. Stage outputs separately from the input library.
First solve a smooth horizontal COM correction with unilateral friction-limited
corner forces. Then realize it through root XY and leg posture, softly following
the original moving feet. No foot locks, static COM clamp, clip rejection,
retiming, or measured simulator forces. Centroidal feasibility is a proxy;
full contact/torque feasibility and policy tracking require separate validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import mujoco as mj
import numpy as np
import osqp
from scipy import sparse as sp
from scipy.interpolate import BSpline

from audit_hdm05_quality import DEFAULT_MODEL
from prepare_hdm05 import ASSETS, ROOT, SCHEMA, FIELDS, atomic_json, atomic_npz, sha
from repair_t1_foot_clearance import FootProjector, audit, export_values, poses_from_values, slip_proxy


def derivative(n, fps):
    """Same one-sided endpoints/central interior as numpy.gradient."""
    d = sp.diags([-np.ones(n-1), np.ones(n-1)], [-1, 1], shape=(n, n), format='lil')*fps/2
    d[0, :2] = [-fps, fps]
    d[-1, -2:] = [-fps, fps]
    return d.tocsc()


def second_derivative(n, fps):
    """Adjacent-frame curvature; avoids the alternating null mode of D1 @ D1."""
    d = sp.diags([np.ones(n-1), -2*np.ones(n), np.ones(n-1)], [-1, 0, 1], shape=(n, n), format='lil')
    d[0, :3] = [1., -2., 1.]
    d[-1, -3:] = [1., -2., 1.]
    return (d*fps**2).tocsc()


def trajectory_basis(n, fps):
    """Cubic correction splines, with knots every 120 ms and free endpoints."""
    end = (n-1)/fps
    knots = np.r_[np.zeros(4), np.arange(.12, end-1.e-9, .12), np.full(4, end)]
    return sp.csc_matrix(BSpline.design_matrix(np.arange(n)/fps, knots, 3))


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def quadratic_solve(residual, target, constraint, lower, upper, warm=None, *, equilibrate=True,
                    tolerance=1.e-4, max_iterations=5000):
    solver = osqp.OSQP()
    hessian = (residual.T@residual).tocsc()
    # Explicit column and constraint equilibration matters for pose variables
    # coupled by 50 Hz second differences and millimetre foot tolerances.
    scale = 1./np.sqrt(np.maximum(hessian.diagonal(), 1.e-12)) if equilibrate else np.ones(hessian.shape[0])
    scaled_constraint = (constraint@sp.diags(scale)).tocsc()
    norm = np.asarray(abs(scaled_constraint).max(axis=1).toarray()).ravel()
    row_scale = np.where(norm > 0., 1./np.maximum(norm, 1.e-12), 1.) if equilibrate else np.ones(len(norm))
    scaled_constraint = sp.diags(row_scale)@scaled_constraint
    solver.setup(P=sp.triu(sp.diags(scale)@hessian@sp.diags(scale), format='csc'),
                 q=-np.asarray(residual.T@target).ravel()*scale,
                 A=scaled_constraint.tocsc(), l=lower*row_scale, u=upper*row_scale, verbose=False,
                 eps_abs=1.e-5, eps_rel=1.e-5, max_iter=max_iterations, polish=True)
    if warm is not None:
        solver.warm_start(x=warm/scale)
    result = solver.solve()
    if result.x is None or not np.isfinite(result.x).all():
        raise RuntimeError(f'Invalid optimization output: {result.info.status}')
    solution = result.x*scale
    violation = float(max(0., np.max(lower-constraint@solution), np.max(constraint@solution-upper)))
    # A feasible iteration-limited pose solve is usable as a best-effort
    # candidate. It is reported explicitly, and actual balance is rechecked.
    status = str(result.info.status).lower().strip()
    # OSQP 0.6 and 1.x use different integer codes for iteration limits.
    if status not in ('solved', 'solved inaccurate', 'maximum iterations reached') or violation > tolerance:
        raise RuntimeError(f'Optimization failed: {result.info.status}, constraint residual={violation}')
    return solution, dict(status=result.info.status, iterations=int(result.info.iter),
                         converged=status in ('solved', 'solved inaccurate'),
                         constraint_violation=violation, objective=float(result.info.obj_val))


class ReferenceModel:
    def __init__(self, model):
        self.model, self.data = model, mj.MjData(model)
        self.root = model.body('Trunk').id
        self.feet = [model.body(side+'_foot_link').id for side in ('left', 'right')]
        contacts = json.loads((ASSETS/'wbc_acc_contacts.json').read_text())['bodies']
        self.vertices = np.array([contacts[side+'_foot_link']['sole_vertices'] for side in ('left', 'right')])
        legs = [j for j in range(1, model.njnt) if any(s in model.joint(j).name for s in ('Hip', 'Knee', 'Ankle'))]
        self.qids = np.r_[0, 1, model.jnt_qposadr[legs]]
        self.vids = np.r_[0, 1, model.jnt_dofadr[legs]]
        self.legs = legs
        self.mass = float(model.body_mass.sum())

    def frame(self, q, jacobian=False):
        m, d = self.model, self.data
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        com = d.subtree_com[self.root].copy()
        rotation = d.xmat[self.feet].reshape(2, 3, 3)
        points = np.einsum('fij,fvj->fvi', rotation, self.vertices)+d.xpos[self.feet, None]
        if not jacobian:
            return com, points
        jc, jp = np.zeros((3, m.nv)), np.zeros((2, 4, 3, m.nv))
        mj.mj_jacSubtreeCom(m, d, jc, self.root)
        for f in range(2):
            for k in range(4):
                mj.mj_jac(m, d, jp[f, k], None, points[f, k], self.feet[f])
        return com, points, jc[:, self.vids], jp[..., self.vids]

    def trajectory(self, poses, fps):
        n, m, d = len(poses), self.model, self.data
        velocity = np.zeros((n, m.nv))
        for t in range(n):
            a, b = max(0, t-1), min(n-1, t+1)
            mj.mj_differentiatePos(m, velocity[t], (b-a)/fps, poses[a], poses[b])
        com, points, angular_momentum = [], [], []
        for q, v in zip(poses, velocity):
            c, p = self.frame(q)
            d.qvel[:] = v
            mj.mj_fwdVelocity(m, d)
            mj.mj_subtreeVel(m, d)
            com.append(c); points.append(p)
            angular_momentum.append(d.subtree_angmom[self.root].copy())
        com, points = np.asarray(com), np.asarray(points)
        first = derivative(n, fps)
        return dict(com=com, points=points, force=self.mass*(second_derivative(n, fps)@com-m.opt.gravity),
                    moment=first@np.asarray(angular_momentum))


def support_problem(signals, mass, fps, floor_lift, max_shift=.05, friction=.6):
    """Linearized centroidal balance, with force and moment errors kept soft.

    The moment equation includes the first-order change of COM moment arm.
    Re-evaluation after IK measures the actual nonlinear trajectory, not this
    surrogate. Flight and imperfect reference contacts remain soft residuals.
    """
    n = len(signals['com'])
    bw = mass*9.81
    d = derivative(n, fps)
    dd = second_derivative(n, fps)
    xy = np.array([[1., 0.], [0., 1.], [0., 0.]])
    force_map = sp.kron(sp.eye(n), np.tile(np.eye(3), (1, 8)), format='csc')
    force_delta = -sp.kron(dd, xy, format='csc')/9.81
    moment_map = sp.block_diag([np.concatenate([skew(p-c) for p in points.reshape(8, 3)], 1)
                               for c, points in zip(signals['com'], signals['points'])], format='csc')
    moment_delta = sp.block_diag([skew(f/bw)[:, :2] for f in signals['force']], format='csc')
    force_row = sp.hstack((force_delta, force_map), format='csc')
    moment_row = sp.hstack((moment_delta, moment_map), format='csc')
    # Forces are in body weights; moments are in body-weight metres.
    rows = [force_row/.05, moment_row/.015]
    targets = [signals['force'].ravel()/bw/.05, signals['moment'].ravel()/bw/.015]
    for matrix, scale in ((sp.eye(n), .05), (d, .3), (dd, 1.5)):
        rows.append(sp.hstack((sp.kron(matrix, sp.eye(2))/scale, sp.csc_matrix((n*2, n*24)))))
        targets.append(np.zeros(n*2))
    rows.append(sp.hstack((sp.csc_matrix((n*24, n*2)), sp.eye(n*24)*.01)))
    targets.append(np.zeros(n*24))
    residual, target = sp.vstack(rows, format='csc'), np.concatenate(targets)
    cone = np.array([[1., 1., -friction], [1., -1., -friction],
                     [-1., 1., -friction], [-1., -1., -friction]])
    cones = sp.hstack((sp.csc_matrix((n*32, n*2)), sp.kron(sp.eye(n*8), cone)), format='csc')
    angles = np.arange(16)*2*np.pi/16
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    shift_rows = sp.hstack((sp.kron(sp.eye(n), directions), sp.csc_matrix((n*16, n*24))), format='csc')
    constraint = sp.vstack((sp.eye(n*26), cones, shift_rows), format='csc')
    clearance = signals['points'][..., 2]-floor_lift
    blend = np.clip((clearance-.001)/.004, 0, 1)
    capacity = 1.-blend**2*(3-2*blend)
    fl, fu = np.full((n, 8, 3), -np.inf), np.full((n, 8, 3), np.inf)
    fl[..., 2] = 0.; fu[..., 2] = capacity.reshape(n, 8)
    lower = np.r_[np.full(n*2, -max_shift), fl.ravel(), np.full(n*48, -np.inf)]
    upper = np.r_[np.full(n*2, max_shift), fu.ravel(), np.zeros(n*32),
                  np.full(n*16, max_shift*np.cos(np.pi/16))]
    return residual, target, constraint, lower, upper, force_row, moment_row, capacity


def solve_support(signals, mass, fps, floor_lift, max_shift=.05):
    problem = support_problem(signals, mass, fps, floor_lift, max_shift)
    a, b, c, lower, upper, force_row, moment_row, capacity = problem
    n, bw = len(signals['com']), mass*9.81
    if max_shift == 0.:
        # Audit forces only. Eliminate fixed-zero COM columns rather than
        # leaving stiff trajectory derivatives constrained to exact zero.
        forces, info = quadratic_solve(a[:, n*2:], b, c[n*2:, n*2:], lower[n*2:], upper[n*2:],
                                      equilibrate=False, tolerance=.005)
        x = np.r_[np.zeros(n*2), forces]
    else:
        basis = sp.block_diag((sp.kron(trajectory_basis(n, fps), sp.eye(2)), sp.eye(n*24)), format='csc')
        coefficients, info = quadratic_solve(a@basis, b, c@basis, lower, upper, tolerance=.005)
        x = np.asarray(basis@coefficients).ravel()
    # Project small solver errors onto exact force availability/friction. This
    # prevents an airborne corner's numerical force from looking like support.
    # Report and score the projected solution, not the solver's nominal cost.
    raw = x.copy()
    delta = x[:n*2].reshape(n, 2)
    angles = np.arange(16)*2*np.pi/16
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    extent = np.max(delta@directions.T, axis=-1)
    delta *= np.minimum(1., max_shift*np.cos(np.pi/16)/np.maximum(extent, 1.e-15))[:, None]
    contact_forces = x[n*2:].reshape(n, 2, 4, 3)
    contact_forces[..., 2] = np.clip(contact_forces[..., 2], 0., capacity)
    tangential = np.abs(contact_forces[..., :2]).sum(-1)
    contact_forces[..., :2] *= np.minimum(1., .6*contact_forces[..., 2]/np.maximum(tangential, 1.e-15))[..., None]
    info.update(raw_constraint_violation=info['constraint_violation'],
                constraint_violation=float(max(0., np.max(lower-c@x), np.max(c@x-upper))),
                projection_max_change=float(np.max(np.abs(x-raw))))
    info.update(force_residual_rms_bw=float(np.sqrt(np.mean((force_row@x-signals['force'].ravel()/bw)**2))),
                moment_residual_rms_bw_m=float(np.sqrt(np.mean((moment_row@x-signals['moment'].ravel()/bw)**2))))
    return x[:n*2].reshape(n, 2), x[n*2:].reshape(n, 2, 4, 3)*bw, info


def balance_score(record):
    return (record['force_residual_rms_bw']/.05)**2+(record['moment_residual_rms_bw_m']/.015)**2


def realize_com(robot, original, signals, delta, fps, iterations=6):
    """Whole-trajectory leg/root IK, following moving feet with soft costs."""
    n, k = len(original), len(robot.qids)
    correction = np.zeros((n, k))
    basis = sp.kron(trajectory_basis(n, fps), sp.eye(k), format='csc')
    coefficients = np.zeros(basis.shape[1])
    desired_com = signals['com'].copy(); desired_com[:, :2] += delta
    desired_points = signals['points']
    d = derivative(n, fps)
    dd = second_derivative(n, fps)
    position_scale = np.r_[np.full(2, .15), np.full(k-2, .4)]
    velocity_scale = np.r_[np.full(2, .5), np.full(k-2, 2.)]
    acceleration_scale = np.r_[np.full(2, 1.), np.full(k-2, 4.)]
    regularization = sp.vstack([sp.kron(matrix, sp.diags(1/scale)) for matrix, scale in
                               ((sp.eye(n), position_scale), (d, velocity_scale), (dd, acceleration_scale))], format='csc')
    curvature_bound = np.tile(np.r_[np.full(2, 1.5), np.full(k-2, 10.)], n)
    curvature = sp.diags(1./curvature_bound)@sp.kron(dd, sp.eye(k), format='csc')
    lower, upper = np.full_like(correction, -.25), np.full_like(correction, .25)
    lower[:, :2] = -.12; upper[:, :2] = .12
    lower[:, 2:] = np.maximum(lower[:, 2:], robot.model.jnt_range[robot.legs, 0]-original[:, robot.qids[2:]])
    upper[:, 2:] = np.minimum(upper[:, 2:], robot.model.jnt_range[robot.legs, 1]-original[:, robot.qids[2:]])
    records = []
    for iteration in range(iterations):
        jacobians, targets, floors, floor_targets = [], [], [], []
        for q0, x, ct, pt in zip(original, correction, desired_com, desired_points):
            q = q0.copy(); q[robot.qids] += x
            com, points, jc, jp = robot.frame(q, jacobian=True)
            scales = np.array([.002, .002, .0005])
            j = np.concatenate((jc/np.array([.006, .006, .005])[:, None],
                                (jp/scales[None, None, :, None]).reshape(24, k)))
            y = np.r_[(ct-com)/np.array([.006, .006, .005]), ((pt-points)/scales).ravel()]+j@x
            jacobians.append(j); targets.append(y)
            floor_j = jp[..., 2, :].reshape(8, k)
            floors.append(floor_j)
            # Preserve each moving corner's original vertical trajectory within
            # 0.2 mm below it; this is not a world XY or zero-velocity lock.
            floor_targets.append((pt[..., 2]-points[..., 2]-.0002).ravel()+floor_j@x)
        residual = sp.vstack((sp.block_diag(jacobians, format='csc'), regularization), format='csc')
        target = np.r_[np.concatenate(targets), np.zeros(regularization.shape[0])]
        constraints = sp.vstack((sp.eye(n*k), sp.block_diag(floors, format='csc'), curvature), format='csc')
        floor_lower = np.concatenate(floor_targets)
        lo = np.r_[lower.ravel(), floor_lower, -np.ones(n*k)]
        hi = np.r_[upper.ravel(), floor_lower+.0007, np.ones(n*k)]
        # Millimetre-scale linearized floor error is diagnostic; a numerical
        # solver tolerance alone must not discard a whole reference. Audit
        # actual nonlinear geometry after export and keep all selected clips.
        coefficients, info = quadratic_solve(residual@basis, target, constraints@basis, lo, hi,
                                             coefficients, tolerance=.001)
        updated = np.clip(np.asarray(basis@coefficients).reshape(n, k), lower, upper)
        info['max_update'] = float(np.max(np.abs(updated-correction)))
        records.append(info)
        correction = updated
        if info['max_update'] < 1.e-5:
            break
    poses = original.copy(); poses[:, robot.qids] += correction
    return poses, records


def validate_arrays(values, template):
    n = len(values['joint_pos'])
    expected = dict(joint_pos=(n, 23), joint_vel=(n, 23), body_pos_w=(n, 24, 3),
                    body_quat_w=(n, 24, 4), body_lin_vel_w=(n, 24, 3), body_ang_vel_w=(n, 24, 3))
    if n < 3 or float(values['fps'].item()) != 50.:
        raise ValueError('Expected at least three frames at 50 Hz')
    schema = json.loads(SCHEMA.read_text())
    for key in ('joint_names', 'body_names'):
        if len(values[key]) != len(schema[key]) or set(values[key].tolist()) != set(schema[key]):
            raise ValueError(f'Invalid T1 motion names: {key}')
    for key in FIELDS:
        if values[key].shape != expected[key] or values[key].shape != template[key].shape or not np.isfinite(values[key]).all():
            raise ValueError(f'Invalid motion array: {key}')
    for key in ('body_names', 'joint_names', 'fps'):
        if not np.array_equal(values[key], template[key]):
            raise ValueError(f'Changed motion schema: {key}')
    if np.max(np.abs(np.linalg.norm(values['body_quat_w'], axis=-1)-1)) > 2.e-6:
        raise ValueError('Invalid body quaternion normalization')


def repair(source, destination, robot, work, settings):
    started = time.monotonic()
    values = dict(np.load(source, allow_pickle=False))
    validate_arrays(values, values)
    original = poses_from_values(values, robot.model)
    fps = float(values['fps'].item())
    padding = float(values.get('constant_floor_lift_m', np.asarray(0.)).item())
    signals = robot.trajectory(original, fps)
    schema = json.loads(SCHEMA.read_text())
    projector = FootProjector(robot.model)
    before, _ = audit(projector, original, fps, schema)
    before.update(slip_proxy(values, fps))
    row = dict(file=source.name, source=str(source), source_sha256=sha(source), frames=len(original),
               before=before, status='complete', warnings=[])
    try:
        _, original_forces, original_balance = solve_support(signals, robot.mass, fps, padding, max_shift=0.)
        row['balance_before'] = original_balance
        delta, forces, planned = solve_support(signals, robot.mass, fps, padding, settings['max_shift_m'])
        print('  SUPPORT', source.stem, planned['status'], flush=True)
        candidate, ik = realize_com(robot, original, signals, delta, fps, settings['ik_iterations'])
        print('  POSE', source.stem, len(ik), 'iterations', flush=True)
        # Select correction amplitude using the actual re-computed centroidal
        # trajectory. A lower surrogate cost is not evidence of improvement
        # after nonlinear IK. Zero is a valid optimum, never a clip exclusion.
        amplitude_records = [dict(amplitude=0., score=balance_score(original_balance))]
        best, best_score, best_amplitude = original, balance_score(original_balance), 0.
        for amplitude in (.25, .5, .75, 1.):
            trial = original+amplitude*(candidate-original)
            measured = robot.trajectory(trial, fps)
            _, _, score = solve_support(measured, robot.mass, fps, padding, max_shift=0.)
            value = balance_score(score)
            amplitude_records.append(dict(amplitude=amplitude, score=value))
            if value < best_score:
                best, best_score, best_amplitude = trial, value, amplitude
        if balance_score(original_balance)-best_score < max(1.e-6, .001*balance_score(original_balance)):
            best, best_amplitude = original, 0.
        candidate = best
        row.update(selected_amplitude=best_amplitude, amplitude_search=amplitude_records)
        if best_amplitude == 0.:
            row['warnings'].append('no_material_proxy_improvement')
        exported = export_values(values, candidate, robot.model, fps)
        # The helper's foot-overlap label does not describe this repair.
        if 'foot_clearance_repair' not in values:
            exported.pop('foot_clearance_repair', None)
        else:
            exported['foot_clearance_repair'] = values['foot_clearance_repair'].copy()
        exported['com_support_repair'] = np.asarray('soft centroidal support v1; root XY + leg IK; unchanged timing; sliding allowed')
        validate_arrays(exported, values)
        if best_amplitude == 0.:
            shutil.copyfile(source, destination)
            row['status'] = 'complete_unchanged'
        else:
            atomic_npz(destination, exported)
        saved = dict(np.load(destination, allow_pickle=False))
        actual = poses_from_values(saved, robot.model)
        after_signals = robot.trajectory(actual, fps)
        _, after_forces, after_balance = solve_support(after_signals, robot.mass, fps, padding, max_shift=0.)
        after, _ = audit(projector, actual, fps, schema)
        after.update(slip_proxy(saved, fps))
        row.update(after=after, balance_after=after_balance, planned_balance=planned, ik=ik,
                   requested_com_shift_max_m=float(np.linalg.norm(delta, axis=-1).max()),
                   actual_com_shift_max_m=float(np.linalg.norm(after_signals['com']-signals['com'], axis=-1).max()),
                   foot_displacement_max_m=float(np.linalg.norm(after_signals['points']-signals['points'], axis=-1).max()),
                   leg_change_max_rad=float(np.abs(actual[:, robot.qids[2:]]-original[:, robot.qids[2:]]).max()))
        row['balance_score_before'] = balance_score(original_balance)
        row['balance_score_after'] = balance_score(after_balance)
        if not all(s['converged'] for s in [original_balance, planned, after_balance, *ik]):
            row['warnings'].append('feasible_iteration_limited_optimizer_result')
        if after_balance['moment_residual_rms_bw_m'] > original_balance['moment_residual_rms_bw_m']*1.05+1.e-5:
            row['warnings'].append('centroidal_moment_residual_increased')
        for key in ('maximum_foot_contact_depth_m', 'maximum_other_self_contact_depth_m', 'maximum_ground_contact_depth_m', 'maximum_leg_acceleration_rad_s2'):
            if after[key] > before[key]*1.1+(.001 if key.endswith('_m') else 10.):
                row['warnings'].append(key+'_increased')
        if row['foot_displacement_max_m'] > .015:
            row['warnings'].append('foot_path_changed_over_15mm')
        if after['maximum_joint_speed_limit_fraction'] > 1.00001:
            row['warnings'].append('joint_speed_limit_exceeded')
        atomic_npz(work/(source.stem+'_signals.npz'), dict(com_before=signals['com'], com_after=after_signals['com'],
            points_before=signals['points'], points_after=after_signals['points'], delta_requested=delta,
            force_before=original_forces, force_planned=forces, force_after=after_forces))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        shutil.copyfile(source, destination)
        row.update(status='complete_original_fallback', fallback_reason=str(error))
        row['warnings'].append('repair_fell_back_to_original')
    row.update(sha256=sha(destination), output_sha256=sha(destination), seconds=time.monotonic()-started)
    atomic_json(work/(source.stem+'.json'), row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motions', type=Path, default=ROOT/'retargeted_motion/training_showcase30')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', help='Selected input stems for a development subset')
    parser.add_argument('--max-shift', type=float, default=.05)
    parser.add_argument('--ik-iterations', type=int, default=6)
    args = parser.parse_args()
    source, output = args.motions.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error('Use a separate output directory, outside the source library')
    if not 0 < args.max_shift <= .15 or args.ik_iterations < 1:
        parser.error('Require 0 < max-shift <= .15 m and positive IK iterations')
    sources = sorted(source.glob('*.npz'))
    if args.only:
        sources = [p for p in sources if p.stem in args.only]
        if {p.stem for p in sources} != set(args.only):
            parser.error('Missing selected motion')
    if not sources:
        parser.error('No motion NPZ files found')
    extra_outputs = {p.name for p in output.glob('*.npz')}-{p.name for p in sources}
    if extra_outputs:
        parser.error(f'Output contains unselected motions; use a separate directory: {sorted(extra_outputs)}')
    output.mkdir(parents=True, exist_ok=True)
    work = output.parent/(output.name+'_diagnostics'); work.mkdir(exist_ok=True)
    model_meta = json.loads(DEFAULT_MODEL.with_name('model.json').read_text())
    if sha(DEFAULT_MODEL) != model_meta['model_sha256'] or sha(ASSETS/'wbc_acc_dynamics.json') != model_meta['source_dynamics_sha256']:
        raise ValueError('Stale T1 collision/inertia model')
    if (source/'manifest.json').exists():
        declared = {r['file']: r for r in json.loads((source/'manifest.json').read_text())['motions']}
        if not args.only and set(declared) != {p.name for p in sources}:
            raise ValueError('Missing or unlisted input motion: source NPZ files must match its manifest')
        for path in sources:
            if path.name not in declared or sha(path) != declared[path.name]['sha256']:
                raise ValueError(f'Source motion differs from manifest: {path}')
    robot = ReferenceModel(mj.MjModel.from_xml_path(str(DEFAULT_MODEL)))
    settings = dict(max_shift_m=args.max_shift, ik_iterations=args.ik_iterations, friction=.6,
                    contact_fade_m=[.001, .005], timing='unchanged', foot_xy_lock=False,
                    correction_basis='cubic splines with 120 ms knots',
                    qp_max_iterations=5000, qp_tolerance=1.e-5)
    manifest = dict(version='force_showcase30_com_v1', complete=False, settings=settings,
                    source_directory=str(source), model_sha256=sha(DEFAULT_MODEL), script_sha256=sha(__file__),
                    selection_policy='Every selected motion exported; original retained if optimization fails.',
                    limitation='Centroidal proxy and kinematic repair, not full contact/torque feasibility or learned-policy validation.', motions=[])
    atomic_json(output/'manifest.json', manifest)
    for path in sources:
        print('REPAIR', path.stem, flush=True)
        record = repair(path, output/path.name, robot, work, settings)
        manifest['motions'].append(record)
        atomic_json(output/'manifest.json', manifest)
        print('DONE', path.stem, record['status'], f"{record['seconds']:.1f}s", record['warnings'], flush=True)
    manifest['complete'] = len(manifest['motions']) == len(sources)
    manifest['frames'] = sum(row['frames'] for row in manifest['motions'])
    atomic_json(output/'manifest.json', manifest)


if __name__ == '__main__':
    main()

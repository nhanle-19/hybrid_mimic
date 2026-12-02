"""Frozen source selection and best-effort T1 feasibility repair for HDM05.

This is kinematic preparation, not a guarantee of dynamic tracking. The same
fixed rules apply to training and held-out recordings, without policy tuning.
"""
from collections import Counter
import json
import math

import numpy as np

from prepare_hdm05 import ASSETS, ROOT, sha, validate_values

SELECTION = ROOT/'configs/hdm05_feet_only_v1.json'
MODEL = ROOT/'configs/t1_retarget_collision/t1_force2.xml'


def select_plan(plan, selection, parent_digest):
    if selection['parent_plan_sha256'] != parent_digest:
        raise ValueError('Selection belongs to a different frozen split')
    decisions = {r['source']: r for r in selection['recordings']}
    if len(decisions) != len(selection['recordings']) or set(decisions) != {r['source'] for r in plan['recordings']}:
        raise ValueError('Selection must explicitly classify every frozen source exactly once')
    selected, excluded = [], []
    for row in plan['recordings']:
        decision = decisions[row['source']]
        if any(decision[k] != row[k] for k in ('file', 'source_sha256', 'split')):
            raise ValueError('Selection changed source identity or frozen split')
        if decision['decision'] == 'keep':
            selected.append(row.copy())
        elif decision['decision'] in ('nonfoot_support', 'ambiguous_support'):
            excluded.append(decision)
        else:
            raise ValueError('Unrecognized source selection decision')
    counts = dict(Counter(r['split'] for r in selected))
    if counts != selection['counts'] or not all(counts.get(k, 0) for k in ('train', 'eval')):
        raise ValueError('Selection counts disagree or one split is empty')
    frames = sum(math.floor(r['source_duration_s']*50)+1 for r in selected)
    return dict(plan, recordings=selected, counts=counts, excluded_recordings=excluded,
                selection_version=selection['version'],
                estimated_nominal_frames_50hz=frames,
                estimated_nominal_tensor_bytes_float32=frames*(2*23+24*13)*4)


def settings():
    meta = json.loads(MODEL.with_name('model.json').read_text())
    if sha(MODEL) != meta['model_sha256'] or sha(ASSETS/'wbc_acc_dynamics.json') != meta['source_dynamics_sha256']:
        raise ValueError('Stale T1 collision model')
    for name, digest in meta['source_usd_layers'].items():
        paths = list(ASSETS.rglob(name))
        if len(paths) != 1 or sha(paths[0]) != digest:
            raise ValueError(f'Stale robot source layer: {name}')
    resources = [SELECTION, MODEL, MODEL.with_name('model.json'),
                 ROOT/'scripts/hdm05_feet_only.py', ROOT/'scripts/repair_t1_foot_clearance.py',
                 ROOT/'scripts/audit_hdm05_quality.py']
    return dict(policy='repair every selected recording; geometry/abruptness diagnostics never exclude clips',
                resource_hashes={str(p.relative_to(ROOT)): sha(p) for p in resources},
                requested_foot_clearance_m=.005, clearance_warning_below_m=.004,
                floor_lift_warning_m=.005, floor_guard_m=.0001,
                self_overlap_warning_m=.003, ground_overlap_warning_m=.0002,
                joint_correction_warning_rad=float(np.deg2rad(20)),
                sliding='allowed; diagnostic only', foot_xy_lock=False,
                geometry_sampling='saved frames and quarter-frame interpolation, 200 Hz')


def retime(poses, values, scale, fps):
    """Uniformly slow a recording; retain the complete source interval."""
    from scipy.spatial.transform import Rotation, Slerp
    if scale <= 1.00001:
        return poses.copy(), {k: v.copy() for k, v in values.items()}, 1.
    n = len(poses)
    sample = np.linspace(0., n-1, math.ceil((n-1)*scale)+1)
    output = np.column_stack([np.interp(sample, np.arange(n), poses[:, j]) for j in range(poses.shape[1])])
    output[:, 3:7] = Slerp(np.arange(n), Rotation.from_quat(poses[:, [4, 5, 6, 3]]))(
        sample).as_quat()[:, [3, 0, 1, 2]]
    template = {k: v.copy() for k, v in values.items()}
    if 'source_time_s' in template:
        template['source_time_s'] = np.interp(sample, np.arange(n), template['source_time_s']).astype(values['source_time_s'].dtype)
    return output, template, (len(output)-1)/(n-1)


def screen_export(values, schema):
    """Improve each reference and report remaining issues without filtering it.

    A small CONSTANT height offset removes inter-frame floor penetration. No
    per-frame root jitter or XY lock is introduced. Uniform slowing bounds joint
    speeds and reduces repair-induced acceleration growth. Forces are not solved.
    """
    import mujoco as mj
    from repair_t1_foot_clearance import (
        FootProjector, audit, export_values, interleave_midpoints, poses_from_values, slip_proxy,
    )
    model = mj.MjModel.from_xml_path(str(MODEL))
    projector = FootProjector(model)
    original = poses_from_values(values, model)
    fps = float(values['fps'].item())
    before, _ = audit(projector, original, fps, schema)
    report = dict(before=before, foot_xy_lock=False, sliding='diagnostic only',
                  force_measurement='Not measured; collision and acceleration checks are kinematic proxies.')
    warnings = []
    try:
        candidate, solver = projector.repair(original, fps, .005, best_effort=True)
    except ValueError as error:
        candidate, solver = original.copy(), dict(fallback_reason=str(error))
        warnings.append('repair_fell_back_to_original')
    delta = float(np.abs(candidate[:, projector.qids]-original[:, projector.qids]).max())
    interim, _ = audit(projector, candidate, fps, schema)
    target_acceleration = max(100., before['maximum_leg_acceleration_rad_s2'])
    scale = max(1., interim['maximum_joint_speed_limit_fraction']/.9,
                math.sqrt(interim['maximum_leg_acceleration_rad_s2']/target_acceleration))
    candidate, template, scale = retime(candidate, values, scale, fps)
    # At 50 Hz, two midpoint subdivisions check every 5 ms. This is sampled
    # clearance, not a continuous-time collision certificate.
    dense = interleave_midpoints(interleave_midpoints(candidate))
    lowest = min(float(projector.measure(q)[0][..., 2].min()) for q in dense)
    lift = max(0., .0001-lowest)
    report.update(solver=solver, constant_floor_lift_m=lift, additional_timing_scale=scale)
    if lift > .005:
        warnings.append('constant_floor_lift_over_5mm')
    candidate[:, 2] += lift
    exported = export_values(template, candidate, model, fps)
    exported['foot_clearance_repair'] = np.asarray(
        'Best-effort T1 leg IK; constant floor guard; optional uniform slowing; sliding allowed; no quality rejection')
    exported['constant_floor_lift_m'] = np.asarray(lift)
    # Check the float32 consumer poses, not only the optimizer's float64 poses.
    saved = poses_from_values(exported, model)
    after, _ = audit(projector, saved, fps, schema)
    dense_metrics, _ = audit(projector, interleave_midpoints(saved), 2*fps, schema)
    for key in ('checked_frames_and_midpoints', 'minimum_foot_clearance_m',
                'maximum_foot_contact_depth_m', 'maximum_other_self_contact_depth_m',
                'maximum_ground_contact_depth_m', 'minimum_foot_height_m'):
        after[key] = dense_metrics[key]
    checks = dict(
        foot_clearance=after['minimum_foot_clearance_m'] >= .004,
        sole_floor=after['minimum_foot_height_m'] >= -2e-5,
        whole_body_floor=after['maximum_ground_contact_depth_m'] <= .0002,
        other_self_collision=after['maximum_other_self_contact_depth_m'] <= .003,
        joint_limits=after['maximum_joint_limit_violation_rad'] <= 2e-6,
        interval_joint_speed=after['maximum_joint_speed_limit_fraction'] <= 1.00001,
        correction_size=delta <= np.deg2rad(20),
        leg_acceleration=after['maximum_leg_acceleration_rad_s2'] <= max(
            100., 1.15*before['maximum_leg_acceleration_rad_s2']),
    )
    checks = {name: bool(passed) for name, passed in checks.items()}
    report.update(after=after, targets_met=checks, maximum_joint_correction_rad=delta,
                  sliding_diagnostic=slip_proxy(exported, fps))
    warnings.extend(name for name, passed in checks.items() if not passed)
    if solver.get('fallback_frames'):
        warnings.append('some_frames_retained_original_pose')
    if solver.get('nonconverged', 0):
        warnings.append('some_solver_steps_did_not_converge')
    try:
        validate_values(exported, schema)
    except ValueError as error:
        # Never publish corrupt arrays, but never drop an otherwise valid source
        # because this optional correction failed. Keep the original export.
        validate_values(values, schema)
        report.update(candidate_after=after, after=before, fallback_reason=str(error),
                      additional_timing_scale=1., constant_floor_lift_m=0.)
        warnings.append('invalid_correction_original_export_retained')
        exported = {k: v.copy() for k, v in values.items()}
    report['warnings'] = warnings
    return exported, report

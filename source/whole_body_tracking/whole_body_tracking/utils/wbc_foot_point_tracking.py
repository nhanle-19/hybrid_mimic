"""Reference-driven Cartesian sole-point tasks for the corner-cap FORCE QP."""
import math

import torch

try:
    from .wbc_acc_contact_policy import FEET
    from .wbc_acc_torch_model import skew
except ImportError:
    from wbc_acc_contact_policy import FEET
    from wbc_acc_torch_model import skew


# Compatibility fallbacks for configurations predating these fields. Current
# training weights are declared by the shared FORCE/FORCE2 controller config.
FOOT_POINT_TRACKING_DEFAULTS = dict(
    foot_point_swing_weight=0.,
    foot_point_support_weight=0.,
    foot_point_release_z_weight=0.,
    foot_point_position_gain=80.,
    foot_point_velocity_gain=16.,
    foot_point_swing_height_low=.005,
    foot_point_swing_height_high=.02,
)


def foot_point_tracking_settings(cfg):
    """Validate optional settings; missing fields preserve archived controllers."""
    settings = {name: getattr(cfg, name, default) for name, default in FOOT_POINT_TRACKING_DEFAULTS.items()}
    for name, value in settings.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if settings['foot_point_swing_height_high'] <= settings['foot_point_swing_height_low']:
        raise ValueError('foot_point_swing_height_high must exceed foot_point_swing_height_low')
    return settings


def sole_point_state(frame, vertices, *, dynamics=False):
    """World-aligned point kinematics; references need no Jacobians or inertia."""
    offset = vertices @ frame['rotation'].transpose(-1, -2)
    omega = frame['velocity'][:, None, 3:].expand_as(offset)
    result = dict(
        position=frame['position'][:, None]+offset,
        velocity=frame['velocity'][:, None, :3]+torch.cross(omega, offset, dim=-1),
    )
    if dynamics:
        result['J'] = frame['J'][:, None, :3]-skew(offset) @ frame['J'][:, None, 3:]
        result['bias'] = (frame['bias'][:, None, :3]
            + torch.cross(frame['bias'][:, None, 3:].expand_as(offset), offset, dim=-1)
            + torch.cross(omega, torch.cross(omega, offset, dim=-1), dim=-1))
    return result


def _foot_point_tracking_data(state, reference, points, settings, ground_height):
    """Prepare ordinary tasks, diagnostics and unscaled release rows once.

    Per-foot costs average four corner residuals. Both support and swing follow
    the reference position AND velocity, including intentional sliding. Neither
    the force caps nor actual contact/height can turn off these tasks.
    """
    swing_weight = settings['foot_point_swing_weight']
    support_weight = settings['foot_point_support_weight']
    release_weight = settings['foot_point_release_z_weight']
    if not (swing_weight or support_weight or release_weight):
        return [], {}, []
    count = len(state['q'])
    floor_lift = torch.as_tensor(reference.get('foot_point_floor_lift_m', 0.),
                                device=points.device, dtype=points.dtype)
    if floor_lift.ndim > 1 or floor_lift.numel() not in (1, count):
        raise ValueError('foot_point_floor_lift_m must be scalar or have one value per environment')
    floor_lift = floor_lift.reshape(-1, 1)
    low, high = (settings[f'foot_point_swing_height_{key}'] for key in ('low', 'high'))
    kp, kd = settings['foot_point_position_gain'], settings['foot_point_velocity_gain']
    tasks, phases, weights, position_errors, velocity_errors, targets = [], [], [], [], [], []
    release_rows = []
    for index, foot in enumerate(FEET):
        actual = sole_point_state(state['frames'][foot], points[index], dynamics=True)
        desired = sole_point_state(reference['frames'][foot], points[index])
        # Export-only floor padding is not an intended hover above the ground.
        # This local tensor is newly constructed; cached reference poses stay intact.
        desired['position'][..., 2] -= floor_lift
        clearance = desired['position'][..., 2].amin(-1)-ground_height
        phase = ((clearance-low)/(high-low)).clamp(0., 1.)
        phase = phase.square()*(3.-2.*phase)
        weight = support_weight+(swing_weight-support_weight)*phase
        position_error = desired['position']-actual['position']
        velocity_error = desired['velocity']-actual['velocity']
        acceleration = kp*position_error+kd*velocity_error
        jacobian, target = actual['J'], acceleration-actual['bias']
        if release_weight:
            release_rows.append((jacobian[..., 2, :], target[..., 2], release_weight*phase/4.))
            # Replace ordinary swing Z gradually; retain XY and support Z.
            # Scale residuals, not their targets alone, to scale squared cost.
            scale = torch.ones_like(target)
            scale[..., 2] = (1.-phase).sqrt()[:, None]
            jacobian = jacobian*scale[..., None]
            target = target*scale
        tasks.append((jacobian.reshape(count, 12, -1), target.reshape(count, 12), weight/4.))
        phases.append(phase)
        weights.append(weight)
        position_errors.append(position_error)
        velocity_errors.append(velocity_error)
        targets.append(acceleration)
    return tasks, dict(
        foot_point_reference_swing=torch.stack(phases, 1),
        foot_point_tracking_weights=torch.stack(weights, 1),
        foot_point_release_z_weights=release_weight*torch.stack(phases, 1),
        foot_point_position_error=torch.stack(position_errors, 1),
        foot_point_velocity_error=torch.stack(velocity_errors, 1),
        foot_point_desired_acceleration=torch.stack(targets, 1),
    ), release_rows


def foot_point_tracking_tasks(state, reference, points, settings, ground_height):
    """Return soft XYZ acceleration tasks and their pre-solve diagnostics."""
    tasks, diagnostics, _ = _foot_point_tracking_data(state, reference, points, settings, ground_height)
    return tasks, diagnostics


def _release_tasks(state, points, gmap, release_rows):
    """Full [qdd, rho] rows for vertical acceleration without own-foot wrench.

    This is a soft counterfactual task. Dynamics and force bounds still include
    the foot's wrench. It needs no measured contact forces or future labels.
    """
    if not release_rows:
        return []
    count, nv, nr = gmap.shape
    if points.shape[:2] != (2, 4) or nr != 32:
        raise ValueError('Release Z requires two feet with four sole corners each')
    # Keep the original factorization/order of operations, with status on
    # device. Invalid rows fail the QP's existing finite/convergence checks
    # without a CUDA-to-host status read at every controller update.
    response, info = torch.linalg.solve_ex(state['M'], gmap, check_errors=False)
    response = torch.where((info == 0)[:, None, None], response, torch.nan)
    tasks = []
    for index, (jacobian, target, weight) in enumerate(release_rows):
        force_rows = gmap.new_zeros((count, 4, nr))
        columns = slice(index*16, (index+1)*16)
        force_rows[..., columns] = -jacobian @ response[..., columns]
        tasks.append((torch.cat((jacobian, force_rows), -1), target, weight))
    return tasks


def foot_point_release_tasks(state, reference, points, settings, ground_height, gmap):
    """Build release rows independently for diagnostics and offline callers."""
    if not settings['foot_point_release_z_weight']:
        return []
    _, _, release_rows = _foot_point_tracking_data(state, reference, points, settings, ground_height)
    return _release_tasks(state, points, gmap, release_rows)


def foot_point_tasks(state, reference, points, settings, ground_height, gmap):
    """Share per-update geometry and targets between ordinary and release costs."""
    tasks, diagnostics, release_rows = _foot_point_tracking_data(state, reference, points, settings, ground_height)
    return tasks, _release_tasks(state, points, gmap, release_rows), diagnostics

"""Evaluate one FORCE clip from frame zero, retaining contact evidence.

Uses the training torso/QP guards, stops on the first reset, and never wraps the
reference. Optional archived manual actions bypass the learned policy without
changing the controller settings or introducing contact masks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--task', choices=('Tracking-WBC-FORCE-T1-v0', 'Tracking-WBC-FORCE-LEGACY-T1-v0',
                                      'Tracking-WBC-FORCE-BETA-T1-v0',
                                      'Tracking-WBC-FORCE-T1-v1', 'Tracking-WBC-FORCE-T1-v2'),
                    default='Tracking-WBC-FORCE-T1-v0')
parser.add_argument('--checkpoint', required=True, type=Path)
parser.add_argument('--motion_file', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--state_noise', choices=('none', 'moderate'), default='none',
                    help='Share moderate sensor readings between actor and QP; physics remains nominal.')
parser.add_argument('--manual_labels', type=Path, help='Archived annotations.npz raw caps; checkpoint supplies configuration only.')
parser.add_argument('--reference_unload_lead_steps', type=int,
                    help='Diagnostic only: force zero caps for reference airborne feet, with this many lead steps.')
parser.add_argument('--reference_unload_height', type=float, default=.003,
                    help='Diagnostic reference unloading threshold, in meters above the reference contact floor.')
parser.add_argument('--posture_kp', type=float, help='Explicit evaluation-only posture position gain.')
parser.add_argument('--posture_kd', type=float, help='Explicit evaluation-only posture velocity gain.')
parser.add_argument('--linear_momentum_gain', type=float, help='Evaluation-only linear momentum error gain.')
parser.add_argument('--angular_momentum_gain', type=float, help='Evaluation-only angular momentum error gain.')
parser.add_argument('--com_position_gain', type=float,
                    help='Evaluation-only global COM-position gain; 0 disables global-position feedback.')
parser.add_argument('--relative_com_position_gain', type=float,
                    help='Override production COM feedback relative to the slower reference foot (0 disables).')
parser.add_argument('--pelvis_weight', type=float,
                    help='Evaluation-only pelvis-orientation objective weight; 0 removes the task.')
parser.add_argument('--torque_smoothing_weight', type=float,
                    help='QP total-joint-torque change cost weight per update; 0 disables.')
for option, description in (
    ('foot_point_swing_weight', 'Four-corner XYZ tracking weight during reference swing (0 disables swing tracking).'),
    ('foot_point_support_weight', 'Four-corner XYZ tracking weight during reference support; tracks reference sliding.'),
    ('foot_point_position_gain', 'Sole-point Cartesian position feedback gain.'),
    ('foot_point_velocity_gain', 'Sole-point Cartesian velocity feedback gain.'),
    ('foot_point_swing_height_low', 'Reference minimum-corner clearance where the support-to-swing blend starts, in meters.'),
    ('foot_point_swing_height_high', 'Reference minimum-corner clearance where the swing weight is fully active, in meters.'),
):
    parser.add_argument('--'+option, type=float, help='Evaluation-only override: '+description)
parser.add_argument('--momentum_rate_feedforward', type=float, default=0.,
                    help='Evaluation-only scale for clip-local reference momentum-rate feedforward (0 disables, 1 is full).')
parser.add_argument('--momentum_tilt_gain', type=float, default=0.,
                    help='Evaluation-only angular momentum-rate correction from body gravity-direction error, in N m (0 disables).')
parser.add_argument('--relative_com_gain', type=float, default=0.,
                    help='Evaluation-only COM feedback relative to a foot anchor, in s^-2 (0 disables).')
parser.add_argument('--relative_com_anchor', choices=('midpoint', 'slower_reference_foot'), default='midpoint',
                    help='Choose both feet midpoint or the reference foot with smaller 3D linear speed.')
parser.add_argument('--relative_com_switch_margin', type=float, default=0.,
                    help='Reference speed advantage required to switch the slower-foot anchor, in m/s; 0 uses direct argmin.')
parser.add_argument('--qp_updates_per_policy', type=int, default=1,
                    help='Evaluation-only QP solves per held policy action; must divide physics decimation.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.reference_unload_lead_steps is not None:
    if 'LEGACY' in args.task or args.manual_labels:
        parser.error('Reference unloading probe requires a FORCE learned policy, without manual labels')
    if not 0 <= args.reference_unload_lead_steps <= 10:
        parser.error('Reference unloading lead must be between 0 and 10 policy steps')
    if not math.isfinite(args.reference_unload_height) or args.reference_unload_height <= 0:
        parser.error('Reference unloading height must be finite and positive')
if args.state_noise != 'none' and 'LEGACY' in args.task:
    parser.error('Shared state noise requires FORCE v0/v1, not archived LEGACY tasks')
if args.qp_updates_per_policy < 1:
    parser.error('QP updates per policy must be positive')
if args.qp_updates_per_policy > 1 and args.state_noise != 'none':
    parser.error('Multiple QP updates require nominal state readings; noisy readings are cached per policy step')
controller_overrides = {key: value for key, value in (
    ('posture_position_gain', args.posture_kp), ('posture_velocity_gain', args.posture_kd),
    ('linear_momentum_gain', args.linear_momentum_gain),
    ('angular_momentum_gain', args.angular_momentum_gain)) if value is not None}
if any(not math.isfinite(value) or value <= 0 for value in controller_overrides.values()):
    parser.error('Posture and momentum gains must be finite and positive')
feedback_overrides = {key: value for key, value in (
    ('com_position_gain', args.com_position_gain),
    ('relative_com_position_gain', args.relative_com_position_gain),
    ('pelvis_weight', args.pelvis_weight),
    ('torque_smoothing_weight', args.torque_smoothing_weight)) if value is not None}
if any(not math.isfinite(value) or value < 0 for value in feedback_overrides.values()):
    parser.error('COM-position gains, pelvis and torque-smoothing weights must be finite and nonnegative')
controller_overrides.update(feedback_overrides)
point_overrides = {name: value for name, value in vars(args).items()
                   if name.startswith('foot_point_') and value is not None}
if point_overrides and 'LEGACY' in args.task:
    parser.error('Sole-point tracking requires the eight-corner FORCE controller')
if any(not math.isfinite(value) or value < 0 for value in point_overrides.values()):
    parser.error('Sole-point tracking weights, gains, and clearance thresholds must be finite and nonnegative')
controller_overrides.update(point_overrides)
if not math.isfinite(args.momentum_rate_feedforward) or args.momentum_rate_feedforward < 0:
    parser.error('Momentum-rate feedforward scale must be finite and nonnegative')
if not math.isfinite(args.momentum_tilt_gain) or args.momentum_tilt_gain < 0:
    parser.error('Momentum tilt gain must be finite and nonnegative')
if not math.isfinite(args.relative_com_gain) or args.relative_com_gain < 0:
    parser.error('Relative COM gain must be finite and nonnegative')
if not math.isfinite(args.relative_com_switch_margin) or args.relative_com_switch_margin < 0:
    parser.error('Relative COM switch margin must be finite and nonnegative')
if args.relative_com_switch_margin and (args.relative_com_anchor != 'slower_reference_foot' or args.relative_com_gain == 0):
    parser.error('A switch margin requires enabled slower-reference-foot COM feedback')
launcher = AppLauncher(args, fast_shutdown=False)
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
import yaml
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.tasks.tracking.config.t1_wbc_acc.motion import WBCACCSinglePassMotion
from whole_body_tracking.utils.wbc_acc_contact_policy import FEET, sole_vertices, finite_difference
from whole_body_tracking.utils.wbc_acc_gpu_control import relative_com_momentum_rate
from whole_body_tracking.utils.wbc_contact_mapping import decode_force_values, encode_force_values


def array(value):
    return value.detach().cpu().numpy().copy()


def configure_physical_capture(base, command):
    """Record training-quality measurements after physics and before reset."""
    from whole_body_tracking.tasks.tracking.config.t1_wbc_force2 import reward_terms as quality
    physical = {}
    original_compute = base.reward_manager.compute

    def compute_and_capture(dt):
        value = original_compute(dt=dt)
        ids, weights, ref_com, points, ref_relative = quality._reference_tracking_geometry(base, command)
        com, relative = quality._actual_tracking_geometry(base, command, ids, weights, points)
        reference_clearance, _, ground = quality._reference_clearance(base)
        frame = int(command.time_steps[0])
        sensors = [base.scene.sensors[f'{side}_foot_ground_contact'] for side in ('left', 'right')]
        force = torch.stack([sensor.data.force_matrix_w[0, 0, 0] for sensor in sensors])
        interval = torch.stack([sensor.data.force_matrix_w_history[0, :, 0, 0, 2].abs().mean()
                                for sensor in sensors])
        physical.update(physical_frame=frame, physical_com=array(com[0]),
            physical_sole_relative=array(relative[0]), physical_ground_force=array(force),
            physical_interval_load=array(interval), physical_reference_com=array(ref_com[frame]),
            physical_reference_sole_relative=array(ref_relative[frame]),
            physical_reference_clearance=array(reference_clearance[frame].reshape(2, 4).amin(-1)),
            physical_clearance=array((relative[0, ..., 2]+com[0, 2]-ground).amin(-1)))
        return value

    base.reward_manager.compute = compute_and_capture
    return physical


def normalized(value):
    """Compare YAML snapshots without constructing Python objects from tags."""
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalized(v) for v in value]
    if callable(value):
        return f'{value.__module__}:{value.__name__}'
    if isinstance(value, str):
        if value.lower() in ('true', 'false', 'null', 'none'):
            return {'true': True, 'false': False, 'null': None, 'none': None}[value.lower()]
        try:
            return float(value)
        except ValueError:
            return value
    return value


def configure_nominal_evaluation(cfg):
    """Remove training randomization regardless of the registered task name."""
    if hasattr(cfg.actions.wbc_force, 'state_noise'):
        cfg.actions.wbc_force.state_noise.enabled = False
    if not getattr(cfg.actions.wbc_force, 'domain_randomization', False):
        return
    nominal = load_cfg_from_registry('Tracking-WBC-FORCE-T1-Eval-v0', 'env_cfg_entry_point')
    cfg.events = nominal.events
    cfg.scene.robot = nominal.scene.robot
    cfg.scene.terrain = nominal.scene.terrain
    cfg.actions.wbc_force.domain_randomization = False
    cfg.commands.motion.pose_range = {}
    cfg.commands.motion.velocity_range = {}
    cfg.commands.motion.joint_position_range = (0., 0.)
    cfg.observations.policy.actual_state.noise = None
    cfg.observations.policy.enable_corruption = False


def configure_checkpoint_observations(cfg, saved):
    """Check layout compatibility; evaluation explicitly controls sensor noise."""
    removals = []
    reference_updates = []
    for name in ('policy', 'critic'):
        group = getattr(cfg.observations, name)
        expected = normalized(saved['observations'][name])
        actual = normalized(group.to_dict())
        # Restore the selected reference ablation from the saved training config.
        # Only the two known layouts are selectable; offsets, scales, history,
        # and every other observation field must still match exactly.
        reference_module = 'whole_body_tracking.tasks.tracking.config.t1_wbc_force2.observations'
        known_references = (reference_module+':reference_window', reference_module+':full_reference_window')
        expected_reference = expected.get('reference', {}).get('func')
        actual_reference = actual.get('reference', {}).get('func')
        if (expected_reference != actual_reference
                and expected_reference in known_references and actual_reference in known_references):
            from whole_body_tracking.tasks.tracking.config.t1_wbc_force2.observations import (
                reference_window, full_reference_window,
            )
            functions = dict(zip(known_references, (reference_window, full_reference_window)))
            actual['reference']['func'] = expected_reference
            reference_updates.append((group.reference, functions[expected_reference]))
        # The shared sensor reader preserves the old 59-value joint/root layout.
        # Only its source/noise changes; allow this known migration, keeping all
        # reference fields, histories, scales and network dimensions checked.
        sensor = actual.get('actual_state', {})
        old_sensor = expected.get('actual_state', {})
        shared_reader = ('whole_body_tracking.tasks.tracking.config.t1_wbc_force2.observations:'
                         'estimated_root_joint_state')
        old_reader = 'whole_body_tracking.tasks.tracking.config.t1_wbc_acc.observations:actual_root_joint_state'
        if (name == 'policy' and sensor.get('func') == shared_reader
                and old_sensor.get('func') in (old_reader, shared_reader)):
            sensor['func'] = old_sensor['func']
            sensor['noise'] = old_sensor.get('noise')
            actual['enable_corruption'] = expected.get('enable_corruption')
        # These blocks were appended over time. Older networks
        # must receive their original inputs, without padding or truncation.
        for term in ('reference_momentum', 'reference_foot_height_difference'):
            if term not in expected and term in actual:
                actual.pop(term)
                removals.append((group, term))
        if expected != actual:
            raise ValueError(f'Training/evaluation observations differ: {name}')
    for group, term in removals:
        delattr(group, term)
    for reference, function in reference_updates:
        reference.func = function


def configure_qp_rate(term, updates, decimation):
    """Re-solve from fresh state within a held action, only in this evaluator.

    Neither policy inference nor reference advancement is called here. The
    original apply_actions reads the current state and applies each new torque.
    """
    if updates < 1 or decimation % updates:
        raise ValueError('QP updates per policy must be a positive divisor of decimation')
    if updates == 1:
        return
    process, apply = term.process_actions, term.apply_actions
    stride, substep = decimation // updates, 0

    def process_actions(actions):
        nonlocal substep
        substep = 0
        process(actions)

    def apply_actions():
        nonlocal substep
        if substep % stride == 0:
            term._qp_update_pending = True
        apply()
        substep += 1

    term.process_actions, term.apply_actions = process_actions, apply_actions


def configure_momentum_feedforward(term, motion, scale):
    """Opt-in reference derivative, without COM-position or pose feedback."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError('Momentum-rate feedforward scale must be finite and nonnegative')
    if scale == 0:
        return
    original = term._reference_states

    def reference_states():
        original()
        momentum = term.references['momentum']
        rate = torch.cat([finite_difference(momentum[start:end], 1./float(motion.fps))
                          for start, end in motion.clip_slices])
        if rate.shape != momentum.shape or not bool(torch.isfinite(rate).all()):
            raise ValueError('Invalid reference momentum-rate feedforward')
        term.references['momentum_rate'] = scale*rate

    term._reference_states = reference_states
    if term.references is not None:
        term._reference_states()


def tilt_momentum_rate(state, reference, gain):
    """Bounded roll/pitch correction; no position or absolute heading error.

    R.T @ world_up is the gravity direction expressed in body coordinates.
    Comparing those vectors ignores the reference heading. Transform the
    correction back to the QP's world axes; its world vertical component is zero.
    This is a candidate target generator, not an exact angular-inertia model.
    """
    current = state['frames']['Trunk']['rotation']
    desired = reference['frames']['Trunk']['rotation']
    local_error = torch.cross(desired[:, 2, :], current[:, 2, :], dim=-1)
    angular = gain*(current@local_error[..., None]).squeeze(-1)
    return torch.cat((torch.zeros_like(angular), angular), -1)


def configure_momentum_tilt(term, gain):
    """Modify only the desired momentum rate, leaving QP tasks/caps unchanged."""
    if not math.isfinite(gain) or gain < 0:
        raise ValueError('Momentum tilt gain must be finite and nonnegative')
    if gain == 0:
        return
    original = term.solver.solve

    def solve(state, reference, *positional, **keyword):
        reference = dict(reference)
        correction = tilt_momentum_rate(state, reference, gain)
        reference['momentum_rate'] = reference.get('momentum_rate', 0.)+correction
        return original(state, reference, *positional, **keyword)

    term.solver.solve = solve


def reference_support_indices(velocities, clip_slices, switch_margin):
    """Reference-only anchor history, restarted independently at each clip."""
    if not math.isfinite(switch_margin) or switch_margin < 0:
        raise ValueError('Relative COM switch margin must be finite and nonnegative')
    speeds = velocities[..., :3].norm(dim=-1)
    indices = speeds.argmin(-1)
    if switch_margin == 0:
        return indices
    # Precompute once on CPU; avoid frame-by-frame GPU synchronization.
    speeds_cpu, selected = speeds.cpu(), indices.cpu().clone()
    for start, end in clip_slices:
        if end <= start:
            continue
        previous = int(selected[start])
        for frame in range(start+1, end):
            other = 1-previous
            if speeds_cpu[frame, other]+switch_margin < speeds_cpu[frame, previous]:
                previous = other
            selected[frame] = previous
    return selected.to(device=velocities.device)


def configure_relative_com(term, gain, anchor='midpoint', *, motion=None, switch_margin=0.):
    if not math.isfinite(gain) or gain < 0:
        raise ValueError('Relative COM gain must be finite and nonnegative')
    if anchor not in ('midpoint', 'slower_reference_foot'):
        raise ValueError('Unknown relative COM anchor')
    if not math.isfinite(switch_margin) or switch_margin < 0:
        raise ValueError('Relative COM switch margin must be finite and nonnegative')
    if switch_margin and (anchor != 'slower_reference_foot' or motion is None or gain == 0):
        raise ValueError('A switch margin requires enabled slower-foot feedback and motion clip boundaries')
    if gain == 0:
        return
    if switch_margin:
        original_reference_states = term._reference_states

        def reference_states():
            original_reference_states()
            velocities = torch.stack([term.references['frames'][foot]['velocity'] for foot in FEET], 1)
            term.references['com_anchor_index'] = reference_support_indices(
                velocities, motion.clip_slices, switch_margin)

        term._reference_states = reference_states
        if term.references is not None:
            term._reference_states()
    original = term.solver.solve

    def solve(state, reference, *positional, **keyword):
        reference = dict(reference)
        correction = relative_com_momentum_rate(state, reference, gain, anchor)
        reference['momentum_rate'] = reference.get('momentum_rate', 0.)+correction
        return original(state, reference, *positional, **keyword)

    term.solver.solve = solve


def configure_checkpoint_feedback(controller, saved_controller):
    """Restore recorded feedback independently of current training defaults.

    Archived checkpoints without relative COM feedback must retain gain zero.
    Normalize only controllers declaring that field, preserving legacy schemas.
    """
    # A removed objective must never be revived by an archived checkpoint.
    # Return its historical value so evaluation records the controller change.
    removed = {}
    if hasattr(controller, 'action_mapping'):
        mapping = saved_controller.setdefault('action_mapping', 'sigmoid')
        if mapping != controller.action_mapping:
            raise ValueError('Checkpoint action mapping differs from the selected FORCE task')
    name = 'foot_point_release_z_weight'
    if name in saved_controller:
        value = saved_controller[name]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid removed training controller setting: {name}={value}')
        removed[name] = saved_controller.pop(name)
    names = ['com_position_gain', 'pelvis_weight']
    if hasattr(controller, 'torque_smoothing_weight') or 'torque_smoothing_weight' in saved_controller:
        saved_controller.setdefault('torque_smoothing_weight', 0.)
        names.append('torque_smoothing_weight')
    if hasattr(controller, 'relative_com_position_gain') or 'relative_com_position_gain' in saved_controller:
        saved_controller.setdefault('relative_com_position_gain', 0.)
        names.append('relative_com_position_gain')
    # Older checkpoints have no Cartesian sole task. Restore zero weights,
    # rather than silently adding a new objective during historical replay.
    for name, default in (
        ('foot_point_swing_weight', 0.), ('foot_point_support_weight', 0.),
        ('foot_point_position_gain', 80.), ('foot_point_velocity_gain', 16.),
        ('foot_point_swing_height_low', .005), ('foot_point_swing_height_high', .02),
    ):
        if hasattr(controller, name) or name in saved_controller:
            saved_controller.setdefault(name, default)
            names.append(name)
    for name in names:
        value = saved_controller[name]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid training controller setting: {name}={value}')
        setattr(controller, name, value)
    if ('foot_point_swing_height_low' in saved_controller and 'foot_point_swing_height_high' in saved_controller
            and saved_controller['foot_point_swing_height_high'] <= saved_controller['foot_point_swing_height_low']):
        raise ValueError('Training foot-point swing height high must exceed low')
    return removed


def configure_checkpoint_height_termination(cfg, saved):
    """Keep archived evaluations comparable when the training default changes."""
    threshold = float(saved['terminations']['anchor_pos']['params']['threshold'])
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('Saved torso-height termination threshold must be finite and positive')
    cfg.terminations.anchor_pos.params['threshold'] = threshold


def main():
    task = args.task
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    agent = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    checkpoint = args.checkpoint.resolve()
    with np.load(args.motion_file, allow_pickle=False) as motion:
        frame_count = len(motion['joint_pos'])
        fps = float(motion['fps'].item())
    if frame_count < 2 or not np.isclose(fps * cfg.sim.dt * cfg.decimation, 1.):
        raise ValueError('A nonempty clip at the policy frequency is required')
    if cfg.decimation % args.qp_updates_per_policy:
        raise ValueError('QP updates per policy must divide physics decimation')
    manual_actions, manual_metadata = None, None
    if args.manual_labels:
        from manual_wbc_schedule import load_force_annotations
        manual_actions, manual_metadata = load_force_annotations(
            args.manual_labels, args.motion_file, frame_count, fps, action_dim=8)
    # Refuse silent controller/network drift from the downloaded training run.
    saved = yaml.load((checkpoint.parent/'params/env.yaml').read_text(), Loader=yaml.BaseLoader)
    configure_checkpoint_height_termination(cfg, saved)
    configure_checkpoint_observations(cfg, saved)
    # Archived eight-output FORCE2 runs predate gain control. Restore their
    # interface explicitly; modern runs may also configure a different range.
    saved_controller = normalized(saved['actions']['wbc_force']['controller'])
    removed_controller_settings = configure_checkpoint_feedback(cfg.actions.wbc_force.controller, saved_controller)
    if hasattr(cfg.actions.wbc_force.controller, 'learned_posture_gains'):
        for name, default in (('learned_posture_gains', False), ('posture_gain_relative_range', .5)):
            value = saved_controller.setdefault(name, default)
            setattr(cfg.actions.wbc_force.controller, name, value)
    # Posture gains are training configuration, including for fixed-gain runs.
    # Restore the archived baseline before checking for unrelated config drift
    # and before applying any explicitly requested evaluation-only override.
    for name in ('posture_position_gain', 'posture_velocity_gain'):
        value = saved_controller[name]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid training controller gain: {name}={value}')
        setattr(cfg.actions.wbc_force.controller, name, value)
    current_action = cfg.actions.wbc_force.to_dict()
    for key in ('controller', 'friction', 'batched_max_iterations', 'batched_tolerance', 'residual_tolerance'):
        expected = saved_controller if key == 'controller' else normalized(saved['actions']['wbc_force'][key])
        if expected != normalized(current_action[key]):
            raise ValueError(f'Training/evaluation action setting differs: {key}')
    for actual, expected, name in ((cfg.sim.dt, saved['sim']['dt'], 'physics dt'),
                                  (cfg.decimation, saved['decimation'], 'decimation')):
        if normalized(actual) != normalized(expected):
            raise ValueError(f'Training/evaluation setting differs: {name}')
    # Validate the baseline first, then apply only explicitly requested gains.
    training_controller = dict(saved_controller, **removed_controller_settings)
    for key, value in controller_overrides.items():
        setattr(cfg.actions.wbc_force.controller, key, value)
    if args.relative_com_gain and getattr(cfg.actions.wbc_force.controller, 'relative_com_position_gain', 0.):
        raise ValueError('Experimental relative COM feedback would duplicate production feedback; '
                         'pass --relative_com_position_gain 0 to use --relative_com_gain')
    evaluation_controller = normalized(cfg.actions.wbc_force.controller.to_dict())
    if any(removed_controller_settings.values()):
        print('[CONTACT EVAL] Removed training controller settings (ordinary XYZ tracking is used): '
              +json.dumps(removed_controller_settings), flush=True)
    if controller_overrides:
        print('[CONTACT EVAL] Explicit controller overrides: '+json.dumps(controller_overrides), flush=True)
    saved_agent = yaml.safe_load((checkpoint.parent/'params/agent.yaml').read_text())
    if saved_agent['policy']['class_name'] != agent.policy.class_name:
        raise ValueError('Checkpoint policy differs from task; old Beta checkpoints use Tracking-WBC-FORCE-BETA-T1-v0')
    if saved_agent.get('learner') != getattr(agent, 'learner', None):
        raise ValueError('Checkpoint learning method differs from the selected task')
    agent_config = agent.to_dict()
    for key in ('policy', 'empirical_normalization', 'algorithm'):
        agent_config[key] = saved_agent[key]
    # Verify training observations above before switching to the nominal benchmark.
    configure_nominal_evaluation(cfg)
    if hasattr(cfg.actions.wbc_force, 'state_noise'):
        cfg.actions.wbc_force.state_noise.enabled = args.state_noise == 'moderate'
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    cfg.commands.motion.class_type = WBCACCSinglePassMotion
    cfg.commands.motion.resampling_time_range = (1.e9, 1.e9)
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    cfg.terminations.motion_complete = None
    cfg.episode_length_s = frame_count / fps + 1.
    cfg.actions.wbc_force.record_diagnostics = True
    cfg.actions.wbc_force.allow_cpu_batched_evaluation = args.device == 'cpu'
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output/'diagnostics.npz'
    if output.exists():
        raise FileExistsError(output)
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg))
    base = env.unwrapped
    records, completed, reason = [], False, ''
    terminations = {name: 0 for name in base.termination_manager.active_terms}
    term = base.action_manager.get_term('wbc_force')
    configure_qp_rate(term, args.qp_updates_per_policy, cfg.decimation)
    command = base.command_manager.get_term('motion')
    configure_momentum_feedforward(term, command.motion, args.momentum_rate_feedforward)
    configure_momentum_tilt(term, args.momentum_tilt_gain)
    configure_relative_com(term, args.relative_com_gain, args.relative_com_anchor,
                           motion=command.motion, switch_margin=args.relative_com_switch_margin)
    physical = configure_physical_capture(base, command) if 'LEGACY' not in args.task else {}
    full_reference = {}
    try:
        obs, _ = env.reset()
        if manual_actions is None:
            runner_class = OnPolicyRunner
            if agent_config.get('learner') in ('hybrid_mpo', 'search_distill'):
                from whole_body_tracking.utils.force_learning_runner import ForceLearningRunner
                runner_class = ForceLearningRunner
            runner = runner_class(env, agent_config, log_dir=None, device=base.device)
            runner.load(str(checkpoint))
            policy = runner.get_inference_policy(device=base.device)
        else:
            manual_actions = torch.as_tensor(manual_actions, device=base.device)
            if getattr(term.cfg.controller, 'action_mapping', 'sigmoid') == 'beta':
                manual_actions = encode_force_values(decode_force_values(manual_actions), 'beta')
            if term.action_dim == 10:
                manual_actions = torch.cat((manual_actions, manual_actions.new_zeros((len(manual_actions), 2))), -1)
        with torch.inference_mode():
            term._reference_states()
            unload_mask = None
            if args.reference_unload_lead_steps is not None:
                from whole_body_tracking.tasks.tracking.config.t1_wbc_force2.reward_terms import _reference_clearance
                reference_height = _reference_clearance(base)[0].reshape(-1, 2, 4).amin(-1)
                airborne = reference_height > args.reference_unload_height
                unload_mask = airborne.clone()
                for lead in range(1, args.reference_unload_lead_steps+1):
                    unload_mask[:-lead] |= airborne[lead:]
                full_reference['full_reference_unload_mask'] = array(unload_mask)
            for field in ('position', 'rotation', 'velocity'):
                full_reference['full_reference_foot_'+field] = array(torch.stack(
                    [term.references['frames'][foot][field] for foot in FEET], 1))
            full_reference['full_reference_q'] = array(term.references['q'])
            full_reference['full_reference_momentum'] = array(term.references['momentum'])
            if 'LEGACY' not in args.task:
                from whole_body_tracking.tasks.tracking.config.t1_wbc_force2.reward_terms import _reference_clearance
                full_reference['full_training_reference_clearance'] = array(
                    _reference_clearance(base)[0].reshape(-1, 2, 4).amin(-1))
            if args.relative_com_anchor == 'slower_reference_foot' or evaluation_controller.get('relative_com_position_gain', 0.):
                velocities = torch.stack([term.references['frames'][foot]['velocity'] for foot in FEET], 1)
                indices = reference_support_indices(velocities, command.motion.clip_slices,
                                                    args.relative_com_switch_margin)
                full_reference['full_reference_com_anchor_index'] = array(indices)
            if 'momentum_rate' in term.references:
                full_reference['full_reference_momentum_rate'] = array(term.references['momentum_rate'])
            full_reference['sole_vertices'] = array(sole_vertices(base.device, torch.float64))
            for step in range(frame_count):
                if not app.is_running():
                    reason = 'Simulator closed'
                    break
                frame = int(command.time_steps[0])
                if frame != step:
                    raise RuntimeError(f'Reference skipped/wrapped: expected {step}, got {frame}')
                state = term._states()
                controller_state = term._controller_state()
                chosen = policy(obs) if manual_actions is None else manual_actions[frame:frame+1]
                if unload_mask is not None:
                    chosen = chosen.clone()
                    zero_action = 0. if getattr(term.cfg.controller, 'action_mapping', 'sigmoid') == 'beta' else -3.
                    chosen[:, :8] = torch.where(unload_mask[frame].repeat_interleave(4)[None],
                                               chosen.new_tensor(zero_action), chosen[:, :8])
                if not torch.isfinite(chosen).all() or not torch.isfinite(obs).all():
                    raise RuntimeError('Nonfinite policy input/output')
                rec = dict(frame=frame, raw_action=array(chosen[0]),
                           cap=array(decode_force_values(chosen, getattr(term.cfg.controller, 'action_mapping', 'sigmoid')).reshape(-1, 2, 4)[0]),
                           actual_q=array(state['q'][0]), reference_q=array(term.references['q'][frame]),
                           actual_v=array(state['v'][0]), controller_q=array(controller_state['q'][0]),
                           controller_v=array(controller_state['v'][0]), actual_com=array(state['com'][0]),
                           reference_com=array(term.references['com'][frame]),
                           actual_momentum=array(state['momentum'][0]),
                           reference_momentum=array(term.references['momentum'][frame]),
                           pre_ground_force=array(term._gpu_ground_forces()[0]),
                           body_contact_force=array(base.scene.sensors['contact_forces'].data.net_forces_w[0]))
                if manual_actions is None and hasattr(runner.alg.policy.actor, 'concentrations'):
                    normalized_obs = runner.obs_normalizer(obs)
                    alpha, beta = runner.alg.policy.actor.concentrations(normalized_obs)
                    rec.update(policy_observation=array(obs[0]), normalized_policy_observation=array(normalized_obs[0]),
                               beta_alpha=array(alpha[0]), beta_beta=array(beta[0]))
                for field in ('position', 'rotation', 'velocity'):
                    rec['foot_'+field] = array(torch.stack([state['frames'][f][field][0] for f in FEET]))
                obs, _, dones, _ = env.step(chosen)
                if physical:
                    if physical['physical_frame'] != frame:
                        raise RuntimeError('Physical readout and executed reference frame differ')
                    rec.update(physical)
                failed = bool(dones[0])
                # A terminated environment has already reset; never record its
                # new state as the terminal state of the attempted motion.
                rec['post_valid'] = not failed
                rec['post_ground_force'] = (np.full((2, 3), np.nan) if failed
                                             else array(term._gpu_ground_forces()[0]))
                records.append(rec)
                if failed:
                    for name in terminations:
                        terminations[name] = int(base.termination_manager.get_term(name)[0])
                    reason = f'First termination at step {step+1}: {terminations}'
                    break
                if (step+1) % 100 == 0:
                    print(f'[CONTACT EVAL] {args.motion_file.stem}: {step+1}/{frame_count}', flush=True)
            completed = len(records) == frame_count and not reason
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'
        raise
    finally:
        metadata = dict(task=task, training_observations_match=True,
            domain_randomization_training=bool(normalized(saved['actions']['wbc_force'].get('domain_randomization', False))),
            domain_randomization_evaluation=args.state_noise != 'none', physics_randomization_evaluation=False,
            state_noise_mode=args.state_noise,
            state_noise_evaluation=(normalized(cfg.actions.wbc_force.state_noise.to_dict())
                if hasattr(cfg.actions.wbc_force, 'state_noise') else None),
            checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            motion_file=str(args.motion_file.resolve()), motion_sha256=hashlib.sha256(args.motion_file.read_bytes()).hexdigest(),
            expected_frames=frame_count, attempted_frames=len(records), completed=completed,
            failure_reason=reason, terminations=terminations, seed=args.seed,
            deterministic=True, policy_dt_s=1/fps, physics_dt_s=cfg.sim.dt,
            qp_updates_per_policy=args.qp_updates_per_policy,
            qp_dt_s=base.step_dt/args.qp_updates_per_policy,
            training_qp_rate_matches=args.qp_updates_per_policy == 1,
            momentum_rate_feedforward_scale=args.momentum_rate_feedforward,
            momentum_rate_feedforward_method='clip-local central differences; one-sided endpoints; no filtering',
            momentum_tilt_gain=args.momentum_tilt_gain,
            momentum_tilt_method='R_actual cross(R_reference.T world_up, R_actual.T world_up); angular momentum rate only',
            relative_com_gain=args.relative_com_gain,
            relative_com_anchor_mode=args.relative_com_anchor,
            relative_com_switch_margin_m_s=args.relative_com_switch_margin,
            relative_com_anchor=('Unweighted midpoint of both foot-link origins, including a swinging foot'
                if args.relative_com_anchor == 'midpoint' else
                'Lower reference 3D linear speed; same foot for actual and reference; initial ties choose left; optional switch margin'),
            production_relative_com_anchor=('slower_reference_foot'
                if evaluation_controller.get('relative_com_position_gain', 0.) else None),
            training_momentum_target_matches=(args.momentum_rate_feedforward == 0 and args.momentum_tilt_gain == 0
                and args.relative_com_gain == 0 and all(
                    training_controller.get(key, 0.) == evaluation_controller.get(key, 0.)
                    for key in ('com_position_gain', 'relative_com_position_gain',
                                'linear_momentum_gain', 'angular_momentum_gain'))),
            training_episode_length_s=float(saved['episode_length_s']), evaluation_episode_length_s=cfg.episode_length_s,
            training_controller_matches=(saved_controller == evaluation_controller
                and not any(removed_controller_settings.values())),
            removed_training_controller_settings=removed_controller_settings,
            controller_overrides=controller_overrides, training_controller=training_controller,
            evaluation_controller=evaluation_controller, reference_preparation=command.reference_preparation,
            qp_contact_model=term.solver.contact_model,
            force_cap_scope=term.solver.force_cap_scope, policy_action_dim=term.action_dim,
            point_force_max_N=array(term.normal_force_max).tolist(),
            qp_contact_points_local=array(term.solver.contact_points(base.device, torch.float64)).tolist(),
            policy_source=('learned_policy_reference_unload_probe' if args.reference_unload_lead_steps is not None
                           else 'learned_policy' if args.manual_labels is None else 'manual_labels'),
            reference_unload_probe=(dict(lead_steps=args.reference_unload_lead_steps,
                                        height_m=args.reference_unload_height)
                                    if args.reference_unload_lead_steps is not None else None),
            manual_labels_file=str(args.manual_labels.resolve()) if args.manual_labels else None,
            manual_labels_sha256=hashlib.sha256(args.manual_labels.read_bytes()).hexdigest() if args.manual_labels else None,
            manual_labels_metadata=manual_metadata,
            contact_policy=('Diagnostic reference unloading override; remaining caps from feedback policy'
                            if args.reference_unload_lead_steps is not None else
                            'Unmodified learned caps, no geometry gate or manual schedule' if args.manual_labels is None
                            else 'Archived manual raw caps with current controller gains and force maxima; no learned policy or geometry gate'),
            measurement='Pre-policy-step kinematics; diagnostic wrench at first physics substep after each QP solve; post forces at last policy substep. Reset samples excluded.',
            physical_measurement=('audit_physical_*: synchronized post-physics/pre-reset training geometry, '
                'instantaneous ground force, and physics-interval mean absolute vertical force; '
                'terminal failure states included.' if physical else None),
            simulation_device=base.device, torso_guards=True, reference_wrap=False,
            height_termination_threshold_m=cfg.terminations.anchor_pos.params['threshold'])
        if term.records:
            term.save_diagnostics(output, completed=completed, failure_reason=reason)
            with np.load(output, allow_pickle=False) as archive:
                data = dict(archive)
            # QP records and audit records have different lengths at higher
            # rates. Preserve both and explicitly identify their time bases.
            ticks = np.rint(data['time']/cfg.sim.dt).astype(np.int64)
            data.update(qp_dt=np.asarray(base.step_dt/args.qp_updates_per_policy),
                        policy_dt=np.asarray(base.step_dt),
                        qp_policy_frame=ticks//cfg.decimation,
                        qp_physics_substep=ticks % cfg.decimation)
            data.update(full_reference)
            data.update({'audit_'+key: np.asarray([r[key] for r in records]) for key in records[0]})
            data.update(metadata_json=np.asarray(json.dumps(metadata)),
                        body_contact_names=np.asarray(base.scene.sensors['contact_forces'].body_names),
                        robot_physics_materials=array(base.scene['robot'].root_physx_view.get_material_properties()))
            np.savez_compressed(output, **data)
        (args.output/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print('[CONTACT EVAL] '+json.dumps(metadata), flush=True)
        env.close()
        print('[CONTACT EVAL] Environment closed; all artifacts saved.', flush=True)


if __name__ == '__main__':
    try:
        main()
    finally:
        app.close()
        print('[CONTACT EVAL] Simulator closed.', flush=True)

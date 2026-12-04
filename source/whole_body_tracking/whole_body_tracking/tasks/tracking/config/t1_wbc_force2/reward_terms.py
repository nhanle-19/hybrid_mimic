"""FORCE2 rewards in percentage points of one reference clip.

RewardManager multiplies terms by step_dt. Return rates here so each executed
reference frame contributes 100 / frame_count before the configured weight.
"""
import math

import torch
from isaaclab.managers import ManagerTermBase

from whole_body_tracking.utils.wbc_contact_mapping import decode_force_values, decode_tracking_gain_scales
from whole_body_tracking.utils.wbc_acc_contact_policy import FEET, sole_vertices
from whole_body_tracking.utils.wbc_acc_torch_model import rotation_xyzw
from whole_body_tracking.utils.wbc_force_learning import (
    ForceMetrics, swing_weights, unloading_weights,
)


def _metrics(env):
    if not hasattr(env, '_wbc_force_metrics'):
        env._wbc_force_metrics = ForceMetrics()
    return env._wbc_force_metrics


def _reference_clearance(env):
    """Cache collider-derived heights in the robot's full body ordering."""
    if not hasattr(env, '_wbc_force_reference_clearance'):
        command = env.command_manager.get_term('motion')
        controller = env.action_manager.get_term('wbc_force').cfg.controller
        body_ids = [command.robot.body_names.index(name) for name in FEET]
        motion = command.motion
        position = motion._body_pos_w[:, body_ids]
        rotation = rotation_xyzw(motion._body_quat_w[:, body_ids][..., [1, 2, 3, 0]])
        vertices = sole_vertices(position.device, position.dtype) @ rotation.transpose(-1, -2)
        heights = vertices[..., 2]+position[..., None, 2]-controller.ground_height
        # Reference geometry supplies reward weights only. For the eight-output
        # policy, a grounded heel must not label the elevated toe as contacting.
        heights = heights.flatten(1) if env.action_manager.action.shape[-1] in (8, 10) else heights.amin(-1)
        env._wbc_force_reference_clearance = (heights, body_ids, controller.ground_height)
    return env._wbc_force_reference_clearance


def reference_motion_complete(env, command_name='motion'):
    """Successful clip boundary, evaluated after executing the final frame."""
    command = env.command_manager.get_term(command_name)
    starts, lengths = _clip_bounds(command)
    return command.time_steps >= starts+lengths-1


def _clip_bounds(command):
    if hasattr(command.motion, 'clip_bounds'):
        return command.motion.clip_bounds(command.time_steps)
    return torch.zeros_like(command.time_steps), torch.full_like(command.time_steps, command.motion.time_step_total)


class _MotionScaledTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.command = env.command_manager.get_term(cfg.params.get('command_name', 'motion'))
        self.frame_count = self.command.motion.time_step_total
        if self.frame_count < 1 or env.step_dt <= 0:
            raise ValueError('FORCE rewards require a nonempty motion and positive control timestep')
        self.step_dt = env.step_dt

    @property
    def scale(self):
        return 100. / (_clip_bounds(self.command)[1] * self.step_dt)


class MotionCompletionReward(_MotionScaledTerm):
    """Credit only newly executed frames, with no credit for skipped prefixes."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.last_frame = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.completed_frames = torch.zeros_like(self.last_frame)
        self.start_frame = torch.full_like(self.last_frame, -1)
        self.episode_clip_start = torch.zeros_like(self.last_frame)
        self.episode_clip_length = torch.full_like(self.last_frame, self.frame_count)
        self.episode_clip_id = torch.zeros_like(self.last_frame)
        self.previous_caps = torch.zeros((env.num_envs, 2), device=env.device)
        self.previous_reference = torch.zeros_like(self.previous_caps)
        self.zero_swing_steps = torch.zeros((env.num_envs, 2), dtype=torch.long, device=env.device)
        self.metrics = _metrics(env)

    def __call__(self, env, command_name='motion'):
        frame = self.command.time_steps
        starts, lengths = _clip_bounds(self.command)
        local_frame = frame-starts
        first = self.start_frame < 0
        self.start_frame[first] = local_frame[first]
        self.episode_clip_start[first] = starts[first]
        self.episode_clip_length[first] = lengths[first]
        if hasattr(self.command.motion, 'frame_clip_ids'):
            self.episode_clip_id[first] = self.command.motion.frame_clip_ids[frame[first]]
        self.metrics.count('Sampling/start_count', first)
        self.metrics.mean('Sampling/start_phase_percent', local_frame.float()*100./lengths, first)
        self.metrics.mean('Sampling/start_frame_zero_percent', (local_frame == 0).float()*100., first)
        self.metrics.mean('Sampling/start_final_sixth_percent', (local_frame >= lengths*5/6).float()*100., first)
        # A held endpoint or an internal clip wrap must not earn extra progress.
        new_frame = (frame > self.last_frame) & (frame >= 0) & (frame < self.frame_count)
        credited = new_frame & ~env.termination_manager.terminated
        self.completed_frames += credited.long()
        self.last_frame.copy_(torch.maximum(self.last_frame, frame))
        self._record_step_metrics(env, frame, first, credited)
        return credited.float()*self.scale

    def _record_step_metrics(self, env, frame, first, credited):
        reference = _reference_clearance(env)[0][frame]
        caps = decode_force_values(env.action_manager.action)
        if caps.shape[-1] == 8:
            for i, side in enumerate(('left', 'right')):
                for corner in range(4):
                    point = i*4+corner
                    self.metrics.mean(f'Caps/{side}_corner_{corner}_mean', caps[:, point])
                    self.metrics.mean(f'Caps/{side}_corner_{corner}_zero_percent', (caps[:, point] == 0).float()*100.)
            # Existing foot-level summaries mean the four normalized caps.
            # A foot is unloaded only when every point cap is zero.
            reference = reference.reshape(-1, 2, 4).amin(-1)
            caps = caps.reshape(-1, 2, 4).mean(-1)
        self.metrics.mean('Caps/both_zero_percent', (caps == 0).all(-1).float()*100.)
        for i, side in enumerate(('left', 'right')):
            swing, stance = reference[:, i] >= .005, reference[:, i] <= .001
            zero = (caps[:, i] == 0).float()*100.
            self.metrics.count(f'Contact/{side}_swing_samples', swing)
            self.metrics.mean(f'Contact/{side}_swing_zero_cap_percent', zero, swing)
            self.metrics.mean(f'Contact/{side}_swing_cap_mean', caps[:, i], swing)
            liftoff = (reference[:, i] > .001) & (self.previous_reference[:, i] <= .001) & ~first
            self.metrics.count(f'Contact/{side}_liftoff_count', liftoff)
            self.metrics.mean(f'Contact/{side}_liftoff_zero_cap_percent', zero, liftoff)
            holding = swing & (caps[:, i] == 0)
            ended = (self.zero_swing_steps[:, i] > 0) & ~holding
            self.metrics.mean(f'Contact/{side}_zero_hold_ms', self.zero_swing_steps[:, i].float()*env.step_dt*1000., ended)
            self.zero_swing_steps[:, i] = torch.where(holding, self.zero_swing_steps[:, i]+1, 0)
            if hasattr(env.scene, 'sensors'):
                sensor = env.scene.sensors[f'{side}_foot_ground_contact']
                fz = sensor.data.force_matrix_w[:, 0, 0, 2]
                self.metrics.mean(f'Contact/{side}_swing_measured_fz_N', fz, swing)
            self.metrics.mean(f'Caps/{side}_stance_zero_percent', zero, stance)
            self.metrics.mean(f'Caps/{side}_mean', caps[:, i])
            self.metrics.mean(f'Caps/{side}_absolute_change', (caps[:, i]-self.previous_caps[:, i]).abs(), ~first)
        self.metrics.mean('Reward/completion_points_per_step', credited.float()*self.scale*env.step_dt*self.cfg.weight)
        self.previous_caps.copy_(caps)
        self.previous_reference.copy_(reference)

    def _clip_names(self):
        motion = self.command.motion
        return enumerate(motion.clip_names) if getattr(motion, 'num_clips', 1) > 1 else ()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        completed, start = self.completed_frames[ids], self.start_frame[ids]
        lengths = self.episode_clip_length[ids]
        valid = start >= 0
        failed = self._env.termination_manager.terminated[ids]
        success = (self.last_frame[ids] >= self.episode_clip_start[ids]+lengths-1) & ~failed
        full = valid & (start == 0)
        available = (lengths-start).clamp_min(1)
        self.metrics.count('Episode/count', valid)
        self.metrics.mean('Episode/start_phase_percent', start.float()*100./lengths, valid)
        self.metrics.mean('Episode/available_suffix_steps', available.float(), valid)
        self.metrics.mean('Episode/executed_clip_percent', completed.float()*100./lengths, valid)
        self.metrics.mean('Episode/suffix_completed_percent', completed.float()*100./available, valid)
        self.metrics.mean('Episode/suffix_success_percent', success.float()*100., valid)
        self.metrics.mean('Episode/failure_percent', failed.float()*100., valid)
        self.metrics.count('FullMotion/episode_count', full)
        self.metrics.mean('FullMotion/completed_percent', completed.float()*100./lengths, full)
        self.metrics.mean('FullMotion/success_percent', success.float()*100., full)
        # One curve per clip: successful frame-zero-to-end training episodes.
        # Counts remain internal to the weighted mean, including across GPUs.
        for clip, name in self._clip_names():
            selected = full & (self.episode_clip_id[ids] == clip)
            self.metrics.mean(f'Motion/{name}/full_success_percent', success.float()*100., selected)
        manager = self._env.termination_manager
        for i, side in enumerate(('left', 'right')):
            hold = self.zero_swing_steps[ids, i]
            self.metrics.mean(f'Contact/{side}_zero_hold_ms', hold.float()*self._env.step_dt*1000., hold > 0)
        for name in ('anchor_pos', 'anchor_ori', 'qp_infeasible'):
            if name in manager.active_terms:
                self.metrics.mean(f'Failure/{name}_percent', manager.get_term(name)[ids].float()*100., valid)
        self.last_frame[ids] = -1
        self.completed_frames[ids] = 0
        self.start_frame[ids] = -1
        self.zero_swing_steps[ids] = 0


class SwingForcePenalty(_MotionScaledTerm):
    """Reduce swing capacity and reward removing each corner's support entirely.

    The reference supplies only a reward weight. Actual contact gating and the NN
    outputs sent to the QP are untouched. The corner policy uses each reference
    corner's clearance; legacy foot caps use the lowest collision vertex. Sum
    over capped units within each environment, preserving the batch dimension.
    Blend a capacity cost with a nonzero-cap cost, retaining the original maximum
    cost per corner. The latter applies only at full reference swing, never in
    the clearance transition or optional unloading lead-in. PPO learns this
    exact-zero preference from sampled rewards, as with the false-zero term.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.capacity_exponent = cfg.params.get('capacity_exponent', 1.)
        self.nonzero_fraction = cfg.params.get('nonzero_fraction', .25)
        if not math.isfinite(self.capacity_exponent) or self.capacity_exponent <= 0:
            raise ValueError('Swing capacity_exponent must be finite and positive')
        if not math.isfinite(self.nonzero_fraction) or not 0 <= self.nonzero_fraction <= 1:
            raise ValueError('Swing nonzero_fraction must be finite and in [0, 1]')
        low = cfg.params.get('clearance_start', .001)
        high = cfg.params.get('clearance_full', .005)
        clearance = _reference_clearance(env)[0]
        self.swing_weight = swing_weights(clearance, low, high)
        self.full_swing = clearance >= high
        slices = getattr(self.command.motion, 'clip_slices', [(0, self.frame_count)])
        self.unloading_weight = torch.cat([unloading_weights(self.swing_weight[start:end],
            cfg.params.get('unload_lead_time', 0.), env.step_dt) for start, end in slices])

    def __call__(self, env, command_name='motion', clearance_start=.001, clearance_full=.005,
                 unload_lead_time=0., capacity_exponent=1., nonzero_fraction=.25):
        caps = decode_force_values(env.action_manager.action)
        frames = self.command.time_steps
        capacity = ((1.-self.nonzero_fraction)*self.unloading_weight[frames]
                    *caps.pow(self.capacity_exponent)).sum(-1)*self.scale
        nonzero = (self.nonzero_fraction*self.full_swing[frames]*(caps > 0)).sum(-1)*self.scale
        value = capacity+nonzero
        metrics = _metrics(env)
        points = env.step_dt*self.cfg.weight
        metrics.mean('Reward/swing_cap_capacity_points_per_step', capacity*points)
        metrics.mean('Reward/swing_cap_nonzero_points_per_step', nonzero*points)
        metrics.mean('Reward/swing_cap_points_per_step', value*points)
        return value


class FalseZeroPenalty(_MotionScaledTerm):
    """Sum reference-contact weights for exact-zero caps in each environment."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.contact_weight = 1.-swing_weights(_reference_clearance(env)[0],
            cfg.params.get('clearance_start', .001), cfg.params.get('clearance_full', .005))

    def __call__(self, env, command_name='motion', clearance_start=.001, clearance_full=.005):
        caps = decode_force_values(env.action_manager.action)
        cost = (self.contact_weight[self.command.time_steps]*(caps == 0)).sum(-1)
        value = cost*self.scale
        _metrics(env).mean('Reward/false_zero_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class TrackingGainDeviationPenalty(_MotionScaledTerm):
    """Mean squared relative Kp/Kd deviation, in the clip's 100-point units."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.controller = env.action_manager.get_term('wbc_force').cfg.controller

    def __call__(self, env, command_name='motion'):
        actions = env.action_manager.action
        if not self.controller.learned_posture_gains:
            return actions.new_zeros(env.num_envs)
        scales = decode_tracking_gain_scales(actions[:, 8:], self.controller.posture_gain_relative_range)
        deviation = (scales-1.).square().mean(-1)
        value = deviation*self.scale
        metrics = _metrics(env)
        for i, (name, default) in enumerate((('kp', self.controller.posture_position_gain),
                                            ('kd', self.controller.posture_velocity_gain))):
            metrics.mean(f'TrackingGains/{name}', scales[:, i]*default)
            metrics.mean(f'TrackingGains/{name}_relative_deviation', (scales[:, i]-1.).abs())
        metrics.mean('Reward/tracking_gain_deviation_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class _PositionTrackingPenalty(_MotionScaledTerm):
    """Shared metric error scale for bounded position-tracking costs."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.error_scale = cfg.params.get('error_scale', .05)
        if not math.isfinite(self.error_scale) or self.error_scale <= 0:
            raise ValueError('Position tracking error_scale must be finite and positive (meters)')


class SolePointTrackingPenalty(_PositionTrackingPenalty):
    """Track all eight QP sole corners relative to whole-body COM, including swing.

    Center actual and reference points on their respective COMs, keeping world
    axes and the same nominal mass weighting as COMTrackingPenalty. Bound each
    corner's squared XYZ error separately, then average. Rotations contribute
    through the rotated corner locations. Caps and measured contact forces never
    gate this reward. Sole-point tracking metrics use these COM-relative errors.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        model = env.action_manager.get_term('wbc_force').dynamics
        body_names = self.command.robot.body_names
        if set(body_names) != set(model.body_names):
            raise ValueError('Sole-point COM tracking requires matching simulator and dynamics bodies')
        order = [model.body_names.index(name) for name in body_names]
        self.body_ids = [body_names.index(name) for name in FEET]
        motion = self.command.motion
        mass = model.mass[order].to(motion._body_pos_w)
        self.mass_weights = mass/mass.sum()
        local_com = model.com_local[order].to(motion._body_pos_w)
        body_rotation = rotation_xyzw(motion._body_quat_w[..., [1, 2, 3, 0]])
        reference_body_com = motion._body_pos_w+(body_rotation@local_com[..., None]).squeeze(-1)
        self.reference_com = (self.mass_weights[None, :, None]*reference_body_com).sum(1)
        self.points = sole_vertices(motion._body_pos_w.device, motion._body_pos_w.dtype)
        position = motion._body_pos_w[:, self.body_ids]-self.reference_com[:, None]
        rotation = body_rotation[:, self.body_ids]
        self.reference_points = self.points@rotation.transpose(-1, -2)+position[:, :, None]

    def __call__(self, env, command_name='motion', error_scale=.05):
        # Rewards run after physics, before command advancement and reset.
        data = self.command.robot.data
        body_com = data.body_com_pos_w-env.scene.env_origins[:, None]
        actual_com = (self.mass_weights.to(body_com)[None, :, None]*body_com).sum(1)
        position = data.body_link_pos_w[:, self.body_ids]-env.scene.env_origins[:, None]-actual_com[:, None]
        rotation = rotation_xyzw(data.body_link_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        actual_points = self.points.to(position)@rotation.transpose(-1, -2)+position[:, :, None]
        squared_error = (actual_points-self.reference_points[self.command.time_steps]).square().sum(-1)
        corner_penalty = -torch.expm1(-squared_error/self.error_scale**2)
        penalty = corner_penalty.mean((1, 2))
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/sole_point_position_sum_squared_m2', squared_error.sum((1, 2)))
        metrics.mean('Tracking/sole_point_position_rmse_m', squared_error.mean((1, 2)).sqrt())
        metrics.mean('Tracking/sole_point_saturated_percent', 100.*(corner_penalty >= .99))
        metrics.mean('Reward/sole_point_tracking_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class GroundedCornerVelocityPenalty(_MotionScaledTerm):
    """Track reference ground-tangential corner velocity, including intended sliding.

    The flat ground is stationary, so world XY velocities are ground-relative.
    Reference clearance supplies the same 1-s weight as the false-zero term.
    Actual contact forces and policy caps never gate this cost.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.velocity_error_scale = cfg.params.get('velocity_error_scale', .2)
        if not math.isfinite(self.velocity_error_scale) or self.velocity_error_scale <= 0:
            raise ValueError('Corner velocity_error_scale must be finite and positive (m/s)')
        clearance, self.body_ids, _ = _reference_clearance(env)
        self.contact_weight = (1.-swing_weights(clearance,
            cfg.params.get('clearance_start', .001), cfg.params.get('clearance_full', .005))).reshape(-1, 2, 4)
        motion = self.command.motion
        self.points = sole_vertices(motion._body_pos_w.device, motion._body_pos_w.dtype)
        rotation = rotation_xyzw(motion._body_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        self.reference_velocity_xy = self._corner_velocity(
            motion._body_lin_vel_w[:, self.body_ids], motion._body_ang_vel_w[:, self.body_ids], rotation)[..., :2]

    def _corner_velocity(self, linear, angular, rotation):
        offset = self.points.to(linear)@rotation.transpose(-1, -2)
        return linear[:, :, None]+torch.cross(angular[:, :, None].expand_as(offset), offset, dim=-1)

    def __call__(self, env, command_name='motion', velocity_error_scale=.2,
                 clearance_start=.001, clearance_full=.005):
        data = self.command.robot.data
        rotation = rotation_xyzw(data.body_link_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        actual = self._corner_velocity(data.body_link_lin_vel_w[:, self.body_ids],
            data.body_link_ang_vel_w[:, self.body_ids], rotation)[..., :2]
        frames = self.command.time_steps
        squared_error = (actual-self.reference_velocity_xy[frames]).square().sum(-1)
        corner_penalty = (squared_error/self.velocity_error_scale**2).clamp_max(1.)
        weight = self.contact_weight[frames]
        denominator = weight.sum((1, 2)).clamp_min(1.)
        penalty = (weight*corner_penalty).sum((1, 2))/denominator
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/grounded_corner_tangential_velocity_rmse_m_s',
                     ((weight*squared_error).sum((1, 2))/denominator).sqrt())
        metrics.mean('Tracking/grounded_corner_velocity_clipped_percent',
                     100.*(weight*(corner_penalty >= 1.)).sum((1, 2))/denominator)
        metrics.mean('Reward/grounded_corner_velocity_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class COMTrackingPenalty(_PositionTrackingPenalty):
    """Track whole-body COM position, linear velocity and angular velocity.

    Reference link poses are transformed using each link's local COM offset.
    COM velocity includes omega cross the rotated local COM offset. A deforming
    robot has no unique rigid-body angular velocity: use the equivalent locked
    angular velocity I_COM^-1 L_COM, including link spin and orbital momentum.
    Both states use world axes and the controller's fixed inertial model. The
    reference uses NPZ poses and velocities directly, without differentiation.
    Actual values use post-physics simulator data, not the earlier QP snapshot.
    Bound position, linear-velocity and angular-velocity costs separately, then
    average so one large error cannot saturate the other two components.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.velocity_error_scale = cfg.params.get('velocity_error_scale', .2)
        self.angular_velocity_error_scale = cfg.params.get('angular_velocity_error_scale', .5)
        for name in ('velocity_error_scale', 'angular_velocity_error_scale'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'COM tracking {name} must be finite and positive')
        model = env.action_manager.get_term('wbc_force').dynamics
        body_names = self.command.robot.body_names
        if set(body_names) != set(model.body_names):
            raise ValueError('COM tracking requires matching simulator and dynamics bodies')
        order = [model.body_names.index(name) for name in body_names]
        motion = self.command.motion
        position = motion._body_pos_w
        self.mass = model.mass[order].to(position)
        self.mass_weights = self.mass/self.mass.sum()
        self.inertia = model.inertia[order].to(position)
        local_com = model.com_local[order].to(position)
        rotation = rotation_xyzw(motion._body_quat_w[..., [1, 2, 3, 0]])
        offset = (rotation@local_com[..., None]).squeeze(-1)
        body_com = position+offset
        body_velocity = motion._body_lin_vel_w+torch.cross(motion._body_ang_vel_w, offset, dim=-1)
        self.reference_com, self.reference_velocity, self.reference_angular_velocity = self._state(
            body_com, body_velocity, motion._body_ang_vel_w, rotation)

    def _state(self, body_com, body_velocity, angular_velocity, rotation):
        weights = self.mass_weights.to(body_com)[None, :, None]
        com = (weights*body_com).sum(1)
        velocity = (weights*body_velocity).sum(1)
        offset = body_com-com[:, None]
        inertia_world = rotation@self.inertia.to(body_com)@rotation.transpose(-1, -2)
        mass = self.mass.to(body_com)[None, :, None]
        relative_linear_momentum = mass*(body_velocity-velocity[:, None])
        spin = (inertia_world@angular_velocity[..., None]).squeeze(-1)
        angular_momentum = (spin+torch.cross(offset, relative_linear_momentum, dim=-1)).sum(1)
        identity = torch.eye(3, device=body_com.device, dtype=body_com.dtype)
        parallel_axis = (offset.square().sum(-1)[..., None, None]*identity
                         -offset[..., :, None]*offset[..., None, :])
        locked_inertia = (inertia_world+mass[..., None]*parallel_axis).sum(1)
        angular = torch.linalg.solve(locked_inertia, angular_momentum[..., None]).squeeze(-1)
        return com, velocity, angular

    def __call__(self, env, command_name='motion', error_scale=.05,
                 velocity_error_scale=.2, angular_velocity_error_scale=.5):
        data = self.command.robot.data
        body_com = data.body_com_pos_w-env.scene.env_origins[:, None]
        rotation = rotation_xyzw(data.body_link_quat_w[..., [1, 2, 3, 0]])
        actual_com, actual_velocity, actual_angular_velocity = self._state(
            body_com, data.body_com_lin_vel_w, data.body_link_ang_vel_w, rotation)
        frames = self.command.time_steps
        position_error = (actual_com-self.reference_com[frames]).square().sum(-1)
        velocity_error = (actual_velocity-self.reference_velocity[frames]).square().sum(-1)
        angular_velocity_error = (actual_angular_velocity-self.reference_angular_velocity[frames]).square().sum(-1)
        normalized_error = torch.stack((position_error/self.error_scale**2,
                                        velocity_error/self.velocity_error_scale**2,
                                        angular_velocity_error/self.angular_velocity_error_scale**2), -1)
        component_penalty = -torch.expm1(-normalized_error)
        penalty = component_penalty.mean(-1)
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/com_position_error_m', position_error.sqrt())
        metrics.mean('Tracking/com_linear_velocity_error_m_s', velocity_error.sqrt())
        metrics.mean('Tracking/com_angular_velocity_error_rad_s', angular_velocity_error.sqrt())
        for i, name in enumerate(('position', 'linear_velocity', 'angular_velocity')):
            metrics.mean(f'Tracking/com_{name}_penalty', component_penalty[:, i])
        metrics.mean('Reward/com_tracking_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class ForceActionChangePenalty(_MotionScaledTerm):
    """Squared decoded-cap changes, excluding the first action after reset."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(decode_force_values(env.action_manager.action))
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, command_name='motion'):
        caps = decode_force_values(env.action_manager.action)
        penalty = (caps-self.previous).square().mean(-1)
        penalty = torch.where(self.valid, penalty, 0.)
        self.previous.copy_(caps)
        self.valid.fill_(True)
        value = penalty*self.scale
        _metrics(env).mean('Reward/cap_change_points_per_step', value*env.step_dt*self.cfg.weight)
        return value

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0.
        self.valid[ids] = False

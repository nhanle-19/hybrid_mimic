"""FORCE2 rewards at a fixed rate, independent of reference clip length.

RewardManager multiplies terms by step_dt. Every running term shares
env.cfg.force_reward_rate; clip percentages remain reporting metrics only.
Failure termination costs a fraction of the full selected clip's alive budget.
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


def _decode_caps(env):
    controller = env.action_manager.get_term('wbc_force').cfg.controller
    return decode_force_values(env.action_manager.action, getattr(controller, 'action_mapping', 'sigmoid'))


def _metrics(env):
    if not hasattr(env, '_wbc_force_metrics'):
        env._wbc_force_metrics = ForceMetrics()
    return env._wbc_force_metrics


def _reference_clearance(env):
    """Cache reference contact heights with the exported floor padding removed."""
    if not hasattr(env, '_wbc_force_reference_clearance'):
        command = env.command_manager.get_term('motion')
        controller = env.action_manager.get_term('wbc_force').cfg.controller
        body_ids = [command.robot.body_names.index(name) for name in FEET]
        motion = command.motion
        position = motion._body_pos_w[:, body_ids]
        rotation = rotation_xyzw(motion._body_quat_w[:, body_ids][..., [1, 2, 3, 0]])
        vertices = sole_vertices(position.device, position.dtype) @ rotation.transpose(-1, -2)
        heights = vertices[..., 2]+position[..., None, 2]-controller.ground_height
        floor_lift = getattr(motion, 'clip_floor_lift_m', None)
        if floor_lift is not None:
            # Correct every corner with its own clip's recorded uniform shift.
            # Keep poses/tracking targets and actual clearance above ground intact.
            heights = heights-floor_lift.to(heights)[motion.frame_clip_ids, None, None]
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


def _reference_tracking_geometry(env, command):
    """Shared nominal-mass COM and COM-relative sole targets for reward/metrics."""
    if not hasattr(env, '_wbc_force_tracking_geometry'):
        model = env.action_manager.get_term('wbc_force').dynamics
        names = command.robot.body_names
        if set(names) != set(model.body_names):
            raise ValueError('Sole-point COM tracking requires matching simulator and dynamics bodies')
        order = [model.body_names.index(name) for name in names]
        body_ids = [names.index(name) for name in FEET]
        motion = command.motion
        mass = model.mass[order].to(motion._body_pos_w)
        weights = mass/mass.sum()
        local_com = model.com_local[order].to(motion._body_pos_w)
        rotation = rotation_xyzw(motion._body_quat_w[..., [1, 2, 3, 0]])
        body_com = motion._body_pos_w+(rotation@local_com[..., None]).squeeze(-1)
        com = (weights[None, :, None]*body_com).sum(1)
        points = sole_vertices(motion._body_pos_w.device, motion._body_pos_w.dtype)
        position = motion._body_pos_w[:, body_ids]-com[:, None]
        relative = points@rotation[:, body_ids].transpose(-1, -2)+position[:, :, None]
        env._wbc_force_tracking_geometry = body_ids, weights, com, points, relative
    return env._wbc_force_tracking_geometry


def _actual_tracking_geometry(env, command, body_ids, weights, points):
    data = command.robot.data
    body_com = data.body_com_pos_w-env.scene.env_origins[:, None]
    com = (weights.to(body_com)[None, :, None]*body_com).sum(1)
    position = data.body_link_pos_w[:, body_ids]-env.scene.env_origins[:, None]-com[:, None]
    rotation = rotation_xyzw(data.body_link_quat_w[:, body_ids][..., [1, 2, 3, 0]])
    relative = points.to(position)@rotation.transpose(-1, -2)+position[:, :, None]
    return com, relative


class _FixedRateTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.command = env.command_manager.get_term(cfg.params.get('command_name', 'motion'))
        self.frame_count = self.command.motion.time_step_total
        if self.frame_count < 1 or not math.isfinite(env.step_dt) or env.step_dt <= 0:
            raise ValueError('FORCE rewards require a nonempty motion and positive control timestep')
        self.step_dt = env.step_dt
        self.scale = float(env.cfg.force_reward_rate)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('force_reward_rate must be finite and positive')


class FailureTerminationPenalty(_FixedRateTerm):
    """Charge once on the failure step; pure timeouts/clip completion are free.

    The weight is a fraction of the full clip's potential alive reward, not
    points per failure. With weight -0.05, RewardManager's step_dt multiplier
    produces -0.05 * clip_frames * step_dt * force_reward_rate. Using the
    selected clip's full length avoids changing this cost with sampled phase,
    elapsed attempt time, or other clips in the library. A failure coinciding
    with a clip boundary still incurs the penalty.
    """

    def __call__(self, env):
        _, lengths = _clip_bounds(self.command)
        value = env.termination_manager.terminated.float()*lengths*self.scale
        _metrics(env).mean('Reward/failure_termination_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class SwingContactForcePenalty(_FixedRateTerm):
    """Linear measured load during reference whole-foot swing, in body weights.

    Every reference sole corner must clear the threshold, with export floor
    padding removed. Sum over feet, averaging |Fz| over ALL physics substeps of
    the executed policy interval. The signal is ground-filtered PhysX contact,
    independent of policy caps, QP forces and actual foot geometry.

    No force deadband, exponential, upper clamp or nonzero-indicator cost:
    positive residual loads keep their linear cost all the way to zero, and
    large loads remain distinguishable. Zero measured load is free even if a
    cap is positive; zero caps do not excuse remaining physical load.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        threshold = cfg.params.get('swing_clearance', .005)
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Swing contact-force clearance must be finite and positive')
        clearance = _reference_clearance(env)[0]
        if clearance.shape[-1] != 8:
            raise ValueError('Swing contact-force reward requires four sole corners per foot')
        self.swing = (clearance.reshape(-1, 2, 4) >= threshold).all(-1)
        model = env.action_manager.get_term('wbc_force').dynamics
        # A fixed nominal scale keeps the reward definition stable under DR.
        self.body_weight = model.mass.sum()*(-model.gravity[2])
        if not bool(torch.isfinite(self.body_weight) & (self.body_weight > 0)):
            raise ValueError('Swing contact-force reward requires positive finite nominal body weight')
        self.substeps = env.cfg.decimation
        self.sensors = [env.scene.sensors[f'{side}_foot_ground_contact'] for side in ('left', 'right')]
        self.history_shape = (env.num_envs, self.substeps, 1, 1, 3)
        for sensor, foot in zip(self.sensors, FEET):
            if (sensor.cfg.history_length != self.substeps or sensor.cfg.update_period != 0.
                    or list(sensor.body_names) != [foot]):
                raise ValueError('Swing contact-force reward requires per-foot physics-rate history for one policy step')

    def __call__(self, env, command_name='motion', swing_clearance=.005):
        loads = []
        for sensor in self.sensors:
            history = sensor.data.force_matrix_w_history
            if history is None or tuple(history.shape) != self.history_shape:
                raise ValueError('Swing contact-force reward requires ground-filtered force history (N, substeps, 1, 1, 3)')
            # Take magnitude before averaging so signed samples cannot cancel.
            loads.append(history[:, :, 0, 0, 2].abs().mean(1))
        force = torch.stack(loads, -1)
        swing = self.swing[self.command.time_steps]
        value = torch.where(swing, force/self.body_weight, 0.).sum(-1)*self.scale
        metrics = _metrics(env)
        for i, side in enumerate(('left', 'right')):
            metrics.mean(f'Contact/{side}_swing_interval_normal_force_N', force[:, i], swing[:, i])
        metrics.mean('Reward/swing_contact_force_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class SwingClearancePenalty(_FixedRateTerm):
    """Opt-in physical clearance deficit, independent of requested kick height.

    Only whole-foot reference swing is eligible. A grounded foot costs one
    unit at any eligible reference height; partial progress decreases that
    cost linearly until the lowest actual corner clears the fixed lift goal.
    Penetration keeps increasing the cost. Export padding affects reference
    eligibility only. Caps and predicted forces never enter this term; the
    existing measured swing-load penalty remains responsible for unloading.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name in ('swing_clearance', 'lift_clearance'):
            value = cfg.params.get(name, .005)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        reference, self.body_ids, self.ground_height = _reference_clearance(env)
        if reference.shape[-1] != 8:
            raise ValueError('Swing clearance reward requires four sole corners per foot')
        self.swing = (reference.reshape(-1, 2, 4) >= cfg.params.get('swing_clearance', .005)).all(-1)
        self.target = cfg.params.get('lift_clearance', .005)
        self.points = sole_vertices(reference.device, reference.dtype)

    def __call__(self, env, command_name='motion', swing_clearance=.005, lift_clearance=.005):
        data = self.command.robot.data
        position = data.body_link_pos_w[:, self.body_ids]-env.scene.env_origins[:, None]
        rotation = rotation_xyzw(data.body_link_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        offset = self.points.to(position)@rotation.transpose(-1, -2)
        actual = (position[..., None, 2]+offset[..., 2]-self.ground_height).amin(-1)
        swing = self.swing[self.command.time_steps]
        deficit = ((self.target-actual)/self.target).clamp_min(0.)
        value = torch.where(swing, deficit, 0.).sum(-1)*self.scale
        metrics = _metrics(env)
        for i, side in enumerate(('left', 'right')):
            metrics.mean(f'Contact/{side}_swing_clearance_goal_percent',
                         100.*(actual[:, i] >= self.target), swing[:, i])
        metrics.mean('Reward/swing_clearance_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class MotionCompletionReward(_FixedRateTerm):
    """Credit new frames; report completion separately from lift/tracking success."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name, default in (('success_fraction', .9), ('lift_clearance', .005),
                              ('lift_force_max', 5.), ('com_error_max', .05), ('sole_error_max', .05)):
            value = cfg.params.get(name, default)
            if not math.isfinite(value) or value <= 0 or (name == 'success_fraction' and value > 1):
                raise ValueError(f'Invalid success criterion {name}')
            setattr(self, name, value)
        self.body_ids, self.mass_weights, self.reference_com, self.points, self.reference_points = (
            _reference_tracking_geometry(env, self.command))
        clearance, _, self.ground_height = _reference_clearance(env)
        reference = clearance.reshape(-1, 2, 4).amin(-1) if clearance.shape[-1] == 8 else clearance
        swing = reference >= .005
        self.swing_prefix = torch.cat((torch.zeros_like(swing[:1], dtype=torch.long), swing.long().cumsum(0)))
        self.requested_swing_steps = torch.zeros((env.num_envs, 2), dtype=torch.long, device=env.device)
        self.good_lift_steps = torch.zeros_like(self.requested_swing_steps)
        self.good_tracking_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.observed_steps = torch.zeros_like(self.good_tracking_steps)
        env._wbc_force_success_fraction = self.success_fraction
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

    def __call__(self, env, command_name='motion', success_fraction=.9, lift_clearance=.005,
                 lift_force_max=5., com_error_max=.05, sole_error_max=.05):
        frame = self.command.time_steps
        starts, lengths = _clip_bounds(self.command)
        local_frame = frame-starts
        first = self.start_frame < 0
        self.start_frame[first] = local_frame[first]
        self.episode_clip_start[first] = starts[first]
        self.episode_clip_length[first] = lengths[first]
        self.requested_swing_steps[first] = self.swing_prefix[(starts+lengths)[first]]-self.swing_prefix[frame[first]]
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
        self._record_step_metrics(env, frame, first, credited, new_frame)
        return credited.float()*self.scale

    def _record_step_metrics(self, env, frame, first, credited, new_frame):
        reference = _reference_clearance(env)[0][frame]
        caps = _decode_caps(env)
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
        com, points = _actual_tracking_geometry(env, self.command, self.body_ids, self.mass_weights, self.points)
        clearance = (points[..., 2]+com[:, None, None, 2]-self.ground_height).amin(-1)
        com_error = (com-self.reference_com[frame]).norm(dim=-1)
        sole_error = (points-self.reference_points[frame]).norm(dim=-1).amax((1, 2))
        tracking = (com_error <= self.com_error_max) & (sole_error <= self.sole_error_max)
        self.good_tracking_steps += (tracking & new_frame).long()
        self.observed_steps += new_frame.long()
        self.metrics.mean('Tracking/within_success_tolerance_percent', tracking.float()*100., new_frame)
        self.metrics.mean('Tracking/max_sole_corner_error_m', sole_error, new_frame)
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
            sensor = env.scene.sensors[f'{side}_foot_ground_contact']
            fz = sensor.data.force_matrix_w[:, 0, 0, 2]
            lift = (clearance[:, i] >= self.lift_clearance) & (fz.abs() <= self.lift_force_max)
            self.good_lift_steps[:, i] += (lift & swing & new_frame).long()
            self.metrics.mean(f'Contact/{side}_swing_measured_fz_N', fz, swing)
            self.metrics.mean(f'Contact/{side}_swing_actual_lift_percent', lift.float()*100., swing & new_frame)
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
        complete = (self.last_frame[ids] >= self.episode_clip_start[ids]+lengths-1) & ~failed
        full = valid & (start == 0)
        available = (lengths-start).clamp_min(1)
        requested = self.requested_swing_steps[ids]
        has_swing = requested.sum(-1) > 0
        # Expected reference samples include the entire attempted suffix. Missing
        # or repeated frames cannot improve quality fractions. Judge each foot.
        lift_ok = (self.good_lift_steps[ids].double() >= self.success_fraction*requested.double()).all(-1)
        tracking_ok = self.good_tracking_steps[ids].double() >= self.success_fraction*available.double()
        complete &= self.observed_steps[ids] == available
        success = complete & lift_ok & tracking_ok
        eligible = valid & has_swing
        self.metrics.count('Episode/count', valid)
        self.metrics.mean('Episode/start_phase_percent', start.float()*100./lengths, valid)
        self.metrics.mean('Episode/available_suffix_steps', available.float(), valid)
        self.metrics.mean('Episode/executed_clip_percent', completed.float()*100./lengths, valid)
        self.metrics.mean('Episode/suffix_completed_percent', completed.float()*100./available, valid)
        self.metrics.mean('Episode/suffix_completion_percent', complete.float()*100., valid)
        self.metrics.mean('Episode/suffix_success_percent', success.float()*100., eligible)
        self.metrics.count('Episode/success_eligible_count', eligible)
        self.metrics.count('Episode/no_swing_count', valid & ~has_swing)
        self.metrics.mean('Episode/tracking_good_percent', self.good_tracking_steps[ids].float()*100./available, valid)
        self.metrics.mean('Episode/failure_percent', failed.float()*100., valid)
        self.metrics.count('FullMotion/episode_count', full)
        self.metrics.count('FullMotion/success_eligible_count', full & has_swing)
        self.metrics.count('FullMotion/no_swing_count', full & ~has_swing)
        self.metrics.mean('FullMotion/completed_percent', completed.float()*100./lengths, full)
        self.metrics.mean('FullMotion/completion_percent', complete.float()*100., full)
        self.metrics.mean('FullMotion/success_percent', success.float()*100., full & has_swing)
        # One curve per clip: successful frame-zero-to-end training episodes.
        # Counts remain internal to the weighted mean, including across GPUs.
        for clip, name in self._clip_names():
            selected = full & (self.episode_clip_id[ids] == clip)
            self.metrics.mean(f'Motion/{name}/full_completion_percent', complete.float()*100., selected)
            self.metrics.mean(f'Motion/{name}/full_success_percent', success.float()*100., selected & has_swing)
        manager = self._env.termination_manager
        for i, side in enumerate(('left', 'right')):
            self.metrics.mean(f'Episode/{side}_swing_actual_lift_percent',
                self.good_lift_steps[ids, i].float()*100./requested[:, i].clamp_min(1), valid & (requested[:, i] > 0))
            hold = self.zero_swing_steps[ids, i]
            self.metrics.mean(f'Contact/{side}_zero_hold_ms', hold.float()*self._env.step_dt*1000., hold > 0)
        for name in ('anchor_pos', 'anchor_ori', 'qp_infeasible'):
            if name in manager.active_terms:
                self.metrics.mean(f'Failure/{name}_percent', manager.get_term(name)[ids].float()*100., valid)
        self.last_frame[ids] = -1
        self.completed_frames[ids] = 0
        self.start_frame[ids] = -1
        self.zero_swing_steps[ids] = 0
        self.requested_swing_steps[ids] = 0
        self.good_lift_steps[ids] = 0
        self.good_tracking_steps[ids] = 0
        self.observed_steps[ids] = 0


class SwingForcePenalty(_FixedRateTerm):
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
        caps = _decode_caps(env)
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


class FootCapConsistencyPenalty(_FixedRateTerm):
    """Discourage within-foot cap differences beyond reference tilt allowance.

    Each of the six corner pairs prefers equal decoded caps, including when all
    caps are positive. There is no activation jump at the first zero. A tilted
    reference support foot permits the lower corner to have the larger cap,
    with a full 0-to-1 difference allowed at tilt_height_scale meters of height
    separation. Equal-height pairs still prefer equality. The allowance fades
    out over the reference whole-foot liftoff ramp; swing needs no edge support.
    Actual tilt never changes the allowance. Also disable this foot's cost when
    both reference and actual lowest sole corners exceed lift_clearance. Actual
    geometry is measured after physics, above the physical floor; export floor
    padding is removed from reference heights only. QP actions are untouched.

    Sum the two feet's normalized squared excess differences. With no allowance,
    1.5 * mean_six_pairs(delta**2) equals 4 * population_variance(caps), bounded
    by one per foot. Uniform caps, including all-zero and all-one, cost zero;
    this term does not independently request unloading or limit total capacity.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        height_scale = cfg.params.get('tilt_height_scale', .02)
        self.lift_clearance = cfg.params.get('lift_clearance', .005)
        low = cfg.params.get('clearance_start', .001)
        high = cfg.params.get('clearance_full', .005)
        if not math.isfinite(height_scale) or height_scale <= 0:
            raise ValueError('Cap consistency tilt_height_scale must be finite and positive (meters)')
        if not math.isfinite(self.lift_clearance) or self.lift_clearance <= 0:
            raise ValueError('Cap consistency lift_clearance must be finite and positive (meters)')
        if not all(math.isfinite(v) for v in (low, high)) or not 0 <= low < high:
            raise ValueError('Cap consistency requires finite clearance_start < clearance_full, starting at >=0')
        clearance, self.body_ids, self.ground = _reference_clearance(env)
        if clearance.shape[-1] != 8:
            raise ValueError('Cap consistency requires four sole corners per foot')
        heights = clearance.reshape(-1, 2, 4)
        self.reference_lifted = heights.amin(-1) > self.lift_clearance
        self.points = sole_vertices(clearance.device, clearance.dtype)
        self.pairs = torch.triu_indices(4, 4, offset=1, device=heights.device)
        # c_i-c_j may be positive only when the reference corner i is lower.
        height_difference = heights[..., self.pairs[1]]-heights[..., self.pairs[0]]
        support = 1.-swing_weights(heights.amin(-1), low, high)
        self.tilt_allowance = (height_difference/height_scale).clamp(-1., 1.)*support[..., None]

    def __call__(self, env, command_name='motion', tilt_height_scale=.02,
                 clearance_start=.001, clearance_full=.005, lift_clearance=.005):
        caps = _decode_caps(env).reshape(-1, 2, 4)
        delta = caps[..., self.pairs[0]]-caps[..., self.pairs[1]]
        allowance = self.tilt_allowance[self.command.time_steps]
        # Distance from [min(allowance, 0), max(allowance, 0)]: equality stays
        # free, and only cap differences consistent with reference tilt relax.
        excess = ((delta-allowance.clamp_min(0.)).clamp_min(0.)
                  +(allowance.clamp_max(0.)-delta).clamp_min(0.))
        foot_cost = 1.5*excess.square().mean(-1)
        data = self.command.robot.data
        rotation = rotation_xyzw(data.body_link_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        offsets = self.points.to(rotation)@rotation.transpose(-1, -2)
        actual_clearance = (offsets[..., 2].amin(-1)+data.body_link_pos_w[:, self.body_ids, 2]
                            -env.scene.env_origins[:, 2:3]-self.ground)
        both_lifted = (self.reference_lifted[self.command.time_steps]
                       & (actual_clearance > self.lift_clearance))
        has_zero_cap = (caps == 0.).any(-1)
        active = ~both_lifted
        foot_cost = torch.where(active, foot_cost, 0.)
        value = foot_cost.sum(-1)*self.scale
        metrics = _metrics(env)
        for i, side in enumerate(('left', 'right')):
            metrics.mean(f'Caps/{side}_consistency_cost', foot_cost[:, i])
            metrics.mean(f'Caps/{side}_tilt_allowance_mean', allowance[:, i].abs().mean(-1))
            metrics.mean(f'Caps/{side}_consistency_zero_cap_percent', 100.*has_zero_cap[:, i])
            metrics.mean(f'Caps/{side}_consistency_disabled_percent', 100.*(~active[:, i]))
        metrics.mean('Reward/foot_cap_consistency_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class FalseZeroPenalty(_FixedRateTerm):
    """Sum reference-contact weights for exact-zero caps in each environment."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.contact_weight = 1.-swing_weights(_reference_clearance(env)[0],
            cfg.params.get('clearance_start', .001), cfg.params.get('clearance_full', .005))

    def __call__(self, env, command_name='motion', clearance_start=.001, clearance_full=.005):
        caps = _decode_caps(env)
        cost = (self.contact_weight[self.command.time_steps]*(caps == 0)).sum(-1)
        value = cost*self.scale
        _metrics(env).mean('Reward/false_zero_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class SupportDeficitPenalty(_FixedRateTerm):
    """Charge insufficient cap capacity on strictly reference-contact corners.

    Compare their summed normal-force ceilings with the executed policy step's
    QP request: max(mg + desired vertical momentum rate - known external Fz, 0).
    The request is captured before physics, including feedback/feedforward,
    independently of the force the constrained QP actually manages to supply.
    Reference export padding is removed before the hard contact threshold.

    A linear deficit in nominal body weights costs zero once capacity suffices.
    Either foot may carry the request; raised corners cannot cover the deficit.
    Frames without any reference-contact corner are exempt (reference flight).
    This is reward supervision only, not a QP mask or a measured-load target.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        threshold = cfg.params.get('contact_clearance', .001)
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError('Support contact_clearance must be finite and nonnegative')
        clearance = _reference_clearance(env)[0]
        if clearance.shape[-1] != 8:
            raise ValueError('Support deficit reward requires four sole corners per foot')
        self.contact = clearance <= threshold
        self.action = env.action_manager.get_term('wbc_force')
        model = self.action.dynamics
        self.body_weight = model.mass.sum()*(-model.gravity[2])
        if not bool(torch.isfinite(self.body_weight) & (self.body_weight > 0)):
            raise ValueError('Support deficit reward requires positive finite nominal body weight')

    def __call__(self, env, command_name='motion', contact_clearance=.001):
        contact = self.contact[self.command.time_steps]
        active = contact.any(-1)
        caps = _decode_caps(env)
        capacity = (caps*self.action.normal_force_max*contact).sum(-1)
        requested = self.action.requested_support_force
        deficit = torch.where(active, (requested-capacity).clamp_min(0.), 0.)
        value = deficit/self.body_weight*self.scale
        # Do not report exact-capacity cases as failures due to decode/sum
        # roundoff. The loss itself retains every positive deficit.
        roundoff = 8*torch.finfo(caps.dtype).eps*torch.maximum(requested, self.body_weight)
        metrics = _metrics(env)
        metrics.mean('Support/reference_contact_percent', 100.*active)
        metrics.mean('Support/requested_force_N', requested, active)
        metrics.mean('Support/reference_capacity_N', capacity, active)
        metrics.mean('Support/deficit_N', deficit, active)
        metrics.mean('Support/insufficient_percent', 100.*(deficit > roundoff), active)
        metrics.mean('Reward/support_deficit_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class TrackingGainDeviationPenalty(_FixedRateTerm):
    """Mean squared relative Kp/Kd deviation at the shared running reward rate."""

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


def _huber_tracking_penalty(squared_error, error_scale):
    normalized = squared_error/error_scale**2
    # Clamp the unused square-root branch to keep its derivative finite at zero.
    return torch.where(normalized <= 1., .5*normalized, normalized.clamp_min(1.).sqrt()-.5)


class _PositionTrackingPenalty(_FixedRateTerm):
    """Shared normalized Huber position cost, quadratic then unbounded linear."""
    position_loss = 'huber'

    def __init__(self, cfg, env):
        if 'penalty_type' in cfg.params:
            raise ValueError('FORCE position tracking always uses Huber; remove the obsolete penalty_type option')
        super().__init__(cfg, env)
        self.error_scale = cfg.params.get('error_scale', .05)
        if not math.isfinite(self.error_scale) or self.error_scale <= 0:
            raise ValueError('Position tracking error_scale must be finite and positive (meters)')

    def position_penalty(self, squared_error):
        return _huber_tracking_penalty(squared_error, self.error_scale)


class SolePointTrackingPenalty(_PositionTrackingPenalty):
    """Track all eight QP sole corners relative to whole-body COM, including swing.

    Center actual and reference points on their respective COMs, keeping world
    axes and the same nominal mass weighting as COMTrackingPenalty. Apply the
    Huber cost to each corner's XYZ error, then average. Rotations contribute
    through the rotated corner locations. Caps and measured contact forces never
    gate this reward. Sole-point tracking metrics use these COM-relative errors.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.body_ids, self.mass_weights, self.reference_com, self.points, self.reference_points = (
            _reference_tracking_geometry(env, self.command))

    def __call__(self, env, command_name='motion', error_scale=.05):
        # Rewards run after physics, before command advancement and reset.
        _, actual_points = _actual_tracking_geometry(env, self.command, self.body_ids, self.mass_weights, self.points)
        squared_error = (actual_points-self.reference_points[self.command.time_steps]).square().sum(-1)
        corner_penalty = self.position_penalty(squared_error)
        penalty = corner_penalty.mean((1, 2))
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/sole_point_position_sum_squared_m2', squared_error.sum((1, 2)))
        metrics.mean('Tracking/sole_point_position_rmse_m', squared_error.mean((1, 2)).sqrt())
        large_error = squared_error >= -math.log(.01)*self.error_scale**2
        # Retain historical diagnostics for run comparisons; Huber has no ceiling.
        metrics.mean('Tracking/sole_point_saturated_percent', torch.zeros_like(squared_error))
        metrics.mean('Tracking/sole_point_beyond_exponential_range_percent', 100.*large_error)
        metrics.mean('Tracking/sole_point_huber_linear_percent', 100.*(squared_error > self.error_scale**2))
        metrics.mean('Reward/sole_point_tracking_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class SolePointVelocityPenalty(_FixedRateTerm):
    """Archived all-phase world XYZ velocity cost; absent from active defaults.

    Include linear velocity and omega cross each rotated corner offset on both
    robots. Average per-corner Huber errors, with no clearance/contact/cap gate.
    Reference velocities come directly from the motion; actual velocities are
    post-physics link readings. Intended sliding and vertical swing both count.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.velocity_error_scale = cfg.params.get('velocity_error_scale', .2)
        if not math.isfinite(self.velocity_error_scale) or self.velocity_error_scale <= 0:
            raise ValueError('Sole velocity_error_scale must be finite and positive (m/s)')
        self.body_ids = [self.command.robot.body_names.index(name) for name in FEET]
        motion = self.command.motion
        self.points = sole_vertices(motion._body_pos_w.device, motion._body_pos_w.dtype)
        rotation = rotation_xyzw(motion._body_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        self.reference_velocity = self._corner_velocity(
            motion._body_lin_vel_w[:, self.body_ids], motion._body_ang_vel_w[:, self.body_ids], rotation)

    def _corner_velocity(self, linear, angular, rotation):
        offset = self.points.to(linear)@rotation.transpose(-1, -2)
        return linear[:, :, None]+torch.cross(angular[:, :, None].expand_as(offset), offset, dim=-1)

    def __call__(self, env, command_name='motion', velocity_error_scale=.2):
        data = self.command.robot.data
        rotation = rotation_xyzw(data.body_link_quat_w[:, self.body_ids][..., [1, 2, 3, 0]])
        actual = self._corner_velocity(data.body_link_lin_vel_w[:, self.body_ids],
            data.body_link_ang_vel_w[:, self.body_ids], rotation)
        squared_error = (actual-self.reference_velocity[self.command.time_steps]).square().sum(-1)
        penalty = _huber_tracking_penalty(squared_error, self.velocity_error_scale).mean((1, 2))
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/sole_point_velocity_rmse_m_s', squared_error.mean((1, 2)).sqrt())
        metrics.mean('Tracking/sole_point_velocity_huber_linear_percent',
                     100.*(squared_error > self.velocity_error_scale**2))
        metrics.mean('Reward/sole_point_velocity_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class GroundedCornerVelocityPenalty(_FixedRateTerm):
    """Bounded reference-grounded XY velocity tracking, including sliding.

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
    Position uses Huber cost, with its own relative weight.
    Linear and angular velocity retain separate exponential costs. Divide the
    weighted sum by three so position tuning does not rescale velocity terms.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.position_weight = cfg.params.get('position_weight', 1.)
        if not math.isfinite(self.position_weight) or self.position_weight < 0:
            raise ValueError('COM tracking position_weight must be finite and nonnegative')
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
                 velocity_error_scale=.2, angular_velocity_error_scale=.5,
                 position_weight=1.):
        data = self.command.robot.data
        body_com = data.body_com_pos_w-env.scene.env_origins[:, None]
        rotation = rotation_xyzw(data.body_link_quat_w[..., [1, 2, 3, 0]])
        actual_com, actual_velocity, actual_angular_velocity = self._state(
            body_com, data.body_com_lin_vel_w, data.body_link_ang_vel_w, rotation)
        frames = self.command.time_steps
        position_error = (actual_com-self.reference_com[frames]).square().sum(-1)
        velocity_error = (actual_velocity-self.reference_velocity[frames]).square().sum(-1)
        angular_velocity_error = (actual_angular_velocity-self.reference_angular_velocity[frames]).square().sum(-1)
        component_penalty = torch.stack((self.position_penalty(position_error),
            -torch.expm1(-velocity_error/self.velocity_error_scale**2),
            -torch.expm1(-angular_velocity_error/self.angular_velocity_error_scale**2)), -1)
        penalty = (self.position_weight*component_penalty[:, 0]+component_penalty[:, 1:].sum(-1))/3
        value = penalty*self.scale
        metrics = _metrics(env)
        metrics.mean('Tracking/com_position_error_m', position_error.sqrt())
        metrics.mean('Tracking/com_linear_velocity_error_m_s', velocity_error.sqrt())
        metrics.mean('Tracking/com_angular_velocity_error_rad_s', angular_velocity_error.sqrt())
        for i, name in enumerate(('position', 'linear_velocity', 'angular_velocity')):
            metrics.mean(f'Tracking/com_{name}_penalty', component_penalty[:, i])
        metrics.mean('Tracking/com_position_weighted_penalty', self.position_weight*component_penalty[:, 0])
        large_error = position_error >= -math.log(.01)*self.error_scale**2
        # Retain historical diagnostics for run comparisons; Huber has no ceiling.
        metrics.mean('Tracking/com_position_saturated_percent', torch.zeros_like(position_error))
        metrics.mean('Tracking/com_position_beyond_exponential_range_percent', 100.*large_error)
        metrics.mean('Tracking/com_position_huber_linear_percent', 100.*(position_error > self.error_scale**2))
        metrics.mean('Reward/com_tracking_points_per_step', value*env.step_dt*self.cfg.weight)
        return value


class ForceActionChangePenalty(_FixedRateTerm):
    """Squared decoded-cap changes, excluding the first action after reset."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(_decode_caps(env))
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, command_name='motion'):
        caps = _decode_caps(env)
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

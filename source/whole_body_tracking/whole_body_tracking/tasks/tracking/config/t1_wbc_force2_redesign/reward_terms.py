"""FORCE2 physical contact rewards with non-saturating error costs.

Four running terms and a one-time failure cost. No policy caps or QP-predicted
forces enter these rewards. All time windows are reset at episode boundaries.
"""
import math
import torch
from isaaclab.managers import ManagerTermBase
from whole_body_tracking.utils.wbc_acc_contact_policy import FEET, sole_vertices
from whole_body_tracking.utils.wbc_acc_torch_model import rotation_xyzw
from whole_body_tracking.utils.wbc_force_learning import ForceMetrics
from whole_body_tracking.utils.force2_physical_rewards import (
    PhysicalRewardCfg, PhysicalWindow, reference_intent, contact_cost,
    movement_cost, balance_cost, load_cost, roughness_cost,
)


def _metrics(env):
    if not hasattr(env, '_wbc_force_metrics'):
        env._wbc_force_metrics = ForceMetrics()
    return env._wbc_force_metrics


def _clip_bounds(command):
    if hasattr(command.motion, 'clip_bounds'):
        return command.motion.clip_bounds(command.time_steps)
    return torch.zeros_like(command.time_steps), torch.full_like(command.time_steps, command.motion.time_step_total)


def reference_motion_complete(env, command_name='motion'):
    command = env.command_manager.get_term(command_name)
    starts, lengths = _clip_bounds(command)
    return command.time_steps >= starts+lengths-1


def reference_geometry(env):
    """Cache geometry after WBC reference preparation; retain per-clip floor offsets."""
    if hasattr(env, '_force2_physical_reference'):
        return env._force2_physical_reference
    command = env.command_manager.get_term('motion')
    motion, robot = command.motion, command.robot
    action = env.action_manager.get_term('wbc_force')
    model = action.dynamics
    feet = [robot.body_names.index(name) for name in FEET]
    root = robot.body_names.index('Trunk')
    order = [model.body_names.index(name) for name in robot.body_names]
    position = motion._body_pos_w
    rotation = rotation_xyzw(motion._body_quat_w[..., [1, 2, 3, 0]])
    vertices = sole_vertices(position.device, position.dtype)
    offset = vertices@rotation[:, feet].transpose(-1, -2)
    height = position[:, feet, None, 2]+offset[..., 2]-action.cfg.controller.ground_height
    floor_lift = getattr(motion, 'clip_floor_lift_m', None)
    if floor_lift is not None:
        height = height-floor_lift.to(height)[motion.frame_clip_ids, None, None]
    velocity = motion._body_lin_vel_w[:, feet, None]+torch.cross(
        motion._body_ang_vel_w[:, feet, None].expand_as(offset), offset, dim=-1)
    mass = model.mass[order].to(position)
    mass_weights = mass/mass.sum()
    body_com = position+(rotation@model.com_local[order].to(position)[..., None]).squeeze(-1)
    com = (body_com*mass_weights[None, :, None]).sum(1)
    body_weight = model.mass.sum()*(-model.gravity[2])
    if not bool(torch.isfinite(body_weight) & (body_weight > 0)):
        raise ValueError('FORCE2 requires positive nominal body weight')
    result = dict(height=height, velocity=velocity, angular=motion._body_ang_vel_w[:, feet],
                  root_height=position[:, root, 2], up=rotation[:, root, 2, :], com=com,
                  feet=feet, root=root, vertices=vertices, mass_weights=mass_weights,
                  body_weight=body_weight.to(position), ground=action.cfg.controller.ground_height)
    env._force2_physical_reference = result
    return result


class _PhysicalState:
    def __init__(self, env):
        self.env, self.command = env, env.command_manager.get_term('motion')
        self.cfg = getattr(env.cfg, 'physical_reward', PhysicalRewardCfg())
        # Hydra can override a field after construction; validate final values.
        self.cfg.__post_init__()
        self.ref = reference_geometry(env)
        self.steps = max(1, int(round(self.cfg.window_s/env.step_dt)))
        if not math.isclose(self.steps*env.step_dt, self.cfg.window_s, abs_tol=1e-7):
            raise ValueError('Physical reward window must be an integer number of policy steps')
        self.window = PhysicalWindow(self.steps, env.num_envs, env.device, self.ref['height'].dtype)
        self.last_frame = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.start_frame = self.last_frame.clone()
        self.cache_step = -1
        self.result = None
        self.sensors = [env.scene.sensors[f'{side}_foot_ground_contact'] for side in ('left', 'right')]
        for sensor, foot in zip(self.sensors, FEET):
            if (sensor.cfg.history_length != env.cfg.decimation or sensor.cfg.update_period != 0.
                    or list(sensor.body_names) != [foot]):
                raise ValueError('FORCE2 physical rewards need per-foot, ground-filtered physics-step force history')

    def reset(self, env_ids):
        if env_ids is None:
            env_ids = slice(None)
        self.window.reset(env_ids)
        self.last_frame[env_ids] = -1
        self.start_frame[env_ids] = -1
        self.cache_step = -1

    def compute(self):
        env, cfg, ref = self.env, self.cfg, self.ref
        step = env.common_step_counter
        if self.cache_step == step:
            return self.result
        frame = self.command.time_steps
        discontinuity = (self.last_frame >= 0) & (frame != self.last_frame+1)
        # Also handle manual phase jumps; normal episode resets clear all history.
        self.window.reset(discontinuity)
        self.start_frame[discontinuity] = -1
        first = self.start_frame < 0
        self.start_frame[first] = frame[first]
        data = self.command.robot.data
        rotation = rotation_xyzw(data.body_link_quat_w[..., [1, 2, 3, 0]])
        feet = ref['feet']
        offset = ref['vertices']@rotation[:, feet].transpose(-1, -2)
        position = data.body_link_pos_w-env.scene.env_origins[:, None]
        height = position[:, feet, None, 2]+offset[..., 2]-ref['ground']
        velocity = data.body_link_lin_vel_w[:, feet, None]+torch.cross(
            data.body_link_ang_vel_w[:, feet, None].expand_as(offset), offset, dim=-1)
        angular = data.body_link_ang_vel_w[:, feet]
        forces = []
        for sensor in self.sensors:
            history = sensor.data.force_matrix_w_history
            expected = (env.num_envs, env.cfg.decimation, 1, 1, 3)
            if history is None or tuple(history.shape) != expected:
                raise ValueError(f'Expected filtered force history {expected}')
            forces.append(history[:, :, 0, 0, 2].abs())
        force_samples_bw = torch.stack(forces, -1)/ref['body_weight']
        force_bw = force_samples_bw.mean(1)
        contact_presence = (force_samples_bw/cfg.contact_force_bw).clamp(0., 1.).mean(1)
        intent = reference_intent(ref['height'][frame], ref['velocity'][frame], cfg)
        required = intent['required'].amin(-1)
        lifted = (height.amin(-1) >= required) & (force_bw <= cfg.swing_load_tolerance_bw)
        self.window.append(velocity=velocity, reference_velocity=ref['velocity'][frame],
                           angular=angular, reference_angular=ref['angular'][frame],
                           ground=intent['ground'], foot_ground=intent['foot_ground'],
                           contact=contact_presence, lifted=lifted.float(), swing=intent['swing'])
        duration = self.window.duration(env.step_dt)[:, None]
        contact = contact_cost(height, intent, self.window.mean('contact'), cfg)
        movement = movement_cost(self.window.mean('velocity', 'ground'),
                                 self.window.mean('reference_velocity', 'ground'),
                                 self.window.mean('angular', 'foot_ground'),
                                 self.window.mean('reference_angular', 'foot_ground'),
                                 intent['ground'], duration, cfg)
        movement += roughness_cost(self.window.std('velocity', 'ground'),
                                   self.window.std('reference_velocity', 'ground'), intent['ground'], cfg)
        com = ((data.body_com_pos_w-env.scene.env_origins[:, None])*ref['mass_weights'][None, :, None]).sum(1)
        actual_up, reference_up = rotation[:, ref['root'], 2, :], ref['up'][frame]
        tilt = torch.atan2(torch.cross(actual_up, reference_up, dim=-1).norm(dim=-1),
                           (actual_up*reference_up).sum(-1))
        balance = balance_cost(position[:, ref['root'], 2]-ref['root_height'][frame], tilt,
                               (com[:, :2]-ref['com'][frame, :2]).norm(dim=-1), cfg)
        load = load_cost(force_bw, intent, cfg)
        self.result = dict(contact=contact.mean(-1), movement=movement.mean(-1),
                           balance=balance, load=load.sum(-1))
        self._log(intent, height, force_bw, lifted, contact, movement, balance, load, frame)
        self.last_frame.copy_(frame)
        self.cache_step = step
        return self.result

    def _log(self, intent, height, force_bw, lifted, contact, movement, balance, load, frame):
        metrics, env = _metrics(self.env), self.env
        for name, cost in (('contact', contact), ('movement', movement), ('balance', balance), ('load', load)):
            metrics.mean('Physical/'+name+'_cost', cost)
            metrics.mean('Physical/'+name+'_cost_above_one_percent', 100.*(cost > 1.))
        sustained = (self.window.mean('lifted') >= 1.-1e-6) & (self.window.mean('swing') >= .9)
        sustained &= (self.window.duration(env.step_dt) >= self.cfg.window_s-1e-7)[:, None]
        for i, side in enumerate(('left', 'right')):
            swing = intent['swing'][:, i] >= .9
            slide = intent['slide'][:, i] >= .9
            ground = intent['ground'][:, i]
            tilt = (ground.amax(-1) >= .9) & (ground.amin(-1) <= .1)
            metrics.mean(f'Physical/{side}_swing_present_percent', 100.*swing)
            metrics.mean(f'Physical/{side}_slide_present_percent', 100.*slide)
            metrics.mean(f'Physical/{side}_tilt_present_percent', 100.*tilt)
            metrics.mean(f'Physical/{side}_swing_lift_percent', 100.*lifted[:, i], swing)
            metrics.mean(f'Physical/{side}_swing_sustained_window_percent', 100.*sustained[:, i], swing)
            metrics.mean(f'Physical/{side}_swing_load_bw', force_bw[:, i], swing)
            metrics.mean(f'Physical/{side}_slide_load_bw', force_bw[:, i], slide)
            metrics.mean(f'Physical/{side}_tilt_contact_cost', contact[:, i], tilt)
            metrics.mean(f'Physical/{side}_slide_movement_cost', movement[:, i], slide)
        starts, lengths = _clip_bounds(self.command)
        failed = env.termination_manager.terminated
        completed = (frame >= starts+lengths-1) & ~failed
        finished = failed | completed
        full = self.start_frame == starts
        metrics.mean('Physical/attempt_completion_percent', 100.*completed, finished)
        metrics.mean('Physical/full_motion_completion_percent', 100.*completed, finished & full)
        metrics.count('Physical/full_motion_attempts', finished & full)
        metrics.count('Physical/failures', failed)


def physical_state(env):
    if not hasattr(env, '_force2_physical_state'):
        env._force2_physical_state = _PhysicalState(env)
    return env._force2_physical_state


class _PhysicalTerm(ManagerTermBase):
    key = None
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.state = physical_state(env)

    def __call__(self, env):
        cost = self.state.compute()[self.key]
        value = cost if self.key == 'load' else 1.-cost
        _metrics(env).mean('Physical/'+self.key+'_reward_per_step', value*self.cfg.weight*env.step_dt)
        return value


class ContactShapeReward(_PhysicalTerm):
    key = 'contact'

    def reset(self, env_ids=None):
        # The single owner clears shared history once per manager reset.
        self.state.reset(env_ids)


class GroundMovementReward(_PhysicalTerm):
    key = 'movement'


class PhysicalBalanceReward(_PhysicalTerm):
    key = 'balance'


class UnwantedLoadPenalty(_PhysicalTerm):
    key = 'load'


class PhysicalFailurePenalty(ManagerTermBase):
    def __call__(self, env):
        # RewardManager multiplies every term by dt, including terminal terms.
        # weight=-2 therefore produces exactly -2 once, independent of clip length.
        return env.termination_manager.terminated.float()/env.step_dt

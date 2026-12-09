"""Archived all-phase velocity class, retained for older configurations."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import make_env, rewards, force_rewards


@pytest.fixture
def archived_velocity_cfg(rewards):
    return NS(func=rewards.SolePointVelocityPenalty, params={'velocity_error_scale': .2}, weight=-.25)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_velocity_tracks_every_axis_during_stance_and_swing(rewards, archived_velocity_cfg, axis):
    env = make_env(frames=2, steps=(0, 1))
    command = env.command_manager.get_term('motion')
    motion, data = command.motion, command.robot.data
    motion._body_pos_w[1, [0, 2], 2] += 1.  # Both reference feet airborne.
    motion._body_lin_vel_w[:, [0, 2], axis] = .2
    data.body_link_lin_vel_w[:, [0, 2], axis] = .2
    cfg = archived_velocity_cfg
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env), torch.zeros(2, dtype=torch.float64))
    # A stationary foot misses the requested velocity in either phase.
    data.body_link_lin_vel_w[:, 2, axis] = 0.
    expected = torch.full((2,), .25, dtype=torch.float64)  # H(1)/2 feet.
    torch.testing.assert_close(term(env)/term.scale, expected)
    env.action_manager.action[0].fill_(-100.)
    env.action_manager.action[1].fill_(100.)
    data.body_link_pos_w += 10.
    for sensor in env.scene.sensors.values():
        sensor.data.force_matrix_w.fill_(1000.)
    torch.testing.assert_close(term(env)/term.scale, expected)


def test_velocity_uses_rotated_corner_offsets_and_angular_velocity(rewards, archived_velocity_cfg):
    env = make_env(steps=(0,))
    command = env.command_manager.get_term('motion')
    motion, data = command.motion, command.robot.data
    # Left foot yaw 90 degrees, angular velocity about world Y; velocity
    # therefore has an out-of-plane component despite zero link translation.
    quat = torch.tensor([2.**-.5, 0., 0., 2.**-.5], dtype=torch.float64)
    motion._body_quat_w[:, 2] = quat
    data.body_link_quat_w[:, 2] = quat
    motion._body_ang_vel_w[:, 2, 1] = 1.
    data.body_link_ang_vel_w[:, 2, 1] = 1.
    cfg = archived_velocity_cfg
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env), torch.zeros(1, dtype=torch.float64))
    data.body_link_ang_vel_w[:, 2] = 0.
    # Rotated corner x is +/-0.05 and z is -0.03. omega_y cross r has
    # squared speed 0.05^2+0.03^2 at each of the four left corners.
    expected = .5*(.05**2+.03**2)/.2**2/2
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([expected], dtype=torch.float64))


def test_velocity_huber_remains_sensitive_to_fast_swing_errors(rewards, archived_velocity_cfg):
    env = make_env(steps=(0,)*5)
    cfg = archived_velocity_cfg
    term = cfg.func(cfg, env)
    speed = torch.tensor([0., .1, .2, .4, .8], dtype=torch.float64)
    term.command.robot.data.body_link_lin_vel_w[:, [0, 2], 2] = speed[:, None]
    weighted = term(env, **cfg.params)/term.scale*cfg.weight
    torch.testing.assert_close(weighted, torch.tensor([0., -.03125, -.125, -.375, -.875], dtype=torch.float64))
    metrics = rewards._metrics(env).drain()
    assert metrics['WBCForce/Tracking/sole_point_velocity_huber_linear_percent'] == 40.


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_velocity_cost_is_equal_across_clip_lengths_including_failure_steps(rewards, archived_velocity_cfg, dt):
    env = make_env(frames=15, steps=(0, 5), dt=dt)
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    command.robot.data.body_link_lin_vel_w[:, [0, 2], 2] = .2
    env.termination_manager.terminated[:] = True
    cfg = archived_velocity_cfg
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env)*dt*cfg.weight,
                               torch.full((2,), -.125*env.cfg.force_reward_rate*dt, dtype=torch.float64))


@pytest.mark.parametrize('scale', [0., -.2, float('nan'), float('inf')])
def test_invalid_velocity_scale_rejected(rewards, scale):
    with pytest.raises(ValueError, match='velocity_error_scale'):
        rewards.SolePointVelocityPenalty(NS(params={'velocity_error_scale': scale}, weight=-.25), make_env())

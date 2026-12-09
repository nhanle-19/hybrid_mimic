"""Physical swing-load reward: dense to zero, no saturation, correct timing."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import (
    make_env, load_with_floor_padding, rewards, force_rewards, reward_config,
)


def measured_env(frames=10, steps=(0,), dt=.02, substeps=10, cache_clearance=True):
    env = make_env(frames=frames, steps=steps, dt=dt)
    env.cfg.decimation = substeps
    env.physics_dt = dt/substeps
    env.action_manager.get_term('wbc_force').dynamics.gravity = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    if cache_clearance:
        # Clear left foot, supported right foot.
        clearance = torch.tensor([[.006]*4+[0.]*4], dtype=torch.float64).repeat(frames, 1)
        env._wbc_force_reference_clearance = (clearance, [2, 0], 0.)
    for side in ('left', 'right'):
        sensor = env.scene.sensors[f'{side}_foot_ground_contact']
        sensor.cfg = NS(history_length=substeps, update_period=0.)
        sensor.body_names = [f'{side}_foot_link']
        sensor.data.force_matrix_w_history = torch.zeros(len(steps), substeps, 1, 1, 3, dtype=torch.float64)
        sensor.data.force_matrix_w = sensor.data.force_matrix_w_history[:, 0]
    return env


def history(env, side='left'):
    return env.scene.sensors[f'{side}_foot_ground_contact'].data.force_matrix_w_history


def test_measured_load_cost_is_linear_from_tiny_residuals_through_large_impacts(rewards, reward_config):
    forces = torch.tensor([0., 1.e-5, .1, 1., 5., 50., 500., 5000.], dtype=torch.float64)
    env = measured_env(steps=(0,)*len(forces))
    history(env)[..., 2] = forces[:, None, None, None]
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    value = term(env)/term.scale
    torch.testing.assert_close(value, forces/term.body_weight)
    assert value[0] == 0 and (value[1:] > value[:-1]).all()
    # Exact-zero caps cannot erase measured load. Actual pose is irrelevant.
    env.action_manager.action.fill_(-40.)
    env.command_manager.get_term('motion').robot.data.body_link_pos_w.fill_(100.)
    torch.testing.assert_close(term(env)/term.scale, value)
    # Positive caps with no physical load incur no cost.
    env.action_manager.action.fill_(40.)
    history(env).zero_()
    torch.testing.assert_close(term(env), torch.zeros_like(value))


def test_linear_loss_keeps_constant_nonzero_slope_for_every_positive_force(rewards, reward_config):
    env = measured_env(steps=(0,)*4)
    force = torch.tensor([1.e-6, .01, 100., 10000.], dtype=torch.float64, requires_grad=True)
    data = env.scene.sensors['left_foot_ground_contact'].data
    vector = torch.stack((torch.zeros_like(force), torch.zeros_like(force), force), -1)
    data.force_matrix_w_history = vector[:, None, None, None].expand(-1, 10, 1, 1, -1)
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    (term(env)/term.scale).sum().backward()
    torch.testing.assert_close(force.grad, torch.ones_like(force)/term.body_weight)


def test_all_four_reference_corners_must_clear_threshold_and_feet_are_independent(rewards, reward_config):
    env = measured_env(frames=5, steps=(0, 1, 2, 3, 4))
    env._wbc_force_reference_clearance = (torch.tensor([
        [.005]*4+[0.]*4,             # Left clears, inclusive threshold.
        [.006]*3+[.0049]+[0.]*4,     # One low corner permits support.
        [.02]*2+[0.]*2+[0.]*4,       # Toe up, heel grounded.
        [0.]*4+[.006]*4,             # Right swing.
        [.006]*8,                    # Both feet swing; sum both costs.
    ], dtype=torch.float64), [2, 0], 0.)
    history(env)[..., 2] = 10.
    history(env, 'right')[..., 2] = 30.
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([10., 0., 0., 30., 40.])/term.body_weight, check_dtype=False)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Contact/left_swing_interval_normal_force_N'] == 10.
    assert logs['WBCForce/Contact/right_swing_interval_normal_force_N'] == 30.


def test_reward_uses_complete_interval_even_if_last_substep_has_zero_force(rewards, reward_config):
    env = measured_env(steps=(0, 0))
    history(env)[0, 1, 0, 0, 2] = 100.
    history(env)[1, :, 0, 0, 2] = torch.tensor([10., -10.]*5)
    history(env)[..., 0] = 1000.  # Tangential components are not normal load.
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    torch.testing.assert_close(term(env)/term.scale, torch.full((2,), 10.)/term.body_weight, check_dtype=False)
    assert env.scene.sensors['left_foot_ground_contact'].data.force_matrix_w[0, 0, 0, 2] == 0.
    # A cleared reset buffer must not retain reward state from the last episode.
    history(env)[0].zero_()
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([0., 10.])/term.body_weight, check_dtype=False)


def test_export_padding_does_not_turn_stance_into_swing(rewards, reward_config, tmp_path):
    env = measured_env(frames=6, steps=tuple(range(6)), cache_clearance=False)
    command = env.command_manager.get_term('motion')
    command.motion._body_pos_w[:, 2, 2] += torch.tensor([0., .004, .006]*2)
    load_with_floor_padding(env, tmp_path, [3, 3], [.003, .006])
    history(env)[..., 2] = 20.
    history(env, 'right')[..., 2] = 20.
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([0., 0., 20.]*2)/term.body_weight, check_dtype=False)


@pytest.mark.parametrize('dt,substeps', [(.01, 5), (.02, 10), (.04, 20)])
def test_force_cost_is_equal_across_clip_lengths_including_failure_steps(rewards, reward_config, dt, substeps):
    env = measured_env(frames=15, steps=(0, 5), dt=dt, substeps=substeps)
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    history(env)[..., 2] = term.body_weight/2
    env.termination_manager.terminated[:] = True
    weighted = term(env)*dt*term.cfg.weight
    expected = -.25*env.cfg.force_reward_rate*dt
    torch.testing.assert_close(weighted, torch.full((2,), expected), check_dtype=False)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Reward/swing_contact_force_points_per_step'] == pytest.approx(expected)


@pytest.mark.parametrize('field,value', [('history_length', 1), ('update_period', .02)])
def test_reward_rejects_stale_or_incomplete_force_history(rewards, reward_config, field, value):
    env = measured_env()
    setattr(env.scene.sensors['left_foot_ground_contact'].cfg, field, value)
    with pytest.raises(ValueError, match='physics-rate history'):
        rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)


@pytest.mark.parametrize('invalid', [None, torch.zeros(1, 1, 1, 1, 3), torch.zeros(1, 10, 2, 1, 3)])
def test_reward_requires_ground_filtered_single_foot_history(rewards, reward_config, invalid):
    env = measured_env()
    term = rewards.SwingContactForcePenalty(reward_config.swing_contact_force, env)
    env.scene.sensors['left_foot_ground_contact'].data.force_matrix_w_history = invalid
    with pytest.raises(ValueError, match='ground-filtered force history'):
        term(env)


@pytest.mark.parametrize('threshold', [0., -.001, float('nan'), float('inf')])
def test_invalid_swing_threshold_rejected(rewards, threshold):
    with pytest.raises(ValueError, match='clearance'):
        rewards.SwingContactForcePenalty(NS(params={'swing_clearance': threshold}, weight=-.5), measured_env())

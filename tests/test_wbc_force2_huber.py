"""Huber-only position rewards preserve geometry and other reward terms."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import make_env, rewards, force_rewards, reward_config


@pytest.mark.parametrize('name,expected', [
    ('sole_point_tracking', [-.375, -.875]),
    ('com_tracking', [-.0625, -7/48]),
])
def test_default_training_position_cost_keeps_distinguishing_large_errors(rewards, reward_config, name, expected):
    env = make_env(steps=(0, 0))
    cfg = getattr(reward_config, name)
    term = cfg.func(cfg, env)
    term.command.robot.data.body_com_pos_w[..., 0] += torch.tensor([.1, .2], dtype=torch.float64)[:, None]
    # Exercise the configured defaults as RewardManager does, including kwargs.
    weighted = term(env, **cfg.params)/term.scale*cfg.weight
    torch.testing.assert_close(weighted, torch.tensor(expected, dtype=torch.float64))
    assert weighted[1] < weighted[0]
    logs = rewards._metrics(env).drain()
    metric = 'sole_point' if name == 'sole_point_tracking' else 'com_position'
    assert logs[f'WBCForce/Tracking/{metric}_saturated_percent'] == 0.
    assert logs[f'WBCForce/Tracking/{metric}_beyond_exponential_range_percent'] == 50.
    assert logs[f'WBCForce/Tracking/{metric}_huber_linear_percent'] == 100.


def huber_cfg(**params):
    return NS(params={'error_scale': .05, **params}, weight=-.12)


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_huber_rewards_follow_actual_position_errors_and_report_no_saturation(rewards, name, sign):
    env = make_env(steps=(0,)*5)
    term = getattr(rewards, name)(huber_cfg(), env)
    error = torch.tensor([0., .025, .05, .1, .2], dtype=torch.float64)
    # Moving all body COMs with the soles fixed produces the same error
    # magnitude for COM position and every COM-relative sole corner.
    term.command.robot.data.body_com_pos_w[..., 0] += sign*error[:, None]
    divisor = 1. if name == 'SolePointTrackingPenalty' else 3.
    expected = torch.tensor([0., .125, .5, 1.5, 3.5], dtype=torch.float64)/divisor
    torch.testing.assert_close(term(env)/term.scale, expected)
    # The unbounded tail must keep differentiating 10 cm from 20 cm errors.
    assert expected[-1] > expected[-2]
    logs = rewards._metrics(env).drain()
    prefix = 'sole_point' if name == 'SolePointTrackingPenalty' else 'com_position'
    assert logs[f'WBCForce/Tracking/{prefix}_saturated_percent'] == 0.
    assert logs[f'WBCForce/Tracking/{prefix}_beyond_exponential_range_percent'] == 20.


@pytest.mark.parametrize('position_weight', [.33, .5])
def test_adjusted_com_position_weight_preserves_velocity_cost(rewards, position_weight):
    env = make_env(steps=(0,))
    cfg = huber_cfg(position_weight=position_weight)
    cfg.weight = -.25
    term = rewards.COMTrackingPenalty(cfg, env)
    data = term.command.robot.data
    data.body_com_pos_w[..., 0] += .1
    position_only = term(env)/term.scale
    torch.testing.assert_close(position_only, torch.tensor([position_weight*1.5/3], dtype=torch.float64))
    data.body_com_lin_vel_w[..., 0] += .2
    with_velocity = term(env)/term.scale
    expected_velocity = -torch.expm1(torch.tensor(-1., dtype=torch.float64))/3
    torch.testing.assert_close(with_velocity-position_only, expected_velocity[None])
    # COM's global weight still applies to all three components.
    torch.testing.assert_close(term(env)*env.step_dt*cfg.weight,
                               -.25*env.cfg.force_reward_rate*env.step_dt*with_velocity)


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
def test_huber_cost_is_independent_of_clip_length_and_origin(rewards, name):
    env = make_env(frames=15, steps=(0, 5))
    term = getattr(rewards, name)(huber_cfg(), env)
    term.command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    data = term.command.robot.data
    data.body_com_pos_w[..., 0] += .1
    before = term(env)
    torch.testing.assert_close(before[0], before[1])
    shift = torch.tensor([[3., -2., 1.], [-4., 2., 3.]], dtype=torch.float64)
    env.scene.env_origins += shift
    data.body_link_pos_w += shift[:, None]
    data.body_com_pos_w += shift[:, None]
    torch.testing.assert_close(term(env), before)


def test_huber_zero_and_transition_have_finite_derivatives(rewards):
    term = rewards.SolePointTrackingPenalty(huber_cfg(), make_env())
    squared = torch.tensor([0., .025**2, .05**2, .1**2], dtype=torch.float64, requires_grad=True)
    term.position_penalty(squared).sum().backward()
    torch.testing.assert_close(squared.grad, torch.tensor([200., 200., 200., 100.], dtype=torch.float64))


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
@pytest.mark.parametrize('penalty_type', ['exponential', 'huber', 'unknown', '', None])
def test_huber_rejects_obsolete_mode_overrides(rewards, name, penalty_type):
    with pytest.raises(ValueError, match='always uses Huber.*penalty_type'):
        getattr(rewards, name)(huber_cfg(penalty_type=penalty_type), make_env())


@pytest.mark.parametrize('weight', [-.1, float('nan'), float('inf')])
def test_huber_rejects_invalid_com_position_weight(rewards, weight):
    with pytest.raises(ValueError, match='position_weight'):
        rewards.COMTrackingPenalty(huber_cfg(position_weight=weight), make_env())

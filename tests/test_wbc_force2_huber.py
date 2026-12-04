"""Optional Huber position rewards preserve geometry and other reward terms."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import make_env, rewards, force_rewards


def huber_cfg(**params):
    return NS(params={'error_scale': .05, 'penalty_type': 'huber', **params}, weight=-.12)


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


def test_adjusted_com_position_weight_preserves_velocity_cost(rewards):
    env = make_env(steps=(0,))
    cfg = huber_cfg(position_weight=.33)
    cfg.weight = -.25
    term = rewards.COMTrackingPenalty(cfg, env)
    data = term.command.robot.data
    data.body_com_pos_w[..., 0] += .1
    position_only = term(env)/term.scale
    torch.testing.assert_close(position_only, torch.tensor([.33*1.5/3], dtype=torch.float64))
    data.body_com_lin_vel_w[..., 0] += .2
    with_velocity = term(env)/term.scale
    expected_velocity = -torch.expm1(torch.tensor(-1., dtype=torch.float64))/3
    torch.testing.assert_close(with_velocity-position_only, expected_velocity[None])
    # COM's global weight still applies to all three components.
    torch.testing.assert_close(term(env)*env.step_dt*cfg.weight*10,
                               -25*with_velocity, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
def test_huber_retains_per_clip_normalization_and_origin_invariance(rewards, name):
    env = make_env(frames=15, steps=(0, 5))
    term = getattr(rewards, name)(huber_cfg(), env)
    term.command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    data = term.command.robot.data
    data.body_com_pos_w[..., 0] += .1
    before = term(env)
    torch.testing.assert_close(before[0], 2*before[1])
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
@pytest.mark.parametrize('penalty_type', ['unknown', '', None])
def test_huber_rejects_invalid_penalty_type(rewards, name, penalty_type):
    with pytest.raises(ValueError, match='penalty_type'):
        getattr(rewards, name)(huber_cfg(penalty_type=penalty_type), make_env())


@pytest.mark.parametrize('weight', [-.1, float('nan'), float('inf')])
def test_huber_rejects_invalid_com_position_weight(rewards, weight):
    with pytest.raises(ValueError, match='position_weight'):
        rewards.COMTrackingPenalty(huber_cfg(position_weight=weight), make_env())

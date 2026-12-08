"""Reference-support capacity must meet the executed QP's vertical request."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import (
    force_rewards, rewards, reward_config, swing_env, make_env, load_with_floor_padding,
)


def support_env(clearance, caps, requested_bw, action_dim=8):
    env = swing_env(clearance, caps, action_dim)
    action = env.action_manager.get_term('wbc_force')
    action.dynamics.gravity = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    body_weight = action.dynamics.mass.sum()*9.81
    action.normal_force_max = body_weight.expand(8)
    action.requested_support_force = body_weight*torch.tensor(requested_bw, dtype=torch.float64)
    return env


@pytest.mark.parametrize('action_dim', [8, 10])
def test_shortfall_decreases_to_zero_and_extra_capacity_earns_no_bonus(rewards, reward_config, action_dim):
    env = support_env([[0.]*4+[.1]*4]*6,
                      [[c]*4+[1.]*4 for c in (0., .025, .125, .25, .5, 1.)],
                      [1.]*6, action_dim)
    term = rewards.SupportDeficitPenalty(reward_config.support_deficit, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([1., .9, .5, 0., 0., 0.], dtype=torch.float64))
    # High caps on the raised foot do not make up the stance deficit. Neither
    # measured loads nor post-physics foot positions can change the labels.
    original = env.action_manager.action.clone()
    env.command_manager.get_term('motion').robot.data.body_link_pos_w.fill_(100.)
    for sensor in env.scene.sensors.values():
        sensor.data.force_matrix_w.fill_(10000.)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([1., .9, .5, 0., 0., 0.], dtype=torch.float64))
    torch.testing.assert_close(env.action_manager.action, original)


def test_strict_corner_mask_flight_and_total_double_support(rewards, reward_config):
    env = support_env([
        [.001, -.002, .001001, .004]+[.1]*4,  # Only the first two corners count.
        [.001001]*8,                        # No strict reference contact.
        [0.]*8,                            # One foot may supply all support.
        [0.]*8,                            # Or split it across feet.
        [0.]*4+[.1]*4,                     # Zero requested upward support.
    ], [[.25]*8, [0.]*8, [.25]*4+[0.]*4, [.125]*8, [0.]*8], [1., 1., 1., 1., 0.])
    term = rewards.SupportDeficitPenalty(reward_config.support_deficit, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([.5, 0., 0., 0., 0.], dtype=torch.float64))
    metrics = rewards._metrics(env).drain()
    assert metrics['WBCForce/Support/reference_contact_percent'] == 80.
    assert metrics['WBCForce/Support/insufficient_percent'] == 25.
    assert metrics['WBCForce/Support/deficit_N'] == pytest.approx(term.body_weight.item()*.5/4)


def test_requested_force_can_exceed_body_weight_without_saturating(rewards, reward_config):
    env = support_env([[0.]*4+[.1]*4]*5, [[.25]*4+[0.]*4]*5,
                      [0., .5, 1., 1.5, 12.])
    term = rewards.SupportDeficitPenalty(reward_config.support_deficit, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([0., 0., 0., .5, 11.], dtype=torch.float64))
    # Capacity uses the controller's configured corner maxima, not an assumed
    # maximum of one body weight per corner.
    env.action_manager.get_term('wbc_force').normal_force_max = term.body_weight.expand(8)*2
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([0., 0., 0., 0., 10.], dtype=torch.float64))


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_clip_scaling_and_failure_step_cost(rewards, reward_config, dt):
    env = support_env([[0.]*8]*15, [[0.]*8]*15, [.5]*15)
    env.step_dt = dt
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    env.termination_manager.terminated[:] = True
    term = rewards.SupportDeficitPenalty(reward_config.support_deficit, env)
    weighted = term(env)*dt*term.cfg.weight
    torch.testing.assert_close(weighted, torch.tensor([-4.]*5+[-2.]*10, dtype=torch.float64),
                               rtol=1e-6, atol=1e-7)  # Shared clip scale uses float32.
    metrics = rewards._metrics(env).drain()
    assert metrics['WBCForce/Reward/support_deficit_points_per_step'] == pytest.approx(weighted.mean().item())


def test_floor_padding_and_mixed_clip_contact_labels(rewards, reward_config, tmp_path):
    env = make_env(frames=6, steps=tuple(range(6)))
    action = env.action_manager.get_term('wbc_force')
    action.dynamics.gravity = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    body_weight = action.dynamics.mass.sum()*9.81
    action.normal_force_max = body_weight.expand(8)
    action.requested_support_force = body_weight.expand(6)
    # All reference corners at 0, 0.5, and 2 mm; the last phase is exempt.
    command = env.command_manager.get_term('motion')
    command.motion._body_pos_w[..., 2] += torch.tensor([0., .0005, .002]*2)[:, None]
    load_with_floor_padding(env, tmp_path, [3, 3], [.003, .006])
    env.action_manager.action.fill_(-40.)
    term = rewards.SupportDeficitPenalty(reward_config.support_deficit, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([1., 1., 0.]*2, dtype=torch.float64))


@pytest.mark.parametrize('threshold', [-.001, float('nan'), float('inf')])
def test_invalid_contact_threshold_rejected(rewards, threshold):
    env = support_env([[0.]*8], [[0.]*8], [1.])
    with pytest.raises(ValueError, match='contact_clearance'):
        rewards.SupportDeficitPenalty(NS(params={'contact_clearance': threshold}, weight=-.5), env)

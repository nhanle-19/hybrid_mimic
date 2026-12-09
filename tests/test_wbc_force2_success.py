"""Physical swing and positional quality gates for FORCE episode success."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import make_env, load_with_floor_padding, rewards, reward_config, force_rewards


def success_env(frames=10, starts=(0,), swing=None):
    env = make_env(frames=frames, steps=starts)
    motion = env.command_manager.get_term('motion').motion
    if swing is None:
        swing = torch.ones(frames, 2, dtype=torch.bool)
    motion._body_pos_w[:, [2, 0], 2] += .02*swing
    env.action_manager.action.fill_(40.)  # Positive caps must not disqualify actual lift.
    return env


def follow_reference(env, rewards):
    command = env.command_manager.get_term('motion')
    data = command.robot.data
    model = env.action_manager.get_term('wbc_force').dynamics
    order = [model.body_names.index(name) for name in command.robot.body_names]
    data.body_link_pos_w = command.motion._body_pos_w[command.time_steps]+env.scene.env_origins[:, None]
    data.body_link_quat_w = command.motion._body_quat_w[command.time_steps].to(data.body_link_pos_w).clone()
    rotation = rewards.rotation_xyzw(data.body_link_quat_w[..., [1, 2, 3, 0]])
    data.body_com_pos_w = data.body_link_pos_w+(rotation@model.com_local[order, :, None].to(rotation)).squeeze(-1)
    for sensor in env.scene.sensors.values():
        sensor.data.force_matrix_w.zero_()
    return data


@pytest.mark.parametrize('mode,bad_frames,expected', [
    ('good', 0, 100.), ('low_foot', 1, 100.), ('low_foot', 2, 0.),
    ('loaded_foot', 2, 0.), ('com_drift', 2, 0.), ('foot_error', 2, 0.),
    ('com_drift', 1, 100.), ('failure', 0, 0.)])
def test_completion_requires_ninety_percent_physical_lift_and_tracking(rewards, reward_config, mode, bad_frames, expected):
    env = success_env()
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    command = env.command_manager.get_term('motion')
    for frame in range(10):
        command.time_steps.fill_(frame)
        data = follow_reference(env, rewards)
        if frame < bad_frames:
            if mode == 'low_foot':
                data.body_link_pos_w[:, 2, 2] -= .02
                data.body_com_pos_w[:, 2, 2] -= .02
            elif mode == 'loaded_foot':
                env.scene.sensors['left_foot_ground_contact'].data.force_matrix_w[..., 2] = 6.
            elif mode == 'com_drift':
                data.body_link_pos_w[..., 0] += .1
                data.body_com_pos_w[..., 0] += .1
            elif mode == 'foot_error':
                data.body_link_pos_w[:, 2, 0] += .1
                data.body_com_pos_w[:, 2, 0] += .1
        env.termination_manager.terminated[:] = mode == 'failure' and frame == 9
        # Reporting thresholds must not change the existing progress reward.
        expected_credit = 0. if env.termination_manager.terminated.item() else env.cfg.force_reward_rate*env.step_dt
        assert (term(env)*env.step_dt).item() == pytest.approx(expected_credit)
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/FullMotion/completion_percent'] == (0. if mode == 'failure' else 100.)
    assert logs['WBCForce/FullMotion/success_percent'] == expected
    assert logs['WBCForce/FullMotion/success_eligible_count'] == 1
    assert logs['WBCForce/Contact/left_swing_zero_cap_percent'] == 0.


def test_lift_fraction_is_per_foot_not_pooled(rewards, reward_config):
    swing = torch.ones(10, 2, dtype=torch.bool)
    swing[2:, 1] = False
    env = success_env(swing=swing)
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    for frame in range(10):
        term.command.time_steps.fill_(frame)
        follow_reference(env, rewards)
        if frame == 0:
            env.scene.sensors['right_foot_ground_contact'].data.force_matrix_w[..., 2] = 6.
        term(env)
    term.reset()
    logs = rewards._metrics(env).drain()
    # 11/12 pooled swing samples would pass 90%, but the right foot is only 50%.
    assert logs['WBCForce/Episode/left_swing_actual_lift_percent'] == 100.
    assert logs['WBCForce/Episode/right_swing_actual_lift_percent'] == 50.
    assert logs['WBCForce/FullMotion/success_percent'] == 0.


@pytest.mark.parametrize('start', [0, 8])
def test_no_swing_intervals_report_completion_without_claiming_lift_success(rewards, reward_config, start):
    swing = torch.zeros(10, 2, dtype=torch.bool)
    if start:
        swing[:5] = True
    env = success_env(starts=(start,), swing=swing)
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    for frame in range(start, 10):
        term.command.time_steps.fill_(frame)
        follow_reference(env, rewards)
        term(env)
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Episode/suffix_completion_percent'] == 100.
    assert logs['WBCForce/Episode/no_swing_count'] == 1
    assert logs['WBCForce/Episode/success_eligible_count'] == 0
    assert 'WBCForce/Episode/suffix_success_percent' not in logs
    assert 'WBCForce/Contact/left_swing_actual_lift_percent' not in logs


def test_failure_before_first_swing_still_counts_as_failed_success_attempt(rewards, reward_config):
    swing = torch.zeros(10, 2, dtype=torch.bool)
    swing[5:] = True
    env = success_env(swing=swing)
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    follow_reference(env, rewards)
    env.termination_manager.terminated[:] = True
    term(env)
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/FullMotion/success_eligible_count'] == 1
    assert logs['WBCForce/FullMotion/success_percent'] == 0.


@pytest.mark.parametrize('dt', [.01, .02, .04])
@pytest.mark.parametrize('rate', [1., 2.5])
def test_equal_step_credit_preserves_suffix_and_multi_clip_reporting(rewards, reward_config, dt, rate):
    swing = torch.zeros(15, 2, dtype=torch.bool)
    swing[5:, 0] = True
    env = success_env(frames=15, starts=(0, 5, 13), swing=swing)
    env.step_dt = dt
    env.cfg.force_reward_rate = rate
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    command.motion.num_clips, command.motion.clip_names = 2, ['stand', 'walk']
    command.motion.frame_clip_ids = torch.cat((torch.zeros(5, dtype=torch.long), torch.ones(10, dtype=torch.long)))
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    points = torch.zeros(3)
    for step in range(10):
        command.time_steps[:] = torch.tensor([min(step, 4), 5+step, min(13+step, 14)])
        follow_reference(env, rewards)
        points += term(env)*dt*term.cfg.weight
    # Full short clip, full long clip, and a two-frame suffix: identical credit
    # per executed frame. Held endpoints and skipped prefixes add nothing.
    torch.testing.assert_close(points, torch.tensor([5., 10., 2.])*rate*dt)
    torch.testing.assert_close(term.requested_swing_steps, torch.tensor([[0, 0], [10, 0], [2, 0]]))
    torch.testing.assert_close(term.observed_steps, torch.tensor([5, 10, 2]))
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/FullMotion/episode_count'] == 2
    assert logs['WBCForce/FullMotion/success_eligible_count'] == 1
    assert logs['WBCForce/FullMotion/success_percent'] == 100.
    assert logs['WBCForce/Episode/suffix_success_percent'] == 100.
    assert logs['WBCForce/Motion/stand/full_completion_percent'] == 100.
    assert 'WBCForce/Motion/stand/full_success_percent' not in logs
    assert logs['WBCForce/Motion/walk/full_success_percent'] == 100.


@pytest.mark.parametrize('actual_height,force,expected', [(.006, 0., 100.), (.004, 0., 0.), (.006, 6., 0.)])
def test_success_uses_unpadded_requests_but_physical_actual_clearance(
        rewards, reward_config, tmp_path, actual_height, force, expected):
    swing = torch.zeros(6, 2, dtype=torch.bool)
    swing[4:, 0] = True
    env = success_env(frames=6, starts=(0, 3, 5), swing=swing)
    load_with_floor_padding(env, tmp_path, [3, 3], [.006, .003])
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    for step in range(3):
        term.command.time_steps[:] = torch.tensor([step, 3+step, 5])
        data = follow_reference(env, rewards)
        for side, body in enumerate((2, 0)):
            # Place the actual sole relative to the real floor, independent of
            # reference padding. 6 mm must pass; 4 mm or a loaded foot must fail.
            target = actual_height*swing[term.command.time_steps, side]
            delta = target+env.scene.env_origins[:, 2]+.03-data.body_link_pos_w[:, body, 2]
            data.body_link_pos_w[:, body, 2] += delta
            data.body_com_pos_w[:, body, 2] += delta
        env.scene.sensors['left_foot_ground_contact'].data.force_matrix_w[..., 2] = force
        term(env)
    assert term.requested_swing_steps.tolist() == [[0, 0], [2, 0], [1, 0]]
    assert term.observed_steps.tolist() == [3, 3, 1]
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/FullMotion/completion_percent'] == 100.
    assert logs['WBCForce/FullMotion/episode_count'] == 2
    assert logs['WBCForce/FullMotion/no_swing_count'] == 1
    assert logs['WBCForce/FullMotion/success_eligible_count'] == 1
    assert logs['WBCForce/FullMotion/success_percent'] == expected
    assert logs['WBCForce/Episode/suffix_success_percent'] == expected
    assert logs['WBCForce/Contact/left_swing_actual_lift_percent'] == expected
    assert logs['WBCForce/Contact/left_swing_zero_cap_percent'] == 0.
    assert 'WBCForce/Contact/right_swing_actual_lift_percent' not in logs
    assert logs['WBCForce/Motion/0/full_completion_percent'] == 100.
    assert 'WBCForce/Motion/0/full_success_percent' not in logs
    assert logs['WBCForce/Motion/1/full_success_percent'] == expected


def test_partial_reset_clears_only_selected_episode_quality(rewards, reward_config):
    env = success_env(starts=(0, 0))
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    follow_reference(env, rewards)
    term(env)
    term.reset(torch.tensor([0]))
    assert term.observed_steps.tolist() == [0, 1]
    assert term.good_lift_steps.tolist() == [[0, 0], [1, 1]]
    assert term.good_tracking_steps.tolist() == [0, 1]
    assert term.requested_swing_steps.tolist() == [[0, 0], [10, 10]]


def test_skipped_frames_cannot_count_as_success(rewards, reward_config):
    env = success_env()
    term = rewards.MotionCompletionReward(reward_config.motion_completion, env)
    for frame in (0, 9):
        term.command.time_steps.fill_(frame)
        follow_reference(env, rewards)
        term(env)
    term.reset()
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/FullMotion/completion_percent'] == 0.
    assert logs['WBCForce/FullMotion/success_percent'] == 0.


@pytest.mark.parametrize('field,value', [('success_fraction', 0.), ('success_fraction', 1.1),
    ('lift_clearance', float('nan')), ('lift_force_max', -1.), ('com_error_max', 0.), ('sole_error_max', float('inf'))])
def test_success_thresholds_must_be_valid(rewards, reward_config, field, value):
    cfg = NS(params=dict(reward_config.motion_completion.params, **{field: value}), weight=1.)
    with pytest.raises(ValueError, match=field):
        rewards.MotionCompletionReward(cfg, success_env())

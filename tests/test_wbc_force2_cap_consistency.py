"""Reference tilt permits edge support without excusing unrelated cap splits."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import (
    make_env, swing_env, load_with_floor_padding, rewards, force_rewards, reward_config,
)


def set_actual_clearance(env, rewards, heights):
    """Place the lowest rotated sole corners at known ground-relative heights."""
    command = env.command_manager.get_term('motion')
    data = command.robot.data
    ids = [command.robot.body_names.index(name) for name in ('left_foot_link', 'right_foot_link')]
    rotation = rewards.rotation_xyzw(data.body_link_quat_w[:, ids][..., [1, 2, 3, 0]])
    offsets = rewards.sole_vertices(rotation.device, rotation.dtype)@rotation.transpose(-1, -2)
    ground = env.action_manager.get_term('wbc_force').cfg.controller.ground_height
    data.body_link_pos_w[:, ids, 2] = (env.scene.env_origins[:, 2:3]+ground
        +torch.as_tensor(heights, dtype=rotation.dtype)-offsets[..., 2].amin(-1))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('action_dim', [8, 10])
def test_flat_feet_uniform_caps_are_free_and_splits_have_modest_bounded_cost(
        rewards, reward_config, dtype, action_dim):
    split = [1., 0., 0., 1.]
    caps = [[0.]*8, [1.]*8, [.3]*4+[.8]*4, split+[0.]*4,
            [0.]*4+split, split*2, [.1, 0., 0., .1]+[0.]*4]
    env = swing_env([[0.]*8]*len(caps), caps, action_dim)
    env.action_manager.action = env.action_manager.action.to(dtype)
    before = env.action_manager.action.clone()
    cfg = reward_config.foot_cap_consistency
    term = cfg.func(cfg, env)
    cost = term(env)/term.scale
    torch.testing.assert_close(cost, cost.new_tensor([0., 0., 0., 1., 1., 2., .01]))
    # Relative to the 100 / clip_frames progress credit: 5% per maximum split.
    torch.testing.assert_close(cost*cfg.weight, cost.new_tensor([0., 0., 0., -.05, -.05, -.1, -.0005]))
    torch.testing.assert_close(env.action_manager.action, before)
    if action_dim == 10:
        env.action_manager.action[:, 8:] = torch.tensor([-100., 300.], dtype=dtype)
        torch.testing.assert_close(term(env)/term.scale, cost)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Caps/left_tilt_allowance_mean'] == 0.
    assert logs['WBCForce/Reward/foot_cap_consistency_points_per_step'] < 0.


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('action_dim', [8, 10])
def test_exact_zero_activates_only_its_own_foot_and_ignores_gain_outputs(
        rewards, reward_config, dtype, action_dim):
    positive = [.9, .6, .3, .1]
    split = [1., 0., 0., 1.]
    env = swing_env([[0.]*8]*5, [
        positive*2, positive+split, split+positive,
        [.9, .6, .3, 0.]+positive, [1.e-6, .6, .9, 1.]+positive,
    ], action_dim)
    env.action_manager.action = env.action_manager.action.to(dtype)
    if action_dim == 10:
        env.action_manager.action[:, 8:] = 0.  # Raw gain zeros are irrelevant.
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    assert rewards.decode_force_values(env.action_manager.action)[4, 0] > 0.
    cost = term(env)/term.scale
    torch.testing.assert_close(cost, cost.new_tensor([0., 1., 1., .45, 0.]))
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Caps/left_consistency_zero_cap_percent'] == 40.
    assert logs['WBCForce/Caps/right_consistency_zero_cap_percent'] == 20.
    assert logs['WBCForce/Caps/left_consistency_disabled_percent'] == 60.
    assert logs['WBCForce/Caps/right_consistency_disabled_percent'] == 80.


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_zero_gate_tracks_decoded_dead_zone_crossings_without_latching(rewards, reward_config, dtype):
    env = make_env(steps=(0,))
    env.action_manager.action = torch.zeros(1, 8, dtype=dtype)
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    # Raw zero maps to a positive cap. Only crossing the decoder's zero region
    # activates the penalty; moving back to a positive cap turns it off again.
    boundary = torch.logit(torch.tensor(.1, dtype=dtype))
    for raw, active in [(0., False), (boundary+1.e-4, False),
                        (boundary-1.e-4, True), (-10., True),
                        (boundary+1.e-4, False), (0., False)]:
        env.action_manager.action[0, 0] = raw
        assert (term(env).item() > 0.) == active


def test_reference_tilt_allows_lower_edge_support_but_not_inverse_or_diagonal_splits(rewards, reward_config):
    pitch = [0., 0., .02, .02]
    roll = [0., .02, 0., .02]
    env = swing_env([pitch+[0.]*4]*3+[[0., 0., .01, .01]+[0.]*4,
                    pitch+[0.]*4, roll+[0.]*4, [0.]*4+pitch], [
        [1., 1., 0., 0.]+[0.]*4,  # Grounded heel carries more capacity: allowed.
        [0., 0., 1., 1.]+[0.]*4,  # Raised toe gets more capacity: penalized.
        [1., 0., 0., 1.]+[0.]*4,  # Tilt does not justify this diagonal split.
        [1., 1., 0., 0.]+[0.]*4,  # Half the allowed height separation.
        [.6]*4+[0.]*4,             # Equality remains free even with tilt.
        [1., 0., 1., 0.]+[0.]*4,  # Side-edge support for roll.
        [0.]*4+[1., 1., 0., 0.],  # Right foot has its own allowance.
    ])
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([0., 1., .75, .25, 0., 0., 0.], dtype=torch.float64))


def test_tilt_allowance_fades_at_reference_liftoff_and_cannot_be_gamed_by_actual_tilt(rewards, reward_config):
    bases = [0., .001, .003, .005, .2]
    env = swing_env([[z, z, z+.02, z+.02]+[0.]*4 for z in bases],
                    [[1., 1., 0., 0.]+[0.]*4]*len(bases))
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    cost = term(env)/term.scale
    torch.testing.assert_close(cost, torch.tensor([0., 0., .25, 1., 1.], dtype=torch.float64))
    command = env.command_manager.get_term('motion')
    command.robot.data.body_link_quat_w[:] = torch.tensor([0., 1., 0., 0.])
    set_actual_clearance(env, rewards, [[0., 0.]]*env.num_envs)
    for sensor in env.scene.sensors.values():
        sensor.data.force_matrix_w.fill_(1000.)
    torch.testing.assert_close(term(env)/term.scale, cost)
    # A changed reference frame must select its own allowance, not a held phase.
    command.time_steps[:] = torch.tensor([4, 3, 2, 1, 0])
    torch.testing.assert_close(term(env)/term.scale, cost.flip(0))


def test_consistency_disabled_only_when_same_foot_reference_and_actual_both_clear(rewards, reward_config):
    ref = [(0., 0.), (.006, 0.), (0., 0.), (.006, .006),
           (.006, .006), (.006, .006), (.005, .006), (0., .006)]
    actual = [(0., 0.), (0., 0.), (.006, .006), (.006, 0.),
              (0., .006), (.006, .006), (.006, .006), (.006, 0.)]
    env = swing_env([[left]*4+[right]*4 for left, right in ref], [[1., 0., 0., 1.]*2]*len(ref))
    set_actual_clearance(env, rewards, actual)
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    # Neither; reference only; actual only; left lifted; right lifted; both;
    # reference left exactly 5 mm (still active); mismatched feet (both active).
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([2., 2., 2., 1., 1., 0., 1., 2.], dtype=torch.float64))
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Caps/left_consistency_disabled_percent'] == 25.
    assert logs['WBCForce/Caps/right_consistency_disabled_percent'] == 37.5


@pytest.mark.parametrize('threshold', [.005, .01])
def test_actual_lift_gate_uses_lowest_corner_and_reenables_after_landing(rewards, reward_config, threshold):
    env = swing_env([[.02]*4+[0.]*4], [[1., 0., 0., 1.]+[0.]*4])
    params = dict(reward_config.foot_cap_consistency.params, lift_clearance=threshold)
    term = rewards.FootCapConsistencyPenalty(NS(params=params, weight=-.05), env)
    data = env.command_manager.get_term('motion').robot.data
    # Tilt the actual foot so its origin is high even with one edge below 5 mm.
    angle = torch.tensor(.3, dtype=torch.float64)
    data.body_link_quat_w[:, 2] = torch.tensor([torch.cos(angle/2), 0., torch.sin(angle/2), 0.])
    data.body_pos_w = torch.full_like(data.body_link_pos_w, 100.)  # Must use link pose.
    for height, expected in [(threshold-1e-6, 1.), (threshold+1e-6, 0.), (0., 1.)]:
        set_actual_clearance(env, rewards, [[height, 0.]])
        assert data.body_link_pos_w[0, 2, 2] > threshold
        assert (term(env)/term.scale).item() == pytest.approx(expected)
    # Geometry alone disables this consistency term, even if a force sample is
    # positive. Measured swing force is handled by its own separate reward.
    set_actual_clearance(env, rewards, [[threshold+1e-6, 0.]])
    env.scene.sensors['left_foot_ground_contact'].data.force_matrix_w.fill_(500.)
    assert term(env).item() == 0.


def test_one_low_reference_corner_keeps_consistency_active(rewards, reward_config):
    env = swing_env([[.02, .02, .02, .004999]+[0.]*4], [[1., 0., 0., 1.]+[0.]*4])
    set_actual_clearance(env, rewards, [[.02, .02]])
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    assert (term(env)/term.scale).item() > .99
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Caps/left_consistency_disabled_percent'] == 0.


def test_lift_gate_removes_only_reference_padding_and_respects_environment_origins(rewards, reward_config, tmp_path):
    from whole_body_tracking.utils.wbc_contact_mapping import encode_force_values
    env = make_env(frames=2, steps=(0, 1))
    command = env.command_manager.get_term('motion')
    env.action_manager.get_term('wbc_force').cfg.controller.ground_height = .2
    command.motion._body_pos_w[..., 2] += .2
    command.motion._body_pos_w[1, 2, 2] += .006
    load_with_floor_padding(env, tmp_path, [1, 1], [.003, .009])
    env.action_manager.action = encode_force_values(torch.tensor([[1., 0., 0., 1.]+[0.]*4]*2))
    set_actual_clearance(env, rewards, [[.006, 0.]]*2)
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([1., 0.]))


@pytest.mark.parametrize('axis', [1, 2])  # WXYZ quaternion X=roll, Y=pitch.
@pytest.mark.parametrize('angle', [-.3, .3])
def test_real_reference_rotation_and_per_clip_floor_padding_drive_allowance(
        rewards, reward_config, tmp_path, axis, angle):
    from whole_body_tracking.utils.wbc_contact_mapping import encode_force_values
    env = make_env(frames=2, steps=(0, 1))
    command = env.command_manager.get_term('motion')
    motion = command.motion
    q = torch.zeros(4, dtype=torch.float64)
    q[0], q[axis] = torch.cos(torch.tensor(angle/2)), torch.sin(torch.tensor(angle/2))
    motion._body_quat_w[:, 2] = q
    rotation = rewards.rotation_xyzw(motion._body_quat_w[:, 2, [1, 2, 3, 0]])
    corners = rewards.sole_vertices(dtype=torch.float64)[0]@rotation.transpose(-1, -2)
    height = corners[..., 2]-corners[..., 2].amin(-1, keepdim=True)
    motion._body_pos_w[:, 2, 2] = -corners[..., 2].amin(-1)
    caps = torch.cat(((height < .001).double(), torch.zeros(2, 4)), -1)
    env.action_manager.action = encode_force_values(caps)
    load_with_floor_padding(env, tmp_path, [1, 1], [.003, .009])
    term = reward_config.foot_cap_consistency.func(reward_config.foot_cap_consistency, env)
    torch.testing.assert_close(term(env), torch.zeros(2, dtype=torch.float64), atol=1e-10, rtol=0.)
    env.action_manager.action = encode_force_values(torch.cat((1.-caps[:, :4], caps[:, 4:]), -1))
    torch.testing.assert_close(term(env)/term.scale, torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_cost_uses_each_clips_length_and_not_control_rate(rewards, reward_config, dt):
    env = swing_env([[0.]*8]*5, [[1., 0., 0., 1.]+[0.]*4]*5)
    env.step_dt = dt
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 2, 0, 2), torch.where(f < 2, 2, 3))
    cfg = reward_config.foot_cap_consistency
    term = cfg.func(cfg, env)
    per_step = term(env)*dt*cfg.weight
    torch.testing.assert_close(per_step, torch.tensor([-2.5, -2.5, -5/3, -5/3, -5/3], dtype=torch.float64),
                               atol=1e-6, rtol=1e-6)
    assert per_step[:2].sum().item() == pytest.approx(-5.)
    assert per_step[2:].sum().item() == pytest.approx(-5.)


@pytest.mark.parametrize('params', [
    {'tilt_height_scale': 0.}, {'tilt_height_scale': -.1},
    {'tilt_height_scale': float('nan')}, {'tilt_height_scale': float('inf')},
    {'lift_clearance': 0.}, {'lift_clearance': -.1},
    {'lift_clearance': float('nan')}, {'lift_clearance': float('inf')},
    {'clearance_start': -.001}, {'clearance_start': .005},
    {'clearance_full': float('inf')}, {'clearance_full': float('nan')},
])
def test_invalid_scales_fail_at_configuration(rewards, params):
    with pytest.raises(ValueError, match='Cap consistency'):
        rewards.FootCapConsistencyPenalty(NS(params=params, weight=-.05), make_env())


def test_legacy_two_cap_actions_are_not_interpreted_as_corners(rewards):
    env = make_env()
    env.action_manager.action = torch.zeros(env.num_envs, 2)
    with pytest.raises(ValueError, match='four sole corners'):
        rewards.FootCapConsistencyPenalty(NS(params={}, weight=-.05), env)

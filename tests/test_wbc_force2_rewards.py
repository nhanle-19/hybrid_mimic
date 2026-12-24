"""FORCE2 reference support and tracking rewards, without Isaac Sim."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from test_wbc_force_rewards import rewards as force_rewards


SOURCE = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'


@pytest.fixture
def rewards(force_rewards):
    # Reuse only the simulator stubs; load FORCE2's independent reward module.
    spec = importlib.util.spec_from_file_location('force2_rewards_test',
        SOURCE/'tasks/tracking/config/t1_wbc_force2/reward_terms.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_env(frames=10, dt=.02, steps=(0, 0)):
    dtype = torch.float64
    count = len(steps)
    # Simulator ordering deliberately differs from the dynamics model ordering.
    names = ['right_foot_link', 'Trunk', 'left_foot_link']
    position = torch.tensor([[.3, -.1, .03], [.1, .2, .6], [.2, .1, .03]], dtype=dtype).repeat(frames, 1, 1)
    position[..., 0] += torch.arange(frames, dtype=dtype)[:, None]*.02
    quat = torch.zeros(frames, 3, 4, dtype=dtype)
    quat[..., 0] = 1.
    quat[:, 1, [0, 3]] = 2.**-.5  # Trunk yaw is 90 degrees.
    motion = NS(time_step_total=frames, _body_pos_w=position, _body_quat_w=quat,
                _body_lin_vel_w=torch.zeros_like(position), _body_ang_vel_w=torch.zeros_like(position))
    origins = torch.arange(count, dtype=dtype)[:, None]*torch.tensor([[10., -20., 3.]], dtype=dtype)
    current = torch.tensor(steps)
    link_pos = position[current]+origins[:, None]
    # Known rotated local COM offsets in simulator ordering.
    offsets = torch.tensor([[0., .03, 0.], [-.2, .1, 0.], [.05, 0., 0.]], dtype=dtype)
    data = NS(body_link_pos_w=link_pos.clone(), body_link_quat_w=quat[current].clone(),
              body_com_pos_w=link_pos+offsets, body_com_lin_vel_w=torch.zeros_like(link_pos),
              body_link_lin_vel_w=torch.zeros_like(link_pos),
              body_link_ang_vel_w=torch.zeros_like(link_pos))
    robot = NS(body_names=names, data=data)
    command = NS(time_steps=current, motion=motion, robot=robot)
    model = NS(body_names=['Trunk', 'left_foot_link', 'right_foot_link'],
               mass=torch.tensor([4., 1., 2.], dtype=dtype),
               com_local=torch.tensor([[.1, .2, 0.], [.05, 0., 0.], [0., .03, 0.]], dtype=dtype),
               inertia=torch.diag_embed(torch.tensor([[.1, .2, .3], [.02, .03, .04], [.03, .04, .05]], dtype=dtype)))
    action = NS(dynamics=model, cfg=NS(controller=NS(ground_height=0.)))
    sensors = {f'{side}_foot_ground_contact': NS(data=NS(force_matrix_w=torch.zeros(count, 1, 1, 3, dtype=dtype)))
               for side in ('left', 'right')}
    return NS(num_envs=count, device='cpu', step_dt=dt, cfg=NS(force_reward_rate=2.5),
              command_manager=NS(get_term=lambda _: command),
              action_manager=NS(get_term=lambda _: action, action=torch.zeros(count, 8)),
              scene=NS(env_origins=origins, sensors=sensors),
              termination_manager=NS(terminated=torch.zeros(count, dtype=torch.bool), active_terms=[]))


def term_cfg(scale=.05):
    return NS(params={'error_scale': scale}, weight=-.25)


def velocity_cfg(scale=.2):
    return NS(params={'velocity_error_scale': scale}, weight=-.08)


def swing_env(clearance, caps, action_dim=8):
    from whole_body_tracking.utils.wbc_contact_mapping import encode_force_values
    clearance = torch.as_tensor(clearance, dtype=torch.float64)
    env = make_env(frames=len(clearance), steps=tuple(range(len(clearance))))
    env._wbc_force_reference_clearance = (clearance, [2, 0], 0.)
    env.action_manager.action = encode_force_values(torch.as_tensor(caps, dtype=torch.float64))
    if action_dim == 10:
        env.action_manager.action = torch.cat((env.action_manager.action,
                                               torch.full((env.num_envs, 2), 100.)), -1)
    return env


def load_with_floor_padding(env, tmp_path, lengths, offsets):
    """Exercise NPZ loading through the same motion library as training."""
    from test_motion_library import library
    command = env.command_manager.get_term('motion')
    motion = command.motion
    start = 0
    for i, (length, offset) in enumerate(zip(lengths, offsets)):
        end = start+length
        fields = {key: getattr(motion, '_'+key)[start:end].numpy().copy() for key in
                  ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')}
        fields['body_pos_w'][..., 2] += offset
        np.savez(tmp_path/f'{i}.npz', fps=50., joint_pos=np.zeros((length, 2)),
                 joint_vel=np.zeros((length, 2)), joint_names=['a', 'b'],
                 body_names=command.robot.body_names, constant_floor_lift_m=offset, **fields)
        start = end
    command.motion = library.MotionLibrary(tmp_path)
    return command.motion


@pytest.mark.parametrize('action_dim', [8, 10])
def test_export_padding_is_removed_consistently_from_contact_rewards(rewards, reward_config, tmp_path, action_dim):
    env = make_env(frames=6, steps=tuple(range(6)))
    command = env.command_manager.get_term('motion')
    ground = .2
    env.action_manager.get_term('wbc_force').cfg.controller.ground_height = ground
    command.motion._body_pos_w[..., 2] += ground
    command.motion._body_pos_w[:, 2, 2] += torch.tensor([0., .003, .012]*2)
    motion = load_with_floor_padding(env, tmp_path, [3, 3], [.003, .006])
    poses = motion._body_pos_w.clone()
    env.action_manager.action = torch.full((6, action_dim), 40.)
    swing = rewards.SwingForcePenalty(reward_config.swing_force, env)
    false_zero = rewards.FalseZeroPenalty(reward_config.false_zero, env)
    velocity = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    # Identical stance/transition/lift phases in two clips must have the same
    # supervision despite different guards (including one exceeding 5 mm).
    torch.testing.assert_close(swing(env)/swing.scale, torch.tensor([0., 1.5, 4.]*2), atol=1e-5, rtol=1e-5)
    env.action_manager.action.fill_(-40.)
    torch.testing.assert_close(false_zero(env)/false_zero.scale, torch.tensor([8., 6., 4.]*2), atol=1e-5, rtol=1e-5)
    command.robot.data.body_link_lin_vel_w[:, 2, 0] = .2
    torch.testing.assert_close(velocity(env)/velocity.scale,
                               torch.tensor([.5, 1/3, 0.]*2, dtype=torch.float64), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(motion._body_pos_w, poses)
    assert rewards._reference_clearance(env)[2] == ground


@pytest.mark.parametrize('action_dim', [8, 10])
def test_swing_penalizes_remaining_support_and_rewards_the_last_exact_zero(rewards, reward_config, action_dim):
    caps = [[.08]*4+[0.]*4, [.08]+[0.]*7, [0.]*8, [1.]*8]
    env = swing_env([[.04]*8]*4, caps, action_dim)
    before = env.action_manager.action.clone()
    term = rewards.SwingForcePenalty(reward_config.swing_force, env)
    # Each full-swing corner costs .75*c + .25*(c>0). One remaining corner
    # still has an explicit cost; eight maximum caps retain the old bound 8.
    expected = torch.tensor([1.24, .31, 0., 8.], dtype=torch.float64)
    torch.testing.assert_close(term(env)/term.scale, expected)
    torch.testing.assert_close(env.action_manager.action, before)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Reward/swing_cap_points_per_step'] == pytest.approx(
        logs['WBCForce/Reward/swing_cap_capacity_points_per_step']
        + logs['WBCForce/Reward/swing_cap_nonzero_points_per_step'])


def test_swing_nonzero_incentive_is_full_strength_from_five_mm(rewards, reward_config):
    env = swing_env([[h]*8 for h in (0., .001, .003, .005, .0175, .03, .3)], [[.08]*8]*7)
    term = rewards.SwingForcePenalty(reward_config.swing_force, env)
    # Stance is free. At 3 mm, s=.5 and only the linear cost applies.
    # The fixed nonzero cost applies fully at 5 mm, regardless of greater height.
    expected = torch.tensor([0., 0., .24, 2.48, 2.48, 2.48, 2.48], dtype=torch.float64)
    torch.testing.assert_close(term(env)/term.scale, expected)
    env.action_manager.action[:2, :8] = 40.
    torch.testing.assert_close(term(env)[:2], torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize('action_dim', [8, 10])
def test_swing_fixed_cost_does_not_depend_on_actual_lift_height(rewards, reward_config, action_dim):
    env = swing_env([[h]*8 for h in (.02, .02, .02, .02, 0., .003)], [[.08]*8]*6, action_dim)
    reference = env._wbc_force_reference_clearance[0]
    ground = .4
    env._wbc_force_reference_clearance = (reference, [2, 0], ground)
    data = env.command_manager.get_term('motion').robot.data
    points = rewards.sole_vertices(dtype=torch.float64)
    actual = torch.tensor([0., .02, .025, .10, .10, .10], dtype=torch.float64)
    data.body_link_pos_w[:, [2, 0], 2] = (
        env.scene.env_origins[:, 2:3]+ground+actual[:, None]-points[:, 0, 2])
    data.body_pos_w = torch.full_like(data.body_link_pos_w, 100.)
    term = rewards.SwingForcePenalty(reward_config.swing_force, env)
    # Failed, on-target and excess lifts receive the same fixed incentive.
    # Reference stance stays free; transition has only the linear cost at s=.5.
    expected = torch.tensor([2.48, 2.48, 2.48, 2.48, 0., .24], dtype=torch.float64)
    torch.testing.assert_close(term(env)/term.scale, expected)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_swing_zero_dead_zone_is_reachable_and_positive_cap_cost_keeps_changing(rewards, reward_config, dtype):
    env = swing_env([[.006]*8]*6, [[0.]*8]*6)
    boundary = torch.logit(torch.tensor(.1, dtype=dtype)).item()
    env.action_manager.action = torch.full((6, 8), -3., dtype=dtype)
    env.action_manager.action[:, 0] = torch.tensor(
        [-4., -3., boundary-1e-4, boundary+1e-4, -1., 0.], dtype=dtype)
    term = rewards.SwingForcePenalty(reward_config.swing_force, env)
    cost = term(env)/term.scale
    assert (cost[:3] == 0).all()
    assert cost[3].item() == pytest.approx(.2500075, abs=1e-6)
    assert (cost[4:] > cost[3:-1]).all()


def test_swing_unloading_lead_in_has_no_nonzero_cost_or_cross_clip_leak(rewards, reward_config):
    env = swing_env([[h]*8 for h in (0., .04, 0., .04, .04, .04)], [[1.]*8]*6)
    env.command_manager.get_term('motion').motion.clip_slices = [(0, 3), (3, 6)]
    cfg = NS(params=dict(reward_config.swing_force.params, unload_lead_time=.04), weight=-.125)
    term = rewards.SwingForcePenalty(cfg, env)
    # Two-step lead-in at frame 0: .75 * (2/3) * eight caps = 4.
    # The full swing at frame 3 must not leak into the end of the first clip.
    torch.testing.assert_close(term(env)/term.scale,
                               torch.tensor([4., 8., 0., 8., 8., 8.], dtype=torch.float64))


def test_swing_uses_corner_geometry_for_partial_foot_contact(rewards, reward_config):
    env = make_env(steps=(0,))
    motion = env.command_manager.get_term('motion').motion
    angle = torch.tensor(.3, dtype=torch.float64)
    motion._body_quat_w[:, 2] = torch.tensor([torch.cos(angle/2), 0., torch.sin(angle/2), 0.])
    rotation = rewards.rotation_xyzw(motion._body_quat_w[:, 2, [1, 2, 3, 0]])
    offsets = rewards.sole_vertices(dtype=torch.float64)[0]@rotation.transpose(-1, -2)
    motion._body_pos_w[:, 2, 2] = -offsets[..., 2].amin(-1)
    env.action_manager.action.fill_(40.)
    term = rewards.SwingForcePenalty(reward_config.swing_force, env)
    # Only the two raised corners on the tilted left foot request swing.
    assert term.full_swing[0].sum() == 2
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([2.], dtype=torch.float64))


def test_swing_previous_squared_penalty_can_be_selected_for_comparison(rewards, reward_config):
    env = swing_env([[.04]*4+[0.]*4], [[.08]*4+[1.]*4])
    old_cfg = NS(params=dict(reward_config.swing_force.params, capacity_exponent=2., nonzero_fraction=0.), weight=-.125)
    old = rewards.SwingForcePenalty(old_cfg, env)
    enabled_cfg = NS(params=reward_config.swing_force.params, weight=-.25)
    new = rewards.SwingForcePenalty(enabled_cfg, env)
    torch.testing.assert_close(old(env)/old.scale, torch.tensor([.0256], dtype=torch.float64))
    # Costs relative to one credited frame, independent of the clip's duration.
    credit = env.cfg.force_reward_rate*env.step_dt
    torch.testing.assert_close(old(env)*env.step_dt*old.cfg.weight, torch.tensor([-.0032*credit], dtype=torch.float64))
    torch.testing.assert_close(new(env)*env.step_dt*new.cfg.weight, torch.tensor([-.31*credit], dtype=torch.float64))


@pytest.mark.parametrize('field,value', [('capacity_exponent', 0.), ('capacity_exponent', -.1),
    ('capacity_exponent', float('nan')), ('capacity_exponent', float('inf')),
    ('nonzero_fraction', -.01), ('nonzero_fraction', 1.01),
    ('nonzero_fraction', float('nan')), ('nonzero_fraction', float('inf'))])
def test_swing_rejects_invalid_shape_parameters(rewards, reward_config, field, value):
    cfg = NS(params=dict(reward_config.swing_force.params, **{field: value}), weight=-.125)
    with pytest.raises(ValueError, match=field):
        rewards.SwingForcePenalty(cfg, make_env())


@pytest.mark.parametrize('action_dim', [8, 10])
def test_corner_velocity_allows_reference_sliding_ignores_vertical_motion_and_caps(rewards, action_dim):
    env = make_env(steps=(0,))
    env.action_manager.action = torch.zeros(1, action_dim)
    command = env.command_manager.get_term('motion')
    command.motion._body_lin_vel_w[:, [0, 2], 0] = .3
    command.robot.data.body_link_lin_vel_w[:, [0, 2], 0] = .3
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    torch.testing.assert_close(term(env), torch.zeros(1, dtype=torch.float64))
    command.robot.data.body_link_lin_vel_w[:, :, 2] = 100.
    env.action_manager.action.fill_(-100.)
    torch.testing.assert_close(term(env), torch.zeros(1, dtype=torch.float64))
    # Stopping an intended slide is an error even when the corner is grounded.
    command.robot.data.body_link_lin_vel_w[:, [0, 2], 0] = 0.
    torch.testing.assert_close(term(env)/term.scale, torch.ones(1, dtype=torch.float64))
    env.action_manager.action.fill_(100.)
    torch.testing.assert_close(term(env)/term.scale, torch.ones(1, dtype=torch.float64))


def test_corner_velocity_averages_clipped_squared_xy_errors(rewards):
    env = make_env()
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    data = term.command.robot.data
    data.body_link_lin_vel_w[0, 2, 0] = .1
    data.body_link_lin_vel_w[0, 0, 1] = .2
    data.body_link_lin_vel_w[1, 2, 0] = 5.
    expected = torch.tensor([(.25+1)/2, .5], dtype=torch.float64)
    torch.testing.assert_close(term(env)/term.scale, expected)
    # Measured heights/contact do not erase reference-requested support.
    data.body_link_pos_w[..., 2] += 1.
    torch.testing.assert_close(term(env)/term.scale, expected)


def test_corner_velocity_includes_rotated_angular_lever_arm_for_actual_and_reference(rewards):
    env = make_env(steps=(0,))
    command = env.command_manager.get_term('motion')
    motion, data = command.motion, command.robot.data
    quat = torch.tensor([2.**-.5, 0., 0., 2.**-.5], dtype=torch.float64)
    motion._body_quat_w[:, [0, 2]] = quat
    data.body_link_quat_w[:, [0, 2]] = quat
    motion._body_ang_vel_w[:, [0, 2], 2] = .4
    data.body_link_ang_vel_w[:, [0, 2], 2] = .4
    data.body_com_lin_vel_w[:] = 999.  # Must use link-origin velocity instead.
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    torch.testing.assert_close(term(env), torch.zeros(1, dtype=torch.float64))
    # Delta omega along world X: after yaw 90deg, v_y=-delta*z and v_x=0.
    data.body_link_ang_vel_w[:, [0, 2], 0] += .2
    expected = (.2*.03/.2)**2
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([expected], dtype=torch.float64), atol=1e-9, rtol=1e-6)
    # Z rotation additionally depends on the actual XY corner lever arm.
    data.body_link_ang_vel_w[:, [0, 2], 0] = 0.
    data.body_link_ang_vel_w[:, [0, 2], 2] += .2
    points = rewards.sole_vertices(dtype=torch.float64)
    expected = (.2**2*points[..., :2].square().sum(-1)/.2**2).mean()
    torch.testing.assert_close(term(env)/term.scale, expected[None])


def test_corner_velocity_uses_per_corner_reference_weights_and_denominator_floor(rewards):
    import math
    env = make_env(steps=(0,))
    command = env.command_manager.get_term('motion')
    motion, data = command.motion, command.robot.data
    # Tilt the left foot: heel weight .15625 each; toes and right foot in swing.
    angle = -.05
    motion._body_quat_w[:, 2] = torch.tensor([math.cos(angle/2), 0., math.sin(angle/2), 0.])
    rotation = rewards.rotation_xyzw(motion._body_quat_w[0, 2][[1, 2, 3, 0]])
    points = rewards.sole_vertices(dtype=torch.float64)[0]@rotation.T
    motion._body_pos_w[:, 2, 2] = .004-points[:, 2].min()
    motion._body_pos_w[:, 0, 2] = .2
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    zero = rewards.FalseZeroPenalty(NS(params={}, weight=-.1), env)
    torch.testing.assert_close(term.contact_weight.flatten(1), zero.contact_weight)
    torch.testing.assert_close(term.contact_weight[0, 0], torch.tensor([.15625, .15625, 0., 0.], dtype=torch.float64), atol=1e-7, rtol=1e-6)
    data.body_link_lin_vel_w[:, 2, 0] = .1
    data.body_link_lin_vel_w[:, 0, 0] = 100.  # Ungrounded reference contributes zero.
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([.3125*.25], dtype=torch.float64), atol=1e-7, rtol=1e-6)


def test_corner_velocity_is_zero_and_finite_when_reference_has_no_support(rewards):
    env = make_env()
    command = env.command_manager.get_term('motion')
    command.motion._body_pos_w[:, [0, 2], 2] += 1.
    command.robot.data.body_link_lin_vel_w[:] = 100.
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    torch.testing.assert_close(term(env), torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize('frames,dt', [(10, .02), (100, .01)])
def test_corner_velocity_uses_fixed_rate_across_clip_lengths(rewards, frames, dt):
    env = make_env(frames=frames, dt=dt)
    term = rewards.GroundedCornerVelocityPenalty(velocity_cfg(), env)
    term.command.robot.data.body_link_lin_vel_w[..., 0] = .3
    torch.testing.assert_close(term(env)*dt*term.cfg.weight,
                               torch.full((2,), -.08*env.cfg.force_reward_rate*dt, dtype=torch.float64))
    term.command.time_steps[1] = frames//2
    term.command.motion.clip_bounds = lambda t: (torch.zeros_like(t), torch.where(t == 0, frames//2, frames))
    values = term(env)
    torch.testing.assert_close(values[0], values[1])


@pytest.mark.parametrize('scale', [0., -.1, float('nan'), float('inf')])
def test_corner_velocity_rejects_invalid_scale(rewards, scale):
    with pytest.raises(ValueError, match='velocity_error_scale'):
        rewards.GroundedCornerVelocityPenalty(velocity_cfg(scale), make_env())


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
def test_exact_tracking_at_current_frame_and_environment_origin_invariance(rewards, name):
    env = make_env(steps=(2, 7))
    # Frame zero differs in relative foot placement, not just global translation.
    env.command_manager.get_term('motion').motion._body_pos_w[0, 2, 2] += .01
    term = getattr(rewards, name)(term_cfg(), env)
    torch.testing.assert_close(term(env), torch.zeros(2, dtype=torch.float64), atol=1e-15, rtol=0)
    shift = torch.tensor([[3., 7., -2.], [-4., 1., .3]], dtype=torch.float64)
    data = term.command.robot.data
    env.scene.env_origins += shift
    data.body_link_pos_w += shift[:, None]
    data.body_com_pos_w += shift[:, None]
    data.body_link_quat_w *= -1  # Quaternion sign cannot alter geometry.
    torch.testing.assert_close(term(env), torch.zeros(2, dtype=torch.float64), atol=1e-15, rtol=0)
    term.command.time_steps.fill_(0)
    assert (term(env) > 0).all()  # Target follows the executed reference frame.


def test_sole_tracking_ignores_whole_body_translation_but_com_tracking_retains_it(rewards):
    env = make_env(steps=(2, 7))
    sole = rewards.SolePointTrackingPenalty(term_cfg(), env)
    com = rewards.COMTrackingPenalty(term_cfg(), env)
    data = sole.command.robot.data
    shift = torch.tensor([[.4, -.3, .2], [-.2, .5, -.1]], dtype=torch.float64)
    # Move the robot independently of the reference and environment origins.
    data.body_link_pos_w += shift[:, None]
    data.body_com_pos_w += shift[:, None]
    torch.testing.assert_close(sole(env), torch.zeros(2, dtype=torch.float64), atol=1e-15, rtol=0)
    assert (com(env) > 0).all()


def test_sole_tracking_centers_on_mass_weighted_com_from_current_simulator_state(rewards):
    env = make_env()
    term = rewards.SolePointTrackingPenalty(term_cfg(), env)
    data = term.command.robot.data
    # Leave the sole poses fixed; COM shifts depend on each body's mass.
    data.body_com_pos_w[0, 1, 0] += .07  # Trunk: 4/7 mass, COM shifts .04 m.
    data.body_com_pos_w[1, 2, 0] += .07  # Left foot: 1/7 mass, COM shifts .01 m.
    error = torch.tensor([.04, .01], dtype=torch.float64)
    expected = .5*error.square()/.05**2
    torch.testing.assert_close(term(env)/term.scale, expected)


def test_sole_tracking_averages_each_corner_cost_without_cap_or_contact_gating(rewards):
    env = make_env()
    term = rewards.SolePointTrackingPenalty(term_cfg(), env)
    data = term.command.robot.data
    data.body_link_pos_w[0, 2, 0] += .01  # Left only: four corner errors.
    data.body_link_pos_w[1, [0, 2], 0] += .01  # Both feet: eight corner errors.
    summed = torch.tensor([4., 8.], dtype=torch.float64)*.01**2
    expected = torch.tensor([.5, 1.], dtype=torch.float64)*(.5*.01**2/.05**2)
    torch.testing.assert_close(term(env)/term.scale, expected, atol=1e-9, rtol=1e-6)
    env.action_manager.action.fill_(-100.)
    torch.testing.assert_close(term(env)/term.scale, expected)
    env.action_manager.action.fill_(100.)
    torch.testing.assert_close(term(env)/term.scale, expected)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Tracking/sole_point_position_sum_squared_m2'] == pytest.approx(float(summed.mean()))
    assert logs['WBCForce/Tracking/sole_point_position_rmse_m'] == pytest.approx(float((summed/8).sqrt().mean()))


def test_sole_rotation_is_penalized_even_with_unchanged_link_origin(rewards):
    env = make_env(steps=(0,))
    term = rewards.SolePointTrackingPenalty(term_cfg(scale=.5), env)
    term.command.robot.data.body_link_quat_w[:, 2] = torch.tensor([0., 0., 0., 1.])  # Left yaw pi.
    points = rewards.sole_vertices(dtype=torch.float64)[0]
    corner_squared = 4*points[:, :2].square().sum(-1)
    expected = (.5*corner_squared/.5**2).sum()/8
    torch.testing.assert_close(term(env)/term.scale, expected[None])


def test_large_error_on_one_foot_preserves_the_other_foot_tracking_cost(rewards):
    env = make_env(steps=(0,))
    term = rewards.SolePointTrackingPenalty(term_cfg(), env)
    data = term.command.robot.data
    data.body_link_pos_w[:, 2, 0] += 10.  # Four left corners in the Huber linear tail.
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([99.75], dtype=torch.float64))
    data.body_link_pos_w[:, 0, 0] += .05
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([100.], dtype=torch.float64))


def test_com_uses_all_link_masses_local_offsets_and_current_simulator_state(rewards):
    env = make_env()
    term = rewards.COMTrackingPenalty(term_cfg(), env)
    # Initial COM has rotated Trunk offset (-.2, .1, 0), not the link origin.
    reference = (2*torch.tensor([.3, -.07, .03])+4*torch.tensor([-.1, .3, .6])+
                 torch.tensor([.25, .1, .03]))/7
    torch.testing.assert_close(term.reference_com[0], reference.double(), atol=2e-8, rtol=0)
    data = term.command.robot.data
    data.body_com_pos_w[0, 1, 0] += .07  # 4/7 mass: whole-body COM moves .04 m.
    data.body_com_pos_w[1, 2, 0] += .07  # 1/7 mass: whole-body COM moves .01 m.
    error = torch.tensor([.04, .01], dtype=torch.float64)
    torch.testing.assert_close(term(env)/term.scale, .5*error.square()/.05**2/3)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Tracking/com_position_error_m'] == pytest.approx(.025)


def test_com_penalizes_linear_and_angular_velocity_with_zero_position_error(rewards):
    env = make_env()
    term = rewards.COMTrackingPenalty(term_cfg(), env)
    data = term.command.robot.data
    data.body_com_lin_vel_w[0, :, 0] = .2  # Uniform translation, no rotation.
    center = (term.mass_weights[None, :, None]*data.body_com_pos_w).sum(1)
    offset = data.body_com_pos_w-center[:, None]
    omega = torch.tensor([0., 0., .5], dtype=torch.float64)
    data.body_link_ang_vel_w[1] = omega
    data.body_com_lin_vel_w[1] = torch.cross(omega.expand_as(offset[1]), offset[1], dim=-1)
    expected = -torch.expm1(torch.full((2,), -1., dtype=torch.float64))/3
    torch.testing.assert_close(term(env)/term.scale, expected)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Tracking/com_position_error_m'] == pytest.approx(0., abs=1e-14)
    assert logs['WBCForce/Tracking/com_linear_velocity_error_m_s'] == pytest.approx(.1)
    assert logs['WBCForce/Tracking/com_angular_velocity_error_rad_s'] == pytest.approx(.25)
    # At each component's scale, position costs 0.5 and velocities cost 1-exp(-1).
    data.body_link_ang_vel_w[0] = omega
    data.body_com_lin_vel_w[0] += torch.cross(omega.expand_as(offset[0]), offset[0], dim=-1)
    data.body_com_pos_w[0, :, 0] += .05
    expected_all = (.5-2*torch.expm1(torch.tensor(-1., dtype=torch.float64)))/3
    torch.testing.assert_close(term(env)[0]/term.scale, expected_all)


def test_large_com_position_error_does_not_mask_velocity_improvement(rewards):
    env = make_env(steps=(0,))
    term = rewards.COMTrackingPenalty(term_cfg(), env)
    data = term.command.robot.data
    data.body_com_pos_w[:, :, 0] += 10.
    torch.testing.assert_close(term(env)/term.scale, torch.tensor([199.5/3], dtype=torch.float64))
    data.body_com_lin_vel_w[:, :, 0] = .2
    expected = (199.5-torch.expm1(torch.tensor(-1., dtype=torch.float64)))/3
    torch.testing.assert_close(term(env)/term.scale, expected[None])


def test_reference_centroidal_velocity_recovers_rigid_motion_with_rotated_com_offsets(rewards):
    env = make_env(steps=(0,))
    command = env.command_manager.get_term('motion')
    motion, data = command.motion, command.robot.data
    weights = torch.tensor([2., 4., 1.], dtype=torch.float64)/7
    center = (weights[None, :, None]*data.body_com_pos_w).sum(1)[0]
    omega = torch.tensor([.1, -.2, .3], dtype=torch.float64)
    linear = torch.tensor([.2, -.1, .05], dtype=torch.float64)
    # Set an instantaneous rigid twist using NPZ link-origin velocities.
    motion._body_ang_vel_w[:] = omega
    motion._body_lin_vel_w[0] = linear+torch.cross(
        omega.expand_as(motion._body_pos_w[0]), motion._body_pos_w[0]-center, dim=-1)
    data.body_link_ang_vel_w[:] = omega
    data.body_com_lin_vel_w[:] = linear+torch.cross(
        omega.expand_as(data.body_com_pos_w), data.body_com_pos_w-center, dim=-1)
    term = rewards.COMTrackingPenalty(term_cfg(), env)
    torch.testing.assert_close(term.reference_velocity[0], linear)
    torch.testing.assert_close(term.reference_angular_velocity[0], omega)
    torch.testing.assert_close(term(env), torch.zeros(1, dtype=torch.float64), atol=1e-15, rtol=0)
    # Other frames can be unrelated; no numerical time differentiation is used.
    motion._body_lin_vel_w[1:] = 1000.
    motion._body_ang_vel_w[1:] = -1000.
    other = rewards.COMTrackingPenalty(term_cfg(), env)
    torch.testing.assert_close(other(env), term(env))
    assert not hasattr(other, 'reference_acceleration')


@pytest.mark.parametrize('field', ['velocity_error_scale', 'angular_velocity_error_scale'])
@pytest.mark.parametrize('scale', [0., -.1, float('nan'), float('inf')])
def test_com_rejects_invalid_velocity_scales(rewards, field, scale):
    cfg = term_cfg()
    cfg.params[field] = scale
    with pytest.raises(ValueError, match=field):
        rewards.COMTrackingPenalty(cfg, make_env())


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
@pytest.mark.parametrize('frames,dt', [(1, .02), (10, .02), (261, .02), (100, .01)])
def test_tracking_fixed_rate_preserves_weights_without_position_ceiling(rewards, name, frames, dt):
    env = make_env(frames=frames, dt=dt)
    term = getattr(rewards, name)(term_cfg(), env)
    data = term.command.robot.data
    # A COM displacement with fixed sole poses exercises both tracking terms.
    data.body_com_pos_w += torch.tensor([.03, .04, 0.], dtype=torch.float64)
    divisor = 1. if name == 'SolePointTrackingPenalty' else 3.
    expected = torch.tensor(-.25*.5/divisor*env.cfg.force_reward_rate*dt, dtype=torch.float64)
    torch.testing.assert_close(term(env)*dt*term.cfg.weight, expected.expand(2))
    data.body_com_pos_w += 100.
    data.body_com_lin_vel_w += 1000.
    data.body_link_ang_vel_w += 1000.
    env.termination_manager.terminated[:] = True
    position_cost = torch.tensor([100.03, 100.04, 100.], dtype=torch.float64).norm()/.05-.5
    velocity_cost = 0. if name == 'SolePointTrackingPenalty' else 2.
    expected_large = -.25*(position_cost+velocity_cost)/divisor*env.cfg.force_reward_rate*dt
    torch.testing.assert_close(term(env)*dt*term.cfg.weight, expected_large.expand(2))


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
def test_tracking_cost_is_equal_across_clips_in_a_motion_library(rewards, name):
    env = make_env(frames=15, steps=(0, 5))
    term = getattr(rewards, name)(term_cfg(), env)
    term.command.motion.clip_bounds = lambda frame: (torch.where(frame < 5, 0, 5), torch.where(frame < 5, 5, 10))
    data = term.command.robot.data
    data.body_com_pos_w += .01
    values = term(env)
    assert (values > 0).all()
    torch.testing.assert_close(values[0], values[1])


@pytest.mark.parametrize('name', ['SolePointTrackingPenalty', 'COMTrackingPenalty'])
@pytest.mark.parametrize('scale', [0., -.1, float('nan'), float('inf')])
def test_tracking_rejects_invalid_error_scale(rewards, name, scale):
    with pytest.raises(ValueError, match='error_scale'):
        getattr(rewards, name)(term_cfg(scale), make_env())


@pytest.mark.parametrize('rate', [0., -1., float('nan'), float('inf')])
def test_running_reward_rate_must_be_finite_and_positive(rewards, rate):
    env = make_env()
    env.cfg.force_reward_rate = rate
    with pytest.raises(ValueError, match='force_reward_rate'):
        rewards.SolePointTrackingPenalty(term_cfg(), env)


@pytest.fixture
def reward_config(rewards):
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2/flat_env_cfg.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'WBCForceRewardsCfg')
    namespace = dict(vars(rewards), configclass=lambda cls: cls,
                     RewardTermCfg=lambda **kwargs: NS(**({'params': {}} | kwargs)))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<force2_rewards_cfg>', 'exec'), namespace)
    return namespace['WBCForceRewardsCfg']()


def test_force2_reward_configuration_replaces_joint_tracking(rewards, reward_config):
    config = reward_config
    assert not hasattr(config, 'joint_tracking') and not hasattr(rewards, 'JointTrackingPenalty')
    assert config.sole_point_tracking.func is rewards.SolePointTrackingPenalty
    assert config.com_tracking.func is rewards.COMTrackingPenalty
    assert config.sole_point_tracking.weight == -.4
    assert config.sole_point_tracking.params == {'error_scale': .05}
    assert config.com_tracking.weight == -.25
    assert config.com_tracking.params == {
        'error_scale': .05, 'velocity_error_scale': .2, 'angular_velocity_error_scale': .5,
        'position_weight': .5}
    assert config.motion_completion.weight == 1.
    assert config.motion_completion.params == {'success_fraction': .9, 'lift_clearance': .005,
        'lift_force_max': 5., 'com_error_max': .05, 'sole_error_max': .05}
    assert config.swing_force.weight == -.1
    assert config.swing_contact_force.func is rewards.SwingContactForcePenalty
    assert config.swing_contact_force.weight == -.5
    assert config.swing_contact_force.params == {'swing_clearance': .005}
    assert config.swing_force.params == {'clearance_start': .001, 'clearance_full': .005,
        'unload_lead_time': 0., 'capacity_exponent': 1., 'nonzero_fraction': .25}
    assert config.action_change.weight == -.15
    assert config.foot_cap_consistency.func is rewards.FootCapConsistencyPenalty
    assert config.foot_cap_consistency.weight == -.02
    assert config.foot_cap_consistency.params == {
        'tilt_height_scale': .02, 'clearance_start': .001, 'clearance_full': .005,
        'lift_clearance': .005}
    assert config.false_zero.weight == -.1
    assert config.support_deficit.func is rewards.SupportDeficitPenalty
    assert config.support_deficit.weight == -.4
    assert config.support_deficit.params == {'contact_clearance': .001}
    assert config.failure_termination.func is rewards.FailureTerminationPenalty
    assert config.failure_termination.weight == -.05
    assert not hasattr(config, 'force_cap_gap') and not hasattr(rewards, 'ForceCapGapPenalty')
    assert not hasattr(config, 'force_excess')
    assert not hasattr(config, 'sole_point_velocity')
    assert config.grounded_corner_velocity.func is rewards.GroundedCornerVelocityPenalty
    assert config.grounded_corner_velocity.weight == -.1
    assert config.grounded_corner_velocity.params == {
        'velocity_error_scale': .2, 'clearance_start': .001, 'clearance_full': .005}
    assert config.tracking_gain_deviation.weight == 0.


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_failure_penalty_uses_full_selected_clip_not_suffix_or_library(rewards, reward_config, dt):
    env = make_env(frames=15, dt=dt, steps=(1, 4, 2, 5, 8, 14))
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda f: (torch.where(f < 5, 0, 5), torch.where(f < 5, 5, 10))
    # Continuing; completed short clip; failed short clip; failed long clip at
    # its start, middle and end. The final failure also has a timeout flag.
    env.termination_manager.terminated[:] = torch.tensor([False, False, True, True, True, True])
    env.termination_manager.time_outs = torch.tensor([False, True, False, False, False, True])
    cfg = reward_config.failure_termination
    term = cfg.func(cfg, env)
    expected = torch.tensor([0., 0., 5., 10., 10., 10.])*(-.05*env.cfg.force_reward_rate*dt)
    torch.testing.assert_close(term(env)*cfg.weight*dt, expected)
    logs = rewards._metrics(env).drain()
    assert logs['WBCForce/Reward/failure_termination_points_per_step'] == pytest.approx(expected.mean().item())
    # After reset, an earlier failure must not keep charging the new attempt.
    env.termination_manager.terminated.zero_()
    torch.testing.assert_close(term(env)*cfg.weight*dt, torch.zeros(6))


@pytest.mark.parametrize('dt', [.01, .02, .04])
@pytest.mark.parametrize('rate', [1., 2.5])
def test_failure_cost_is_five_percent_of_alive_budget_for_same_clip_durations(
        rewards, reward_config, dt, rate):
    # Resampling 2 s and 10 s clips at a different control rate must preserve
    # their event costs; only the number of credited control steps changes.
    short, long = round(2./dt), round(10./dt)
    env = make_env(frames=short+long, dt=dt, steps=(0, short))
    env.cfg.force_reward_rate = rate
    motion = env.command_manager.get_term('motion').motion
    motion.clip_bounds = lambda f: (torch.where(f < short, 0, short), torch.where(f < short, short, long))
    env.termination_manager.terminated.fill_(True)
    cfg = reward_config.failure_termination
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env)*cfg.weight*dt, torch.tensor([2., 10.])*(-.05*rate))


def test_single_front_kick_failure_cost_is_five_percent_of_its_alive_budget(rewards, reward_config):
    env = make_env(frames=115, steps=(0, 70, 114))
    env.termination_manager.terminated.fill_(True)
    cfg = reward_config.failure_termination
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env)*cfg.weight*env.step_dt, torch.full((3,), -.2875))


def test_active_grounded_velocity_cost_preserves_sliding_exempts_swing_and_is_bounded(rewards, reward_config):
    env = make_env(frames=2, steps=(0, 0, 0, 1))
    command = env.command_manager.get_term('motion')
    command.motion._body_lin_vel_w[:, [0, 2], 0] = .3
    command.motion._body_pos_w[1, [0, 2], 2] += .1
    data = command.robot.data
    data.body_link_lin_vel_w[:, [0, 2], 0] = torch.tensor([.3, 0., 100., 100.], dtype=torch.float64)[:, None]
    data.body_link_lin_vel_w[..., 2] = 100.
    cfg = reward_config.grounded_corner_velocity
    term = cfg.func(cfg, env)
    # Intended slide; stopped grounded feet; large grounded error; full swing.
    torch.testing.assert_close(term(env, **cfg.params)*cfg.weight*env.step_dt,
                               torch.tensor([0., -.005, -.005, 0.], dtype=torch.float64))


def test_force2_long_clip_reaches_its_boundary_without_fixed_timeout(rewards):
    tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2/flat_env_cfg.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'T1WBCForceEnvCfg')
    guards = {name: object() for name in ('anchor_pos', 'anchor_ori', 'qp_infeasible')}
    guards['anchor_pos'] = NS(params={'command_name': 'motion', 'threshold': .25})

    class BaseConfig:
        def __post_init__(self):
            self.episode_length_s = 10.
            self.terminations = NS(time_out=NS(func=lambda env: env.episode_length_buf >= 500), **guards)
            self.commands = NS(motion=NS())

    namespace = dict(T1WBCACCEnvCfg=BaseConfig, configclass=lambda cls: cls,
                     configure_wbc_force=lambda cfg: None, WBCForceTrainingMotion=object(),
                     ForceSamplingCfg=NS,
                     TerminationTermCfg=NS, reference_motion_complete=rewards.reference_motion_complete)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<force2_episode_cfg>', 'exec'), namespace)
    config = namespace['T1WBCForceEnvCfg']()
    config.__post_init__()
    assert config.terminations.time_out is None
    assert config.terminations.anchor_pos.params == {'command_name': 'motion', 'threshold': .25}
    assert all(getattr(config.terminations, name) is guard for name, guard in guards.items())
    # Mixed clips use their own boundaries, including a 13.22-second clip.
    # Its final frame must remain reachable beyond the inherited 500-step limit.
    env = make_env(frames=922, steps=(500, 761))
    command = env.command_manager.get_term('motion')
    command.motion.clip_bounds = lambda frame: (torch.where(frame < 661, 0, 661),
                                               torch.where(frame < 661, 661, 261))
    env.episode_length_buf = torch.tensor([501, 101])
    end = config.terminations.motion_complete
    assert end.func(env).tolist() == [False, False]
    command.time_steps[:] = torch.tensor([659, 921])
    assert end.func(env).tolist() == [False, True]
    command.time_steps[0] = 660
    assert end.func(env).tolist() == [True, True]
    assert end.time_out is True  # Successful clip boundaries retain PPO bootstrap semantics.

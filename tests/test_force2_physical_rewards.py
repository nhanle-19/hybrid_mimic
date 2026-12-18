"""Behavior rankings, linear tails, physical sensors, and episode isolation."""
import ast
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from test_wbc_force_rewards import rewards as force_stubs
from test_wbc_force2_rewards import make_env

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/whole_body_tracking/whole_body_tracking'
spec = importlib.util.spec_from_file_location('force2_physical_math_test', SOURCE/'utils/force2_physical_rewards.py')
maths = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = maths
spec.loader.exec_module(maths)


@pytest.fixture
def terms(force_stubs, monkeypatch):
    monkeypatch.setitem(sys.modules, 'whole_body_tracking.utils.force2_physical_rewards', maths)
    spec = importlib.util.spec_from_file_location('force2_physical_terms_test',
        SOURCE/'tasks/tracking/config/t1_wbc_force2_redesign/reward_terms.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def intent(height, velocity=None):
    height = torch.as_tensor(height, dtype=torch.float64).reshape(1, 1, 4)
    velocity = torch.zeros(1, 1, 4, 3, dtype=torch.float64) if velocity is None else velocity
    return maths.reference_intent(height, velocity, maths.PhysicalRewardCfg())


def test_huber_keeps_linear_tail_and_finite_gradients():
    x = torch.tensor([0., .5, 1., 2., 10., 100.], requires_grad=True)
    cost = maths.huber(x)
    cost.sum().backward()
    assert torch.allclose(cost, torch.tensor([0., .125, .5, 1.5, 9.5, 99.5]))
    assert torch.allclose(x.grad, torch.tensor([0., .5, 1., 1., 1., 1.]))


@pytest.mark.parametrize('field,value', [('height_scale', 0.), ('window_s', -1.),
    ('contact_fraction', 2.), ('airborne_height', .002), ('slide_speed_full', .01), ('com_scale', float('nan'))])
def test_invalid_config_rejected(field, value):
    with pytest.raises(ValueError):
        maths.PhysicalRewardCfg(**{field: value})


def test_tilt_correct_edge_beats_flat_wrong_edge_and_whole_foot_lift():
    cfg = maths.PhysicalRewardCfg()
    target = intent([0., 0., .04, .04])
    values = []
    for h in ([0., 0., .02, .02], [0., 0., 0., 0.], [.02, .02, 0., 0.], [.02]*4):
        values.append(maths.contact_cost(torch.tensor(h).reshape(1, 1, 4), target, torch.ones(1, 1), cfg).item())
    assert values[0] == pytest.approx(0., abs=1e-12)
    assert all(v > values[0] for v in values[1:])
    assert values[2] > values[1]


def test_lift_only_rewards_sufficient_clearance_not_extra_kick_height():
    cfg = maths.PhysicalRewardCfg()
    target = intent([.4]*4)
    costs = [maths.contact_cost(torch.full((1, 1, 4), h), target, torch.zeros(1, 1), cfg).item()
             for h in (-.02, 0., .01, .02, .4)]
    assert costs[0] > costs[1] > costs[2] > costs[3]
    assert costs[3:] == pytest.approx([0., 0.], abs=1e-12)
    loaded = maths.load_cost(torch.tensor([[.8]]), target, cfg)
    unloaded = maths.load_cost(torch.tensor([[.01]]), target, cfg)
    assert loaded > unloaded


def test_whole_foot_swing_cannot_get_clearance_credit_by_raising_other_corners():
    cfg = maths.PhysicalRewardCfg()
    target = intent([.4]*4)
    # Flat, raised heel, and diagonal tilt all retain a corner at floor height.
    heights = torch.tensor([[0., 0., 0., 0.], [0., 0., .04, .04],
                            [0., .04, .04, .08], [.01, .05, .05, .09],
                            [.02, .06, .06, .10]], dtype=torch.float64)[:, None]
    costs = maths.contact_cost(heights, target, torch.zeros(5, 1), cfg).flatten()
    assert costs[:3].tolist() == pytest.approx([1.5]*3)
    assert costs[2] > costs[3] > costs[4]
    assert costs[4].item() == pytest.approx(0.)


def test_whole_foot_swing_uses_lowest_reference_clearance_without_orientation_imitation():
    cfg = maths.PhysicalRewardCfg()
    target = intent([.01, .02, .02, .03])
    # The lowest reference corner is 10 mm high, so its 3 mm margin allows
    # 7 mm clearance, regardless of which actual corner is lowest.
    heights = torch.tensor([[.007]*4, [.007, .02, .02, .033],
                            [.033, .02, .02, .007], [.006]*4], dtype=torch.float64)[:, None]
    costs = maths.contact_cost(heights, target, torch.zeros(4, 1), cfg).flatten()
    assert costs[:3].tolist() == pytest.approx([0.]*3, abs=1e-12)
    assert costs[3].item() > 0.


@pytest.mark.parametrize('reference', [[0., 0., .04, .04], [.04, .04, 0., 0.]])
def test_intentional_toe_or_heel_contact_keeps_per_corner_clearance(reference):
    cfg = maths.PhysicalRewardCfg()
    target = intent(reference)
    correct = torch.tensor(reference, dtype=torch.float64).clamp_max(.02).reshape(1, 1, 4)
    flat = torch.zeros_like(correct)
    inverted = correct.flip(-1)
    heights = torch.cat([correct, flat, inverted])
    costs = maths.contact_cost(heights, target, torch.ones(3, 1), cfg).flatten()
    assert costs[0].item() == pytest.approx(0.)
    assert costs[2] > costs[1] > costs[0]


@pytest.mark.parametrize('boundary', [.003, .010])
def test_clearance_stays_continuous_at_contact_and_swing_boundaries(boundary):
    cfg = maths.PhysicalRewardCfg()
    reference = torch.tensor([boundary-1e-8, boundary, boundary+1e-8], dtype=torch.float64)
    reference = reference[:, None, None].expand(3, 1, 4)
    target = maths.reference_intent(reference, torch.zeros(3, 1, 4, 3), cfg)
    heights = torch.tensor([[[0., 0., .04, .04]]], dtype=torch.float64).expand(3, 1, 4)
    costs = maths.contact_cost(heights, target, torch.ones(3, 1), cfg).flatten()
    assert torch.isfinite(costs).all()
    assert (costs.diff().abs() < 1e-5).all()


def test_contact_hover_and_penetration_remain_distinguishable_far_outside_band():
    cfg = maths.PhysicalRewardCfg()
    target = intent([0.]*4)
    for sign in (-1, 1):
        x = torch.tensor([.04, .08, .12], dtype=torch.float64, requires_grad=True)
        heights = sign*x[:, None, None].expand(3, 1, 4)
        cost = maths.contact_cost(heights, target, torch.ones(3, 1), cfg).flatten()
        cost.sum().backward()
        assert torch.allclose(cost.diff(), torch.full((2,), 4., dtype=torch.float64))
        assert torch.allclose(x.grad, torch.full_like(x, 100.))


def test_light_measured_contact_beats_hover_without_prescribing_cap_values():
    cfg = maths.PhysicalRewardCfg()
    target = intent([0.]*4)
    geometry = torch.zeros(1, 1, 4)
    touch = maths.contact_cost(geometry, target, torch.ones(1, 1), cfg)
    hover = maths.contact_cost(geometry, target, torch.zeros(1, 1), cfg)
    assert touch.item() == 0. and hover.item() == cfg.contact_presence_cost


def test_sliding_tracking_beats_stationary_and_wrong_direction_without_xy_lock():
    cfg = maths.PhysicalRewardCfg()
    ref = torch.zeros(1, 1, 4, 3)
    ref[..., 0] = .2
    ground = torch.ones(1, 1, 4)
    angular = torch.zeros(1, 1, 3)
    costs = [maths.movement_cost(v, ref, angular, angular, ground, torch.tensor([[.1]]), cfg).item()
             for v in (ref, torch.zeros_like(ref), -ref)]
    assert costs[0] == 0. and costs[0] < costs[1] < costs[2]
    # High velocity errors still have a constant nonzero slope.
    x = torch.tensor([.5, 1., 2.], requires_grad=True)
    actual = torch.zeros(3, 1, 4, 3)
    actual[..., 0] = x[:, None, None]
    cost = maths.movement_cost(actual, ref, angular, angular, ground, torch.tensor([[.1]]), cfg)
    cost.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 20.))


def test_pivot_rotation_matters_even_with_stationary_contact_point():
    cfg = maths.PhysicalRewardCfg()
    velocity = torch.zeros(1, 1, 4, 3)
    ground = torch.tensor([[[1., 0., 0., 0.]]])
    actual = torch.zeros(1, 1, 3)
    reference = torch.tensor([[[0., 0., 4.]]])
    duration = torch.tensor([[.1]])
    good = maths.movement_cost(velocity, velocity, reference, reference, ground, duration, cfg)
    bad = maths.movement_cost(velocity, velocity, actual, reference, ground, duration, cfg)
    assert good.item() == 0. and bad.item() > 0.


def test_slow_slide_and_recorded_slow_pivot_do_not_fit_inside_deadbands():
    cfg = maths.PhysicalRewardCfg()
    velocity = torch.zeros(1, 1, 4, 3)
    reference = velocity.clone()
    reference[..., 0] = .007  # 10th percentile of the existing slide clip.
    angular = torch.zeros(1, 1, 3)
    ground = torch.ones(1, 1, 4)
    duration = torch.tensor([[.1]])
    assert maths.movement_cost(velocity, reference, angular, angular, ground, duration, cfg).item() > 0.
    reference_angular = angular.clone()
    reference_angular[..., 2] = math.radians(.441)/.1
    assert maths.movement_cost(velocity, velocity, angular, reference_angular, ground, duration, cfg).item() > 0.


def test_slide_load_preference_is_weak_and_support_unpenalized():
    cfg = maths.PhysicalRewardCfg()
    v = torch.zeros(1, 1, 4, 3, dtype=torch.float64)
    v[..., 0] = .1
    slide = intent([0.]*4, v)
    stance = intent([0.]*4)
    force = torch.tensor([[.5]])
    assert maths.load_cost(force, stance, cfg).item() == 0.
    assert maths.load_cost(force, slide, cfg).item() == pytest.approx(.035)
    for phase in (slide, intent([.1]*4)):
        f = torch.tensor([[1.], [5.], [10.]], requires_grad=True)
        maths.load_cost(f, phase, cfg).sum().backward()
        assert torch.all(f.grad > 0) and torch.allclose(f.grad, f.grad[:1].expand_as(f))


def test_balance_accepts_reference_lean_and_crouch_but_cost_has_linear_tails():
    cfg = maths.PhysicalRewardCfg()
    zero = torch.zeros(1)
    assert maths.balance_cost(zero, zero, zero, cfg).item() == 0.
    error = torch.tensor([.2, .5, 2.], requires_grad=True)
    maths.balance_cost(zero, zero, error, cfg).sum().backward()
    assert torch.allclose(error.grad, torch.full_like(error, 1./(.1*3)))


def test_window_reset_is_per_environment_and_keeps_reference_weights():
    window = maths.PhysicalWindow(5, 2, 'cpu', torch.float32)
    for _ in range(5):
        window.append(v=torch.tensor([[[9.]], [[2.]]]), w=torch.tensor([[1.], [1.]]))
    window.reset(torch.tensor([0]))
    window.append(v=torch.tensor([[[3.]], [[4.]]]), w=torch.tensor([[1.], [1.]]))
    assert window.mean('v', 'w').flatten().tolist() == pytest.approx([3., 2.4])
    assert window.duration(.02).tolist() == pytest.approx([.02, .1])
    window.reset(slice(None))
    window.append(v=torch.tensor([[[10.]], [[5.]]]), w=torch.zeros(2, 1))
    assert window.mean('v', 'w').eq(0).all()


def test_back_and_forth_jitter_cannot_hide_in_window_mean():
    cfg = maths.PhysicalRewardCfg()
    window = maths.PhysicalWindow(4, 1, 'cpu', torch.float32)
    ref = torch.zeros(1, 1, 4, 3)
    ref[..., 0] = .2
    ground = torch.ones(1, 1, 4)
    for delta in (-.2, .2, -.2, .2):
        actual = ref.clone()
        actual[..., 0] += delta
        window.append(actual=actual, ref=ref, ground=ground)
    assert torch.allclose(window.mean('actual', 'ground'), ref)
    bad = maths.roughness_cost(window.std('actual', 'ground'), window.std('ref', 'ground'), ground, cfg)
    good = maths.roughness_cost(window.std('ref', 'ground'), window.std('ref', 'ground'), ground, cfg)
    assert bad.item() > good.item() == 0.


def integration_env():
    env = make_env(frames=20)
    env.cfg.physical_reward = maths.PhysicalRewardCfg()
    env.cfg.decimation = 10
    env.common_step_counter = 1
    action = env.action_manager.get_term('wbc_force')
    action.dynamics.gravity = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    for side, sensor in env.scene.sensors.items():
        foot = side.split('_')[0]+'_foot_link'
        sensor.cfg = NS(history_length=10, update_period=0.)
        sensor.body_names = [foot]
        sensor.data.force_matrix_w_history = torch.zeros(2, 10, 1, 1, 3, dtype=torch.float64)
        sensor.data.force_matrix_w_history[..., 2] = 20.
    return env


def test_terms_share_one_physical_sample_and_ignore_actions(terms):
    env = integration_env()
    classes = [terms.ContactShapeReward, terms.GroundMovementReward, terms.PhysicalBalanceReward,
               terms.UnwantedLoadPenalty]
    instances = [cls(NS(params={}, weight=w), env) for cls, w in zip(classes, [3., 2., 1., -.5])]
    before = torch.stack([term(env) for term in instances])
    assert instances[0].state.window.valid.sum().item() == 2  # One sample per environment.
    env.action_manager.action.fill_(100.)
    assert torch.equal(before, torch.stack([term(env) for term in instances]))
    instances[0].reset(torch.tensor([0]))
    assert instances[0].state.window.valid.sum().item() == 1
    assert all(torch.isfinite(value).all() for value in before)


def test_compact_metrics_keep_reward_components_lift_and_solver_health(terms):
    env = integration_env()
    action = env.action_manager.get_term('wbc_force')
    action.qp_failed = torch.tensor([True, False])
    env.termination_manager.terminated[:] = action.qp_failed
    for cls, weight in ((terms.ContactShapeReward, 3.), (terms.GroundMovementReward, 2.),
                        (terms.PhysicalBalanceReward, 1.), (terms.UnwantedLoadPenalty, -1.),
                        (terms.PhysicalFailurePenalty, -2.)):
        cls(NS(params={}, weight=weight), env)(env)
    values = env._wbc_force_metrics.drain()
    assert values['WBCForce/Physical/qp_failures'] == 1.
    assert values['WBCForce/Physical/failure_reward_per_step'] == -1.
    for key in ('contact', 'movement', 'balance', 'load'):
        assert f'WBCForce/Physical/{key}_reward_per_step' in values
    assert 'WBCForce/Physical/left_swing_present_percent' in values
    assert not any('tilt_' in key or 'slide_' in key or 'sustained_' in key or '_cost' in key for key in values)
    assert 'lifted' not in env._force2_physical_state.window.data


def test_a_single_large_impact_does_not_count_as_sustained_contact(terms):
    env = integration_env()
    for sensor in env.scene.sensors.values():
        sensor.data.force_matrix_w_history[0].zero_()
        sensor.data.force_matrix_w_history[0, 0, 0, 0, 2] = 2000.
        sensor.data.force_matrix_w_history[1, :, 0, 0, 2] = 2.
    term = terms.ContactShapeReward(NS(params={}, weight=3.), env)
    scores = term(env)
    assert scores[1] > scores[0]
    assert term.state.window.mean('contact')[:, 0].tolist() == pytest.approx([.1, 1.])


def test_reference_clearance_observation_has_no_measured_state_input_and_respects_clip_window(terms):
    env = integration_env()
    command = env.command_manager.get_term('motion')
    command.time_steps[:] = torch.tensor([8, 18])
    command.motion.window_indices = lambda frames, offsets: torch.minimum(
        frames[:, None]+torch.tensor(offsets)[None], torch.tensor([[9], [19]]))
    # Load the two small observation functions without importing Isaac Sim.
    old_tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2/observations.py').read_text())
    new_tree = ast.parse((SOURCE/'tasks/tracking/config/t1_wbc_force2_redesign/observations.py').read_text())
    functions = [next(n for n in old_tree.body if isinstance(n, ast.FunctionDef) and n.name == '_reference_indices'),
                 next(n for n in new_tree.body if isinstance(n, ast.FunctionDef))]
    namespace = dict(torch=torch, reference_geometry=terms.reference_geometry)
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<clearance_observation>', 'exec'), namespace)
    observe = namespace['reference_clearance_window']
    reference = terms.reference_geometry(env)['height']
    reference[:, :, :] = torch.arange(20, dtype=reference.dtype)[:, None, None]*.001
    before = observe(env)
    assert before.shape == (2, 40)
    assert before[0].reshape(5, 8)[:, 0].tolist() == pytest.approx([.008, .009, .009, .009, .009])
    env.command_manager.get_term('motion').robot.data.body_link_pos_w += 10.
    assert torch.equal(before, observe(env))


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_failure_cost_exactly_two_and_completion_free(terms, dt):
    env = integration_env()
    env.step_dt = dt
    env.termination_manager.terminated[:] = torch.tensor([True, False])
    term = terms.PhysicalFailurePenalty(NS(weight=-2., params={}), env)
    assert (term(env)*dt*(-2.)).tolist() == pytest.approx([-2., 0.])


def test_reference_clearance_removes_each_clips_padding(terms):
    env = integration_env()
    motion = env.command_manager.get_term('motion').motion
    baseline = terms.reference_geometry(env)['height'].clone()
    del env._force2_physical_reference
    motion.clip_floor_lift_m = torch.tensor([.003, .009], dtype=torch.float64)
    motion.frame_clip_ids = torch.arange(20)//10
    motion._body_pos_w[..., 2] += motion.clip_floor_lift_m[motion.frame_clip_ids, None]
    assert torch.allclose(terms.reference_geometry(env)['height'], baseline, atol=1e-12)


def test_reference_phase_jump_clears_history(terms):
    env = integration_env()
    term = terms.ContactShapeReward(NS(params={}, weight=3.), env)
    term(env)
    command = env.command_manager.get_term('motion')
    command.time_steps[:] = torch.tensor([1, 8])
    env.common_step_counter += 1
    term(env)
    assert term.state.window.valid.sum(0).tolist() == [2, 1]


def test_no_cap_reward_or_old_success_gate_in_active_configuration():
    text = (SOURCE/'tasks/tracking/config/t1_wbc_force2_redesign/rewards_cfg.py').read_text()
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    names = [n.targets[0].id for n in cls.body if isinstance(n, ast.Assign)]
    assert names == ['contact_shape', 'ground_movement', 'balance', 'unwanted_load', 'failure']

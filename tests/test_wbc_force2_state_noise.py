"""Shared sensor timing and consistent noisy dynamics through the actual QP."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_acc_gpu import action_modules, threads, standing_state
from test_wbc_force2_gains import force2_action_module
from wbc_acc_torch_model import WBCACCTorchModel, rotation_xyzw, mv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def noisy_action(force2_action_module):
    module = force2_action_module
    model = WBCACCTorchModel()
    state = standing_state(model, 3)
    # Nonidentity orientation and distinct velocities expose frame mistakes.
    state['q'][:, 3:7] = torch.tensor([0., 0., .3, (1-.3**2)**.5], dtype=torch.float64)
    state['v'][:] = torch.linspace(-.1, .1, 29)
    state = model.state(state['q'], state['v'])
    rotation = rotation_xyzw(state['q'][:, 3:7])
    origins = torch.tensor([[10., -2., 0.], [0., 0., 0.], [-5., 3., 0.]], dtype=torch.float64)
    # Simulator and model order deliberately differ.
    data = NS(joint_pos=state['q'][:, 7:].flip(-1).clone(),
              joint_vel=state['v'][:, 6:].flip(-1).clone(),
              body_link_pos_w=(state['q'][:, :3]+origins)[:, None],
              body_link_quat_w=state['q'][:, [6, 3, 4, 5]][:, None].clone(),
              body_link_lin_vel_w=mv(rotation, state['v'][:, :3])[:, None],
              body_link_ang_vel_w=mv(rotation, state['v'][:, 3:6])[:, None],
              # A stale separate root cache must not contaminate actor/QP readings.
              root_link_vel_w=torch.full((3, 6), 100.),
              joint_effort_limits=torch.full((3, 23), 60.),
              joint_stiffness=torch.zeros(3, 23), joint_damping=torch.zeros(3, 23))
    asset = NS(joint_names=model.joint_names[::-1], body_names=['Trunk'], data=data,
               set_joint_effort_target=lambda x: None)
    scene = type('Scene', (dict,), {})(robot=asset)
    scene.env_origins = origins
    env = NS(num_envs=3, device='cpu', common_step_counter=0, scene=scene, physics_dt=.002,
             cfg=NS(decimation=10), extras={},
             command_manager=NS(get_term=lambda _: NS(time_steps=torch.arange(3))))
    cfg = module.WBCForceActionCfg()
    cfg.state_noise = copy.copy(cfg.state_noise)
    cfg.state_noise.enabled = True
    cfg.backend = 'osqp'
    cfg.controller.learned_posture_gains = False
    term = module.WBCForceAction(cfg, env)
    term.references = copy.deepcopy(state)
    term.validated = True
    return term, state


def test_shared_measurement_reused_and_refreshed_per_step_and_partial_reset(noisy_action):
    term, _ = noisy_action
    first = term.state_readings().clone()
    torch.testing.assert_close(term.state_readings(), first, atol=0, rtol=0)
    term._controller_state()
    torch.testing.assert_close(term.state_readings(), first, atol=0, rtol=0)
    term._env.common_step_counter += 1
    second = term.state_readings().clone()
    assert not torch.equal(first, second)
    term._asset.data.joint_pos[1] += .3
    term.reset(torch.tensor([1]))
    third = term.state_readings()
    torch.testing.assert_close(third[[0, 2]], second[[0, 2]], atol=0, rtol=0)
    assert (third[1, :23]-second[1, :23]).min() > .28


def test_estimated_dynamics_use_same_pose_velocity_and_world_frames_as_actor(noisy_action):
    term, clean = noisy_action
    reading = term.state_readings()
    state = term._controller_state()
    torch.testing.assert_close(state['q'][:, 7:], reading[:, :23].flip(-1))
    torch.testing.assert_close(state['q'][:, :3], reading[:, 46:49])
    torch.testing.assert_close(state['q'][:, [6, 3, 4, 5]], reading[:, 49:53])
    rotation = rotation_xyzw(state['q'][:, 3:7])
    torch.testing.assert_close(mv(rotation, state['v'][:, :3]), reading[:, 53:56])
    torch.testing.assert_close(mv(rotation, state['v'][:, 3:6]), reading[:, 56:59])
    torch.testing.assert_close(state['v'][:, 6:], reading[:, 23:46].flip(-1))
    expected = term.dynamics.state(state['q'], state['v'])
    for key in ('M', 'bias', 'Ag', 'Ag_bias', 'com', 'momentum'):
        torch.testing.assert_close(state[key], expected[key])
        assert not torch.equal(state[key], clean[key])
    for name in expected['frames']:
        torch.testing.assert_close(state['frames'][name]['J'], expected['frames'][name]['J'])
    assert (state['q'][:, 7:]-clean['q'][:, 7:]).abs().max() <= .005
    assert (state['q'][:, :3]-clean['q'][:, :3]).abs().max() <= .002


def test_qp_receives_noisy_state_but_startup_validation_receives_truth(noisy_action):
    term, clean = noisy_action
    term.validated = False
    term._states = lambda: clean
    validated = []
    def validate(states):
        torch.testing.assert_close(torch.tensor(states[0]['q']), clean['q'][0])
        validated.append(True)
        term.validated = True
    term._validate_simulator_model = validate
    seen = []
    original = term.solver.solve
    def solve(state, *args, **kwargs):
        seen.append(state)
        return original(state, *args, **kwargs)
    term.solver.solve = solve
    reading = term.state_readings().clone()
    term.process_actions(torch.zeros(3, 8))
    term.apply_actions()
    assert validated == [True] and len(seen) == 1
    assert not term.qp_failed.any()
    assert torch.isfinite(term._torques).all()
    assert term._torques.abs().max() <= 60.0001
    torch.testing.assert_close(seen[0]['q'][:, 7:], reading[:, :23].flip(-1))
    for _ in range(9):
        term.apply_actions()
    assert len(seen) == 1
    torch.testing.assert_close(term.state_readings(), reading, atol=0, rtol=0)


def test_disabling_noise_restores_exact_state_and_zero_noise_is_identity(noisy_action):
    term, clean = noisy_action
    for key in ('joint_position', 'joint_velocity', 'root_position', 'orientation',
                'linear_velocity', 'angular_velocity'):
        setattr(term.cfg.state_noise, key, 0.)
    estimate = term._controller_state()
    for key in ('q', 'v', 'com', 'momentum', 'M'):
        torch.testing.assert_close(estimate[key], clean[key], atol=1e-12, rtol=1e-12)
    term.cfg.state_noise.enabled = False
    term._states = lambda: clean
    assert term._controller_state() is clean


@pytest.mark.parametrize('step_logs', [False, True])
def test_support_request_uses_executed_qp_target_and_survives_without_diagnostics(noisy_action, step_logs):
    term, _ = noisy_action
    term.cfg.record_diagnostics = False
    term.cfg.log_step_diagnostics = step_logs
    term.failure_count.fill_(7)
    # A known upward external force reduces required ground support.
    term.has_external = True
    term.external[0, 0, 2] = 20.
    term.external[1, 0, 2] = -10.
    term.references['momentum'][:, 2] += torch.tensor([1., 0., -1.])
    recorded = []
    original = term.solver.solve
    def solve(state, *args, **kwargs):
        result = original(state, *args, **kwargs)
        recorded.append((state, result))
        return result
    term.solver.solve = solve
    term.process_actions(torch.zeros(3, 8))
    term.apply_actions()
    state, result = recorded[0]
    expected = (state['mass']*9.81+result['desired_rate'][:, 2]
                -torch.tensor([20., -10., 0.])).clamp_min(0.)
    torch.testing.assert_close(term.requested_support_force, expected)
    assert term.last_prediction is None
    assert ('contact_acceleration' in result) == step_logs
    expected_count = torch.full_like(term.failure_count, 7)
    if step_logs:
        expected_count += result['failed'].long()
    torch.testing.assert_close(term.failure_count, expected_count)
    # The request belongs to the executed interval, not a fresh post-step
    # estimate or the smaller achieved momentum rate.
    term._asset.data.joint_pos += .2
    for _ in range(9):
        term.apply_actions()
    assert len(recorded) == 1
    torch.testing.assert_close(term.requested_support_force, expected)
    term.reset(torch.tensor([1]))
    expected[1] = 0.
    torch.testing.assert_close(term.requested_support_force, expected)
    term.reset()
    assert not term.requested_support_force.any()


def test_downward_qp_request_cannot_demand_negative_ground_support(noisy_action):
    term, clean = noisy_action
    term.cfg.state_noise.enabled = False
    term._states = lambda: clean
    term.references['momentum'][:, 2] -= 100.
    term.process_actions(torch.zeros(3, 8))
    term.apply_actions()
    assert not term.requested_support_force.any()


def test_dr_uses_small_com_and_resets_with_existing_materials_and_pushes():
    path = ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/t1_wbc_force2/domain_randomization.py'
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and
             n.name in ('Force2RandomizationEventsCfg', 'configure_randomization')]
    namespace = dict(configclass=lambda cls: cls, EventTermCfg=NS, SceneEntityCfg=lambda name, **kw: NS(name=name, **kw),
        mdp=NS(randomize_rigid_body_material=object()), randomize_physics=object(),
        push_velocity=object(), start_wrench_pulse=object(), ASSET_DIR='assets',
        DelayedImplicitActuatorCfg=NS)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<dr_config>', 'exec'), namespace)
    cfg = NS(scene=NS(terrain=NS(), robot=NS(actuators={})),
        actions=NS(wbc_force=NS(state_noise=NS(enabled=False))), commands=NS(motion=NS()),
        observations=NS(policy=NS(actual_state=NS(noise=object()))))
    namespace['configure_randomization'](cfg)
    assert cfg.events.physics_material.params['static_friction_range'] == (.3, .99)
    assert cfg.events.model_parameters.params['trunk_com_range'] == (.01, .01, .01)
    assert cfg.commands.motion.pose_range == {'x': (-.01, .01), 'y': (-.01, .01), 'z': (-.002, .002),
                                             'roll': (-.02, .02), 'pitch': (-.02, .02), 'yaw': (-.04, .04)}
    assert cfg.commands.motion.velocity_range == {'x': (-.1, .1), 'y': (-.1, .1), 'z': (-.04, .04),
                                                 'roll': (-.1, .1), 'pitch': (-.1, .1), 'yaw': (-.15, .15)}
    assert cfg.commands.motion.joint_position_range == (-.02, .02)
    assert cfg.events.push_robot.interval_range_s == (4., 8.)
    assert cfg.events.push_robot.params['velocity_range'] == {'x': (-.1, .1), 'y': (-.1, .1), 'yaw': (-.1, .1)}
    assert cfg.events.external_wrench.params == {'force_range': (-5., 5.), 'torque_range': (-.5, .5), 'duration_s': .1}
    assert cfg.events.external_wrench.interval_range_s == (6., 10.)
    assert cfg.actions.wbc_force.state_noise.enabled
    assert cfg.observations.policy.actual_state.noise is None

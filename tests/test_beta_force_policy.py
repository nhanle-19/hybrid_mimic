"""Actual Beta PPO, latent-action scoring, zero release, resume and exports."""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import pytest
import torch
from torch.distributions import Beta, kl_divergence
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.runners import OnPolicyRunner

UTILS = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils'
sys.path.insert(0, str(UTILS))
from beta_actor_critic import BetaActorCritic
from beta_ppo import install_beta_ppo
from force_ppo import force_ppo_updater
from wbc_contact_mapping import decode_force_values, encode_force_values, decode_force_values_numpy


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def policy():
    return BetaActorCritic(3, 3, 8, actor_hidden_dims=[16], critic_hidden_dims=[16])


def make_ppo(**kwargs):
    options = dict(num_learning_epochs=2, num_mini_batches=2, learning_rate=.001)
    options.update(kwargs)
    ppo = PPO(policy(), **options)
    install_beta_ppo(ppo)
    ppo.init_storage('rl', 64, 4, [3], [3], [8])
    return ppo


def fill(ppo):
    with torch.inference_mode():
        for _ in range(ppo.storage.num_transitions_per_env):
            obs = torch.randn(ppo.storage.num_envs, 3)
            actions = ppo.act(obs, obs)
            # A simple task rewarding small decoded caps, including exact zero.
            rewards = -decode_force_values(actions, 'beta').mean(-1)
            ppo.process_env_step(rewards, torch.ones(len(obs)), {})
        ppo.compute_returns(obs)


def test_bounded_samples_and_true_beta_density_before_zero_decoding():
    torch.manual_seed(42)
    model = policy()
    obs = torch.randn(4096, 3)
    actions = model.act(obs)
    assert ((actions > 0.) & (actions < 1.)).all()
    assert not hasattr(model, 'std') and not hasattr(model, 'log_std')
    torch.testing.assert_close(model.action_mean, model.act_inference(obs))
    distribution = model.distribution
    expected = Beta(distribution.concentration1, distribution.concentration0)
    torch.testing.assert_close(model.get_actions_log_prob(actions), expected.log_prob(actions).sum(-1))
    torch.testing.assert_close(model.entropy, expected.entropy().sum(-1))
    assert (decode_force_values(actions, 'beta') == 0.).any()
    # Two actions can decode to the same zero cap, yet keep distinct likelihoods.
    zeros = actions.new_full((2, 8), .02)
    zeros[1] = .09
    model.update_distribution(torch.zeros(2, 3))
    assert decode_force_values(zeros, 'beta').count_nonzero() == 0
    assert model.get_actions_log_prob(zeros)[0] != model.get_actions_log_prob(zeros)[1]
    (-model.get_actions_log_prob(zeros).mean()).backward()
    gradient = model.actor[-1].bias.grad
    assert gradient[:8].abs().sum() > 0 and gradient[8:].abs().sum() > 0


def test_mapping_exact_zero_and_numpy_roundtrip():
    caps = torch.tensor([[0., .001, .05, .2, .5, .9, .999, 1.]], dtype=torch.float64)
    encoded = encode_force_values(caps, 'beta')
    torch.testing.assert_close(decode_force_values(encoded, 'beta'), caps)
    np.testing.assert_allclose(decode_force_values_numpy(encoded.numpy(), 'beta'), caps.numpy(), atol=1e-15)
    assert decode_force_values(torch.full((1, 8), .1), 'beta').count_nonzero() == 0
    assert (decode_force_values(torch.full((1, 8), .1001), 'beta') > 0).all()


def test_ppo_stores_concentrations_and_uses_exact_beta_kl():
    torch.manual_seed(10)
    ppo = make_ppo(learning_rate=0., num_learning_epochs=1, num_mini_batches=1)
    fill(ppo)
    storage = ppo.storage
    obs, actions = storage.observations.flatten(0, 1), storage.actions.flatten(0, 1)
    ppo.policy.update_distribution(obs)
    torch.testing.assert_close(storage.mu.flatten(0, 1), ppo.policy.distribution.concentration1)
    torch.testing.assert_close(storage.sigma.flatten(0, 1), ppo.policy.distribution.concentration0)
    torch.testing.assert_close(storage.actions_log_prob.flatten(), ppo.policy.get_actions_log_prob(actions))
    old = Beta(storage.mu.flatten(0, 1), storage.sigma.flatten(0, 1))
    with torch.no_grad():
        ppo.policy.actor[-1].bias[:8].add_(2.)
    ppo.policy.update_distribution(obs)
    expected = kl_divergence(old, ppo.policy.distribution).sum(-1).mean().item()
    loss = ppo.update()
    assert loss['beta_kl'] == pytest.approx(expected, abs=1e-6)
    assert expected > .1
    assert all(np.isfinite(list(loss.values())))


def test_ppo_learns_zero_caps_in_small_bandit():
    torch.manual_seed(42)
    ppo = make_ppo(learning_rate=.01, entropy_coef=.001, num_learning_epochs=2, num_mini_batches=1)
    ppo.init_storage('rl', 512, 1, [3], [3], [8])
    before = ppo.policy.act_inference(torch.zeros(1, 3)).detach()
    for _ in range(180):
        fill(ppo)
        losses = ppo.update()
    assert all(np.isfinite(list(losses.values())))
    obs = torch.zeros(8192, 3)
    mean = ppo.policy.act_inference(obs)
    assert (mean < before).all()
    assert decode_force_values(mean, 'beta').count_nonzero() == 0
    samples = ppo.policy.act(obs)
    assert (decode_force_values(samples, 'beta') == 0).float().mean() > .95


def test_resume_matches_uninterrupted_beta_update(tmp_path):
    from test_ppo_resume_learning_rate import runner_with_load, checkpoint
    torch.manual_seed(42)
    original = make_ppo(schedule='adaptive', desired_kl=.01, learning_rate=2.25e-5)
    fill(original)
    original.update()
    path = checkpoint(tmp_path, original)
    resumed = make_ppo(schedule='adaptive', desired_kl=.01)
    runner_with_load(resumed).load(str(path))
    fill(original)
    resumed.storage = copy.deepcopy(original.storage)
    torch.manual_seed(43)
    expected = original.update()
    torch.manual_seed(43)
    actual = resumed.update()
    assert actual == pytest.approx(expected, abs=1e-7)
    assert original.learning_rate == resumed.learning_rate
    for name, value in original.policy.state_dict().items():
        torch.testing.assert_close(resumed.policy.state_dict()[name], value, atol=1e-7, rtol=0)
    gaussian = ActorCritic(3, 3, 8, actor_hidden_dims=[16], critic_hidden_dims=[16])
    with pytest.raises(ValueError, match='Gaussian checkpoints'):
        resumed.policy.load_state_dict(gaussian.state_dict())


def test_jit_and_onnx_export_beta_mean_including_zero_cap(tmp_path):
    root = Path(importlib.util.find_spec('isaaclab_rl').submodule_search_locations[0])
    spec = importlib.util.spec_from_file_location('isaac_exporter_beta_test', root/'rsl_rl/exporter.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    model = policy()
    with torch.no_grad():
        model.actor[-1].bias[8:] = torch.linspace(1., 100., 8)
    exporter.export_policy_as_jit(model, None, str(tmp_path))
    exporter.export_policy_as_onnx(model, str(tmp_path))
    obs = torch.tensor([[1., -2., 3.]])
    expected = model.act_inference(obs).detach()
    torch.testing.assert_close(torch.jit.load(str(tmp_path/'policy.pt'))(obs), expected)
    graph = onnx.load(tmp_path/'policy.onnx')
    onnx.checker.check_model(graph)
    actual = ReferenceEvaluator(graph).run(None, {'obs': obs.numpy()})[0]
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6, rtol=1e-6)
    assert (decode_force_values_numpy(actual, 'beta') == 0).any()


def test_motion_runner_installs_beta_update_and_trains(monkeypatch):
    import rsl_rl.modules
    monkeypatch.setattr(rsl_rl.modules, 'BetaActorCritic', BetaActorCritic, raising=False)
    # Exercise production runner hooks and the installed upstream learning loop,
    # without importing Isaac Sim's export or task modules.
    path = UTILS/'my_on_policy_runner.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionOnPolicyRunner')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name in ('__init__', '_single_update', '_update_force_sampling')]
    namespace = dict(OnPolicyRunner=OnPolicyRunner, VecEnv=object, install_beta_ppo=install_beta_ppo,
                     force_ppo_updater=force_ppo_updater)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), namespace)

    class Env:
        num_envs, num_actions, device = 16, 8, 'cpu'
        cfg = NS(actions=NS(wbc_force=NS(controller=NS(action_mapping='beta', learned_posture_gains=False))))
        command_manager = NS(get_term=lambda _: NS())
        @property
        def unwrapped(self):
            return self
        def get_observations(self):
            return torch.randn(self.num_envs, 3), {'observations': {}}
        def step(self, actions):
            assert ((actions >= 0.) & (actions <= 1.)).all()
            obs, extras = self.get_observations()
            return obs, -decode_force_values(actions, 'beta').mean(-1), torch.ones(self.num_envs), extras

    cfg = dict(policy=dict(class_name='rsl_rl.modules.BetaActorCritic', actor_hidden_dims=[16], critic_hidden_dims=[16]),
               algorithm=dict(class_name='PPO', num_learning_epochs=1, num_mini_batches=2),
               num_steps_per_env=4, save_interval=500, empirical_normalization=True,
               force_mean_regularization=dict(coefficient=0.), logger='wandb', wandb_project='hybrid_mimic')
    runner = namespace['MotionOnPolicyRunner'](Env(), cfg, device='cpu')
    runner.disable_logs = True  # No filesystem or service logging in this unit test.
    before = runner.alg.policy.actor[-1].weight.detach().clone()
    runner.learn(2)
    assert not torch.equal(before, runner.alg.policy.actor[-1].weight)
    assert runner._local_update.__module__ == 'beta_ppo'


def distributed_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(42)
        reference = make_ppo(num_learning_epochs=1, num_mini_batches=1,
                             schedule='adaptive', desired_kl=.01)
        local = make_ppo(num_learning_epochs=1, num_mini_batches=1,
                         schedule='adaptive', desired_kl=.01)
        local.policy.load_state_dict(reference.policy.state_dict())
        reference.init_storage('rl', 128, 4, [3], [3], [8])
        fill(reference)
        for name in ('observations', 'privileged_observations', 'actions', 'rewards', 'dones',
                     'values', 'returns', 'advantages', 'actions_log_prob', 'mu', 'sigma'):
            tensor = getattr(reference.storage, name)
            if tensor is not None:
                getattr(local.storage, name).copy_(tensor[:, rank*64:(rank+1)*64])
        local.storage.step = reference.storage.step
        for ppo in (reference, local):
            with torch.no_grad():
                ppo.policy.actor[-1].bias[:8].add_(.2)
        local.is_multi_gpu, local.gpu_world_size, local.gpu_global_rank = True, 2, rank
        local_losses, reference_losses = local.update(), reference.update()
        assert local_losses['beta_kl'] == pytest.approx(reference_losses['beta_kl'], abs=1e-6)
        assert local.learning_rate == pytest.approx(reference.learning_rate)
        for name, value in reference.policy.state_dict().items():
            torch.testing.assert_close(local.policy.state_dict()[name], value, rtol=1e-5, atol=2e-7)
    finally:
        dist.destroy_process_group()


def test_distributed_beta_update_matches_pooled_batch(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(distributed_worker, args=((tmp_path/'rendezvous').as_uri(),), nprocs=2, join=True)

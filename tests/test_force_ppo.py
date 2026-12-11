"""Exercise the real PPO update, auxiliary gradients, resume and DDP reduction."""
import copy
from datetime import timedelta
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.algorithms import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils'))
from fixed_std_actor_critic import FixedStdActorCritic
from force_ppo import ForceMeanRegularizationCfg, force_mean_penalty, force_ppo_updater, update_force_ppo


def make_ppo(actions=8, **kwargs):
    policy = FixedStdActorCritic(3, 3, actions, actor_hidden_dims=[8], critic_hidden_dims=[8])
    return PPO(policy, num_learning_epochs=2, num_mini_batches=2, **kwargs)


def fill(ppo, obs=None, only_regularization=False):
    obs = torch.randn(8, 3) if obs is None else obs
    ppo.init_storage('rl', len(obs), 4, [3], [3], [ppo.policy.std.numel()])
    with torch.inference_mode():
        for _ in range(4):
            actions = ppo.act(obs, obs)
            ppo.process_env_step(-actions.square().mean(-1), torch.zeros(len(obs)), {})
        ppo.compute_returns(obs)
        if only_regularization:
            ppo.storage.advantages.zero_()
            ppo.storage.returns.copy_(ppo.storage.values)


def test_penalty_is_zero_inside_band_and_excludes_gain_outputs():
    means = torch.tensor([[-9., -5., -2., 0., 2., 5., 7., 10., -50., 50.]], requires_grad=True)
    penalty = force_mean_penalty(means, 5.)
    penalty.backward()
    torch.testing.assert_close(means.grad, torch.tensor([[-1., 0., 0., 0., 0., 0., .5, 1.25, 0., 0.]]))
    assert penalty.item() == pytest.approx((16+4+25)/8)


@pytest.mark.parametrize('kwargs', [{'coefficient': -1.}, {'coefficient': float('nan')},
                                   {'limit': 0.}, {'limit': float('inf')}])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError): ForceMeanRegularizationCfg(**kwargs)


@pytest.mark.parametrize('clipped,normalize', [(True, False), (False, True)])
def test_zero_penalty_matches_upstream_ppo_numerically(clipped, normalize):
    torch.manual_seed(42)
    upstream = make_ppo(schedule='adaptive', desired_kl=.01, use_clipped_value_loss=clipped,
                        normalize_advantage_per_mini_batch=normalize)
    fill(upstream)
    modified = copy.deepcopy(upstream)
    torch.manual_seed(77)
    expected = upstream.update()
    torch.manual_seed(77)
    actual = update_force_ppo(modified, ForceMeanRegularizationCfg(coefficient=0.))
    for key in expected: assert actual[key] == pytest.approx(expected[key], abs=1e-7)
    for key, value in upstream.policy.state_dict().items():
        torch.testing.assert_close(modified.policy.state_dict()[key], value, rtol=0, atol=1e-7)
    assert modified.learning_rate == upstream.learning_rate


def test_real_update_pulls_only_excessive_force_means_and_resumes(tmp_path):
    torch.manual_seed(42)
    ppo = make_ppo(actions=10, learning_rate=.01)
    with torch.no_grad():
        for p in ppo.policy.actor.parameters(): p.zero_()
        ppo.policy.actor[-1].bias.copy_(torch.tensor([-10., 10., -3., 3., -5., 5., -8., 8., -20., 20.]))
    before = ppo.policy.actor[-1].bias.detach().clone()
    fill(ppo, torch.zeros(8, 3), only_regularization=True)
    losses = force_ppo_updater(ppo, {'coefficient': .001, 'limit': 5.})()
    after = ppo.policy.actor[-1].bias.detach()
    assert (after[[0,1,6,7]].abs() < before[[0,1,6,7]].abs()).all()
    torch.testing.assert_close(after[[2,3,4,5,8,9]], before[[2,3,4,5,8,9]], rtol=0, atol=0)
    assert losses['mean_regularization'] > 0
    torch.testing.assert_close(ppo.policy.std, torch.ones(10), rtol=0, atol=0)
    checkpoint = tmp_path/'resume.pt'
    torch.save({'policy': ppo.policy.state_dict(), 'optimizer': ppo.optimizer.state_dict()}, checkpoint)
    restored = make_ppo(actions=10)
    saved = torch.load(checkpoint, weights_only=True)
    restored.policy.load_state_dict(saved['policy'])
    restored.optimizer.load_state_dict(saved['optimizer'])
    obs = torch.randn(8, 3)
    torch.testing.assert_close(restored.policy.act_inference(obs), ppo.policy.act_inference(obs))
    fill(restored, only_regularization=True)
    assert force_ppo_updater(restored, {'coefficient': .001})()['mean_regularization'] > 0


def test_disabled_uses_upstream_and_unsupported_features_fail_explicitly():
    ppo = make_ppo()
    assert force_ppo_updater(ppo, {'coefficient': 0.}) == ppo.update
    ppo.symmetry = {}
    with pytest.raises(ValueError, match='without RND or symmetry'):
        force_ppo_updater(ppo, {})


def distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(42)
        ppo = make_ppo()
        ppo.num_learning_epochs = ppo.num_mini_batches = 1
        with torch.no_grad():
            ppo.policy.actor[-1].bias.fill_(8.)
        reference = copy.deepcopy(ppo)
        shards = [torch.ones(8, 3)*-2., torch.ones(8, 3)*3.]
        fill(ppo, shards[rank], only_regularization=True)
        fill(reference, torch.cat(shards), only_regularization=True)
        ppo.is_multi_gpu, ppo.gpu_world_size, ppo.gpu_global_rank = True, 2, rank
        update_force_ppo(ppo, ForceMeanRegularizationCfg())
        update_force_ppo(reference, ForceMeanRegularizationCfg())
        for key, value in reference.policy.state_dict().items():
            torch.testing.assert_close(ppo.policy.state_dict()[key], value, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


def test_distributed_auxiliary_gradient_matches_pooled_batch(tmp_path):
    mp.spawn(distributed_worker, args=((tmp_path/'rendezvous').as_uri(),), nprocs=2, join=True)

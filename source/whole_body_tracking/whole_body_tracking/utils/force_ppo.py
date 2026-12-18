# PPO update adapted from RSL-RL, Copyright (c) 2021-2025 ETH Zurich and NVIDIA.
# SPDX-License-Identifier: BSD-3-Clause
"""FORCE PPO with a soft cost on excessive force-cap means.

The Gaussian, action decoder, inference graph and checkpoints are unchanged.
The extra loss enters the same backward pass, distributed gradient reduction,
gradient clipping and Adam step as PPO. Only the first eight (force) outputs
are regularized; optional posture-gain outputs are excluded.
"""
from dataclasses import dataclass
from functools import partial
import math

import torch
from rsl_rl.algorithms import PPO


@dataclass
class ForceMeanRegularizationCfg:
    coefficient: float = .001
    limit: float = 5.

    def __post_init__(self):
        if not math.isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError('Mean regularization coefficient must be finite and nonnegative')
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError('Mean regularization limit must be finite and positive')


def force_mean_penalty(mean, limit):
    """Mean squared distance outside [-limit, limit], over force outputs only."""
    if mean.shape[-1] not in (8, 10):
        raise ValueError('FORCE mean regularization requires eight caps and optional two gains')
    return (mean[..., :8].abs()-limit).clamp_min(0.).square().mean()


def force_ppo_updater(ppo, config):
    cfg = ForceMeanRegularizationCfg(**config)
    if cfg.coefficient == 0:
        return ppo.update
    if not isinstance(ppo, PPO) or ppo.policy.is_recurrent or ppo.rnd is not None or ppo.symmetry is not None:
        raise ValueError('FORCE mean regularization supports feedforward PPO without RND or symmetry')
    return partial(update_force_ppo, ppo, cfg)


def update_force_ppo(ppo, cfg):
    """RSL-RL's feedforward PPO update with one additional differentiable loss.

    Keep zero-penalty numerical parity with upstream PPO covered by tests. RND,
    symmetry and recurrent policies must use their own supported update path.
    """
    totals = dict(value_function=0., surrogate=0., entropy=0., mean_regularization=0.,
                  force_mean_abs=0., force_mean_outside_limit_percent=0.)
    batches = ppo.storage.mini_batch_generator(ppo.num_mini_batches, ppo.num_learning_epochs)
    count = 0
    for (obs, critic_obs, actions, old_values, advantages, returns, old_log_prob,
         old_mean, old_std, hidden, masks, _) in batches:
        if ppo.normalize_advantage_per_mini_batch:
            with torch.no_grad():
                advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
        ppo.policy.act(obs, masks=masks, hidden_states=hidden[0])
        log_prob = ppo.policy.get_actions_log_prob(actions)
        values = ppo.policy.evaluate(critic_obs, masks=masks, hidden_states=hidden[1])
        mean, std, entropy = ppo.policy.action_mean, ppo.policy.action_std, ppo.policy.entropy
        if ppo.desired_kl is not None and ppo.schedule == 'adaptive':
            with torch.inference_mode():
                kl = (torch.log(std/old_std+1.e-5)
                      +(old_std.square()+(old_mean-mean).square())/(2.*std.square())-.5).sum(-1).mean()
                if ppo.is_multi_gpu:
                    torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                    kl /= ppo.gpu_world_size
                if ppo.gpu_global_rank == 0:
                    if kl > ppo.desired_kl*2.:
                        ppo.learning_rate = max(1.e-5, ppo.learning_rate/1.5)
                    elif 0. < kl < ppo.desired_kl/2.:
                        ppo.learning_rate = min(1.e-2, ppo.learning_rate*1.5)
                if ppo.is_multi_gpu:
                    rate = torch.tensor(ppo.learning_rate, device=ppo.device)
                    torch.distributed.broadcast(rate, src=0)
                    ppo.learning_rate = rate.item()
                for group in ppo.optimizer.param_groups:
                    group['lr'] = ppo.learning_rate
        ratio = torch.exp(log_prob-old_log_prob.squeeze())
        surrogate = torch.max(-advantages.squeeze()*ratio,
                              -advantages.squeeze()*ratio.clamp(1.-ppo.clip_param, 1.+ppo.clip_param)).mean()
        if ppo.use_clipped_value_loss:
            clipped = old_values+(values-old_values).clamp(-ppo.clip_param, ppo.clip_param)
            value_loss = torch.max((values-returns).square(), (clipped-returns).square()).mean()
        else:
            value_loss = (returns-values).square().mean()
        regularization = cfg.coefficient*force_mean_penalty(mean, cfg.limit)
        loss = surrogate+ppo.value_loss_coef*value_loss-ppo.entropy_coef*entropy.mean()+regularization
        ppo.optimizer.zero_grad()
        loss.backward()
        if ppo.is_multi_gpu:
            ppo.reduce_parameters()
        torch.nn.utils.clip_grad_norm_(ppo.policy.parameters(), ppo.max_grad_norm)
        ppo.optimizer.step()
        # Diagnostic reductions stay on device until the update ends. Double
        # accumulation preserves the previous Python-float summation precision.
        totals['value_function'] += value_loss.detach().double()
        totals['surrogate'] += surrogate.detach().double()
        totals['entropy'] += entropy.detach().mean().double()
        totals['mean_regularization'] += regularization.detach().double()
        totals['force_mean_abs'] += mean[..., :8].detach().abs().mean().double()
        totals['force_mean_outside_limit_percent'] += 100.*(mean[..., :8].detach().abs()>cfg.limit).float().mean().double()
        count += 1
    ppo.storage.clear()
    values = (torch.stack(list(totals.values()))/count).cpu().tolist()
    return dict(zip(totals, values))

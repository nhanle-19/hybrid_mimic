# PPO update adapted from RSL-RL, Copyright (c) 2021-2025 ETH Zurich and NVIDIA.
# SPDX-License-Identifier: BSD-3-Clause
"""RSL-RL PPO with Beta likelihoods, entropy and exact old-to-new Beta KL.

The unchanged RolloutStorage has two action-sized parameter slots. For this
update only, action_mean/action_sigma store alpha/beta, not Gaussian moments.
The policy's public action_mean/action_std remain the actual Beta moments.
"""
from types import MethodType

import torch
from torch.distributions import Beta, kl_divergence
from rsl_rl.algorithms import PPO


def install_beta_ppo(ppo):
    if getattr(ppo.policy, 'action_distribution', None) != 'beta':
        raise ValueError('Beta PPO requires a Beta actor')
    if not isinstance(ppo, PPO) or ppo.policy.is_recurrent or ppo.rnd is not None or ppo.symmetry is not None:
        raise ValueError('Beta PPO supports feedforward PPO without RND or symmetry')
    ppo.act = MethodType(_act, ppo)
    ppo.update = MethodType(_update, ppo)


def _act(self, obs, critic_obs):
    transition = self.transition
    transition.actions = self.policy.act(obs).detach()
    transition.values = self.policy.evaluate(critic_obs).detach()
    transition.actions_log_prob = self.policy.get_actions_log_prob(transition.actions).detach()
    transition.action_mean = self.policy.distribution.concentration1.detach()
    transition.action_sigma = self.policy.distribution.concentration0.detach()
    transition.observations, transition.privileged_observations = obs, critic_obs
    return transition.actions


def _update(self):
    totals = dict(value_function=0., surrogate=0., entropy=0., beta_kl=0.,
                  beta_concentration=0., beta_sample_std=0.)
    batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
    count = 0
    for (obs, critic_obs, actions, old_values, advantages, returns, old_log_prob,
         old_alpha, old_beta, hidden, masks, _) in batches:
        if self.normalize_advantage_per_mini_batch:
            with torch.no_grad():
                advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
        self.policy.update_distribution(obs)
        log_prob = self.policy.get_actions_log_prob(actions)
        values = self.policy.evaluate(critic_obs, masks=masks, hidden_states=hidden[1])
        entropy = self.policy.entropy
        with torch.no_grad():
            old_distribution = Beta(old_alpha, old_beta, validate_args=False)
            kl = kl_divergence(old_distribution, self.policy.distribution).sum(-1).mean()
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                kl /= self.gpu_world_size
            if self.desired_kl is not None and self.schedule == 'adaptive':
                if self.gpu_global_rank == 0:
                    if kl > self.desired_kl*2.:
                        self.learning_rate = max(1e-5, self.learning_rate/1.5)
                    elif 0. < kl < self.desired_kl/2.:
                        self.learning_rate = min(1e-2, self.learning_rate*1.5)
                if self.is_multi_gpu:
                    rate = torch.tensor(self.learning_rate, device=self.device)
                    torch.distributed.broadcast(rate, src=0)
                    self.learning_rate = rate.item()
                for group in self.optimizer.param_groups:
                    group['lr'] = self.learning_rate
        ratio = torch.exp(log_prob-old_log_prob.squeeze(-1))
        surrogate = torch.max(-advantages.squeeze(-1)*ratio,
            -advantages.squeeze(-1)*ratio.clamp(1.-self.clip_param, 1.+self.clip_param)).mean()
        if self.use_clipped_value_loss:
            clipped = old_values+(values-old_values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.max((values-returns).square(), (clipped-returns).square()).mean()
        else:
            value_loss = (returns-values).square().mean()
        loss = surrogate+self.value_loss_coef*value_loss-self.entropy_coef*entropy.mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        totals['value_function'] += value_loss.detach().double()
        totals['surrogate'] += surrogate.detach().double()
        totals['entropy'] += entropy.detach().mean().double()
        totals['beta_kl'] += kl.detach().double()
        distribution = self.policy.distribution
        totals['beta_concentration'] += (distribution.concentration1+distribution.concentration0).detach().mean().double()
        totals['beta_sample_std'] += distribution.stddev.detach().mean().double()
        count += 1
    self.storage.clear()
    values = (torch.stack(list(totals.values()))/count).cpu().tolist()
    return dict(zip(totals, values))

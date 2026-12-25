"""Hybrid MPO with sampled E-step, separate KL duals and n-step twin-Q evaluation.

This uses n-step TD instead of the Retrace evaluator in the original MPO paper.
The M-step fits both categorical patterns and continuous latent magnitudes.
"""
import math
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from .force_learning_core import (HybridCapPolicy, TwinQ, ReplayBuffer, NStepTransitions,
                                  average_gradients, frozen_copy, update_target)


class HybridMPO:
    def __init__(self, obs_dim, critic_dim, policy_cfg, cfg, device):
        self.cfg, self.device = cfg, device
        self.policy = HybridCapPolicy(obs_dim, **policy_cfg).to(device)
        self.q = TwinQ(critic_dim, cfg['critic_hidden_dims']).to(device)
        self.target_policy, self.target_q = frozen_copy(self.policy), frozen_copy(self.q)
        self.log_duals = nn.Parameter(torch.zeros(4, device=device))
        self.actor_optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg['learning_rate'])
        self.critic_optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg['critic_learning_rate'])
        self.dual_optimizer = torch.optim.Adam([self.log_duals], lr=cfg['dual_learning_rate'])
        self.replay = ReplayBuffer(cfg['replay_capacity'], cfg['replay_device'])
        self.returns = NStepTransitions(cfg['n_step'], cfg['gamma'])

    @torch.no_grad()
    def observe(self, *, state_is_owned=False, **transition):
        self.policy.actor.normalizer.update(transition['obs'][..., :-9])
        self.q.normalizer.update(transition['critic_obs'])
        # Keep target and online networks in the same observation coordinates.
        for target, source in ((self.target_policy.actor.normalizer, self.policy.actor.normalizer),
                               (self.target_q.normalizer, self.q.normalizer)):
            for old, new in zip(target.buffers(), source.buffers()):
                old.copy_(new)
        batch = self.returns.add(state_is_owned=state_is_owned, **transition)
        if batch is not None:
            self.replay.add(**batch)

    def update(self):
        cfg = self.cfg
        batch = self.replay.sample(cfg['batch_size'], self.device)
        with torch.no_grad():
            next_sample = self.target_policy.actor.sample(batch['next_obs'], samples=cfg['target_samples'], encode_actions=False)
            q1, q2 = self.target_q(batch['next_critic_obs'], next_sample['caps'])
            target = batch['reward']+batch['discount']*torch.minimum(q1, q2).mean(0)
        q1, q2 = self.q(batch['critic_obs'], batch['caps'])
        critic_loss = .5*((q1-target).square().mean()+(q2-target).square().mean())
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        average_gradients(self.q.parameters())
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
        self.critic_optimizer.step()

        with torch.no_grad():
            old_cat, old_normal = self.target_policy.actor.distributions(batch['obs'])
            sample = self.target_policy.actor.sample(batch['obs'], samples=cfg['action_samples'],
                                                    distributions=(old_cat, old_normal), encode_actions=False)
            q1, q2 = self.target_q(batch['critic_obs'], sample['caps'])
            values = torch.minimum(q1, q2)
        eta, alpha_cat, alpha_mean, alpha_std = self.log_duals.exp().unbind()
        # Subtracting a per-state constant improves stability without changing weights or dual gradients.
        centered = values-values.max(0, keepdim=True).values
        weights = torch.softmax(centered/eta.detach(), dim=0).detach()
        cat, normal = self.policy.actor.distributions(batch['obs'])
        fit = -(weights*(cat.log_prob(sample['mode'])+normal.log_prob(sample['latent']).sum(-1))).sum(0).mean()
        kl_cat = kl_divergence(old_cat, cat).mean()
        kl_mean = kl_divergence(old_normal, Normal(normal.loc, old_normal.scale, validate_args=False)).sum(-1).mean()
        kl_std = kl_divergence(old_normal, Normal(old_normal.loc, normal.scale, validate_args=False)).sum(-1).mean()
        actor_loss = fit+alpha_cat.detach()*kl_cat+alpha_mean.detach()*kl_mean+alpha_std.detach()*kl_std
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        average_gradients(self.policy.parameters())
        grad = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
        self.actor_optimizer.step()
        dual_loss = eta*(cfg['epsilon_e_step']+(torch.logsumexp(centered/eta, 0)-math.log(len(values))).mean())
        dual_loss += alpha_cat*(cfg['epsilon_categorical']-kl_cat.detach())
        dual_loss += alpha_mean*(cfg['epsilon_mean']-kl_mean.detach())
        dual_loss += alpha_std*(cfg['epsilon_std']-kl_std.detach())
        self.dual_optimizer.zero_grad()
        dual_loss.backward()
        average_gradients([self.log_duals])
        torch.nn.utils.clip_grad_norm_([self.log_duals], cfg['max_grad_norm'], error_if_nonfinite=True)
        self.dual_optimizer.step()
        with torch.no_grad():
            self.log_duals.clamp_(-12., 12.)
        update_target(self.target_policy, self.policy, cfg['target_tau'])
        update_target(self.target_q, self.q, cfg['target_tau'])
        return {name: value.detach() for name, value in dict(
            critic_loss=critic_loss, actor_loss=actor_loss, temperature=eta,
            kl_categorical=kl_cat, kl_mean=kl_mean, kl_std=kl_std,
            grad_norm=grad, target_q=target.mean(), sample_weight_max=weights.max(0).values.mean()).items()}

    def state_dict(self, replay=False):
        state = {name: getattr(self, name).state_dict() for name in
                 ('policy', 'q', 'target_policy', 'target_q', 'actor_optimizer', 'critic_optimizer', 'dual_optimizer')}
        state['log_duals'] = self.log_duals.detach().cpu()
        if replay:
            state['replay'] = self.replay.state_dict()
        return state

    def load_state_dict(self, state, optimizer=True):
        names = ['policy', 'q', 'target_policy', 'target_q']
        if optimizer:
            names += ['actor_optimizer', 'critic_optimizer', 'dual_optimizer']
        for name in names:
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_duals.copy_(state['log_duals'].to(self.device))
        if optimizer and 'replay' in state:
            self.replay.load_state_dict(state['replay'])
        self.returns.pending.clear()

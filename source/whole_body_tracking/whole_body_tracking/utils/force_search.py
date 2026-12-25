"""Sequence CEM teacher and supervised student; no manually labeled contact frames."""
import torch
from torch.nn import functional as F
from .force_learning_core import (HybridCapPolicy, ReplayBuffer, pattern_bits,
                                  caps_pattern, average_gradients)


class SequenceCEM:
    """Search pattern overrides and residual magnitudes around a frozen feedback policy.

    Category 256 here means use the student's current choice. It is internal to
    the search, distinct from the policy's repeat-previous-pattern action.
    Candidate zero is always the unchanged student; candidate one is incumbent.
    """
    def __init__(self, groups, candidates, knots, cfg, device):
        if candidates < 3 or not 1 <= cfg['elites'] < candidates:
            raise ValueError('Search requires at least 3 candidates and fewer elites than candidates')
        self.groups, self.candidates, self.knots, self.cfg = groups, candidates, knots, cfg
        prior = torch.full((257,), .1/253, device=device)
        prior[255], prior[15], prior[240], prior[256] = .15, .2, .2, .35
        self.probabilities = prior.expand(groups, knots, 257).clone()
        self.mean = torch.zeros(groups, knots, 8, device=device)
        self.std = torch.full_like(self.mean, cfg['initial_std'])
        self.best_return = torch.full((groups,), -torch.inf, device=device)
        self.best_modes = torch.full((groups, knots), 256, device=device, dtype=torch.long)
        self.best_residual = torch.zeros_like(self.mean)

    def sample(self):
        mode = torch.distributions.Categorical(probs=self.probabilities, validate_args=False).sample((self.candidates,)).transpose(0, 1)
        residual = self.mean[:, None]+self.std[:, None]*torch.randn(
            self.groups, self.candidates, self.knots, 8, device=self.mean.device)
        residual.clamp_(-4., 4.)
        mode[:, 0], residual[:, 0] = 256, 0.
        mode[:, 1], residual[:, 1] = self.best_modes, self.best_residual
        return mode, residual

    def update(self, mode, residual, returns):
        elite = returns.topk(self.cfg['elites'], dim=1).indices
        group = torch.arange(self.groups, device=returns.device)[:, None]
        chosen, offsets = mode[group, elite], residual[group, elite]
        probabilities = torch.zeros_like(self.probabilities)
        indices = chosen.transpose(1, 2)
        probabilities.scatter_add_(2, indices, torch.ones_like(indices, dtype=probabilities.dtype))
        probabilities /= len(elite[0])
        # Retain exploration after a round where every rollout fails early.
        probabilities = .98*probabilities+.02/257
        rate = self.cfg['cem_update_rate']
        self.probabilities.lerp_(probabilities, rate)
        self.mean.lerp_(offsets.mean(1), rate)
        self.std.lerp_(offsets.std(1, unbiased=False).clamp_min(self.cfg['min_std']), rate)
        index = elite[:, 0]
        group = group[:, 0]
        score = returns[group, index]
        improved = score > self.best_return
        self.best_modes[improved] = mode[group, index][improved]
        self.best_residual[improved] = residual[group, index][improved]
        self.best_return = torch.maximum(self.best_return, score)
        return index, improved


class SearchDistillation:
    def __init__(self, obs_dim, policy_cfg, cfg, device):
        self.cfg, self.device = cfg, device
        self.policy = HybridCapPolicy(obs_dim, **policy_cfg).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg['learning_rate'])
        self.replay = ReplayBuffer(cfg['replay_capacity'], cfg['replay_device'])

    def add_teacher(self, obs, pattern, latent):
        previous = caps_pattern(obs[..., -9:-1])
        mode = torch.where((previous == pattern) & (obs[..., -1] > .5), 256, pattern)
        self.replay.add(obs=obs, mode=mode, pattern=pattern, latent=latent)

    def update(self):
        batch = self.replay.sample(self.cfg['batch_size'], self.device)
        logits, mean = self.policy.actor.parameters_for_observation(batch['obs'])
        categorical = F.cross_entropy(logits, batch['mode'])
        active = pattern_bits(batch['pattern'])
        # Inactive magnitudes do not affect the simulator and have no teacher target.
        continuous = ((mean-batch['latent']).square()*active).sum()/active.sum().clamp_min(1.)
        loss = categorical+self.cfg['continuous_weight']*continuous
        self.optimizer.zero_grad()
        loss.backward()
        average_gradients(self.policy.parameters())
        grad = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg['max_grad_norm'], error_if_nonfinite=True)
        self.optimizer.step()
        return dict(distillation_loss=loss.detach(), pattern_loss=categorical.detach(),
                    magnitude_loss=continuous.detach(), grad_norm=grad.detach())

    def state_dict(self, replay=False):
        state = dict(policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict())
        if replay:
            state['replay'] = self.replay.state_dict()
        return state

    def load_state_dict(self, state, optimizer=True):
        self.policy.load_state_dict(state['policy'])
        if optimizer:
            self.optimizer.load_state_dict(state['optimizer'])
            if 'replay' in state:
                self.replay.load_state_dict(state['replay'])

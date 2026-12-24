"""Bounded FORCE policy; PPO scores the sampled Beta value before cap decoding.

Training requires install_beta_ppo() because upstream RSL-RL assumes a Gaussian
in its adaptive-KL calculation. Inference/export returns the Beta mean in (0,1).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Beta
from rsl_rl.modules import ActorCritic


class BetaActor(nn.Module):
    def __init__(self, network, num_actions, max_concentration):
        super().__init__()
        self.network = network
        self.num_actions = num_actions
        self.register_buffer('concentration_bounds', torch.tensor([1., max_concentration]))
        self.register_buffer('format_version', torch.tensor(1))

    def __getitem__(self, index):
        # Isaac's exporters inspect actor[0].in_features.
        return self.network[index]

    def concentrations(self, observations):
        raw = self.network(observations)
        # ONNX Softplus implementations may evaluate exp(raw) directly. Match
        # PyTorch's linear branch above 20 without overflowing either branch.
        positive = torch.where(raw > 20., raw, F.softplus(raw.clamp_max(20.)))
        parameters = (positive + self.concentration_bounds[0]).clamp_max(
            self.concentration_bounds[1])
        return parameters[..., :self.num_actions], parameters[..., self.num_actions:]

    def forward(self, observations):
        alpha, beta = self.concentrations(observations)
        return alpha / (alpha + beta)


class BetaActorCritic(ActorCritic):
    """Eight independent, state-conditioned Beta distributions with learned spread.

Concentrations above one avoid U-shaped distributions whose mean lies between
two modes. A finite zero interval in the controller still allows exact release.
The upper bound limits numerical concentration, not the sampled cap range.
"""
    action_distribution = 'beta'

    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 initial_concentration=1.1, max_concentration=1000., **kwargs):
        if num_actions != 8:
            raise ValueError('Beta FORCE requires eight corner actions and fixed posture gains')
        if not (math.isfinite(initial_concentration) and math.isfinite(max_concentration)
                and 1. < initial_concentration < max_concentration):
            raise ValueError('Require 1 < initial_concentration < max_concentration, both finite')
        super().__init__(num_actor_obs, num_critic_obs, 2*num_actions, **kwargs)
        # Gaussian noise parameters have no meaning for this actor.
        if hasattr(self, 'std'):
            del self.std
        if hasattr(self, 'log_std'):
            del self.log_std
        self.num_actions = num_actions
        with torch.no_grad():
            nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
            offset = initial_concentration-1.
            self.actor[-1].bias.fill_(offset+math.log(-math.expm1(-offset)))
        self.actor = BetaActor(self.actor, num_actions, max_concentration)

    def update_distribution(self, observations):
        alpha, beta = self.actor.concentrations(observations)
        self.distribution = Beta(alpha, beta, validate_args=False)

    def load_state_dict(self, state_dict, strict=True):
        version = state_dict.get('actor.format_version')
        if version is None or int(version) != 1:
            raise ValueError('Expected a FORCE v1 Beta checkpoint; Gaussian checkpoints require fresh training')
        return super().load_state_dict(state_dict, strict=strict)

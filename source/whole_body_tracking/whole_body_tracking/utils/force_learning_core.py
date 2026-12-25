"""Simulator-independent policies and replay for FORCE's learning methods.

The physical action remains eight bounded corner caps. A categorical decision
chooses one of the 256 zero/nonzero patterns, or repeats the previous pattern.
Continuous magnitudes are refreshed on every control step, including repeats.
"""
from collections import deque
import copy
import math

import torch
from torch import nn
from torch.distributions import Categorical, Normal


def distributed():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def average_gradients(parameters):
    if distributed():
        buckets = {}
        for parameter in parameters:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            buckets.setdefault((parameter.device, parameter.dtype), []).append(parameter.grad)
        for gradients in buckets.values():
            # One collective per device/dtype, instead of one per parameter.
            if len(gradients) == 1:
                packed = gradients[0]
            else:
                packed = torch.cat([grad.reshape(-1) for grad in gradients])
            torch.distributed.all_reduce(packed)
            packed.div_(torch.distributed.get_world_size())
            if len(gradients) > 1:
                offset = 0
                for grad in gradients:
                    grad.copy_(packed[offset:offset+grad.numel()].view_as(grad))
                    offset += grad.numel()


def mlp(inputs, hidden, outputs=None):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    if outputs is not None:
        layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Explicit, checkpointed normalization; forward never mutates statistics."""
    def __init__(self, size):
        super().__init__()
        self.register_buffer('mean', torch.zeros(size))
        self.register_buffer('var', torch.ones(size))
        self.register_buffer('count', torch.tensor(0., dtype=torch.float64))

    @torch.no_grad()
    def update(self, values):
        values = values.reshape(-1, self.mean.numel()).double()
        stats = torch.cat((values.sum(0), values.square().sum(0), values.new_tensor([len(values)])))
        if distributed():
            torch.distributed.all_reduce(stats)
        n = stats[-1]
        size = self.mean.numel()
        # Avoid a GPU-to-host scalar check at every observation update.
        mean = stats[:size]/n.clamp_min(1.)
        var = (stats[size:2*size]/n.clamp_min(1.)-mean.square()).clamp_min(0.)
        count = self.count+n
        total = count.clamp_min(1.)
        delta = mean-self.mean.double()
        merged_var = (self.var.double()*self.count+var*n+delta.square()*self.count*n/total)/total
        self.mean.copy_(self.mean.double()+delta*n/total)
        self.var.copy_(torch.where(n > 0, merged_var, self.var.double()))
        self.count.copy_(count)

    def forward(self, values):
        return ((values-self.mean)/torch.sqrt(self.var+1.e-4)).clamp(-10., 10.)


def pattern_bits(pattern):
    return ((pattern.long().unsqueeze(-1) >> torch.arange(8, device=pattern.device)) & 1).float()


def caps_pattern(caps):
    return ((caps > 0).long()*(2**torch.arange(8, device=caps.device))).sum(-1)


def caps_to_actions(caps):
    # OFF is encoded well inside the existing Beta decoder's zero interval.
    return torch.where(caps > 0, .1+.9*caps, torch.zeros_like(caps))


class HybridCapActor(nn.Module):
    """The final observation term MUST be raw previous caps (8) + validity (1)."""
    def __init__(self, obs_dim, hidden_dims=(256, 256), initial_std=.6,
                 repeat_probability=.7, initial_cap=.35, **unused):
        super().__init__()
        if obs_dim < 10 or not hidden_dims or initial_std <= 0:
            raise ValueError('Hybrid caps require observations, previous-cap memory and positive spread')
        if not 0 <= repeat_probability < 1 or not 0 < initial_cap < 1:
            raise ValueError('Invalid hybrid policy initialization')
        self.obs_dim = obs_dim
        self.register_buffer('pattern_table', pattern_bits(torch.arange(256)))
        self.normalizer = RunningNorm(obs_dim-9)
        self.network = mlp(obs_dim, hidden_dims)
        self.mode_head = nn.Linear(hidden_dims[-1], 257)
        self.mean_head = nn.Linear(hidden_dims[-1], 8)
        self.log_std = nn.Parameter(torch.full((8,), math.log(initial_std)))
        for head in (self.mode_head, self.mean_head):
            nn.init.orthogonal_(head.weight, .01)
        prior = torch.full((257,), .02/252)
        prior[255], prior[15], prior[240], prior[0] = .66, .15, .15, .02
        prior[:256] *= (1-repeat_probability)/prior[:256].sum()
        prior[256] = max(repeat_probability, 1.e-8)
        with torch.no_grad():
            self.mode_head.bias.copy_(prior.log())
            self.mean_head.bias.fill_(math.log(initial_cap/(1-initial_cap)))

    def __getitem__(self, index):
        # Isaac's exporter uses actor[0].in_features to build its input tensor.
        return self.network[index]

    def parameters_for_observation(self, obs):
        features = self.network(torch.cat((self.normalizer(obs[..., :-9]), obs[..., -9:]), -1))
        logits = self.mode_head(features)
        # Repeating an uninitialized action on reset must not remove all support.
        repeat = torch.where(obs[..., -1:] > .5, logits[..., 256:], logits.new_full(logits[..., 256:].shape, -1.e9))
        logits = torch.cat((logits[..., :256], repeat), -1)
        mean = self.mean_head(features)
        return logits, mean

    def distributions(self, obs):
        logits, mean = self.parameters_for_observation(obs)
        return (Categorical(logits=logits, validate_args=False),
                Normal(mean, self.log_std.clamp(-4., 1.).exp().expand_as(mean), validate_args=False))

    def resolve_pattern(self, obs, mode):
        repeated = caps_pattern(obs[..., -9:-1])
        return torch.where(mode == 256, repeated, mode)

    def decode(self, obs, mode, latent):
        pattern = self.resolve_pattern(obs, mode)
        caps = self.pattern_table[pattern]*torch.sigmoid(latent)
        return caps, pattern

    def sample(self, obs, samples=None, deterministic=False, distributions=None, encode_actions=True):
        if deterministic:
            # Deterministic inference needs neither distribution objects nor their normalization/validation.
            logits, latent = self.parameters_for_observation(obs)
            mode = logits.argmax(-1)
        else:
            categorical, continuous = distributions if distributions is not None else self.distributions(obs)
            shape = torch.Size() if samples is None else torch.Size([samples])
            mode, latent = categorical.sample(shape), continuous.sample(shape)
        caps, pattern = self.decode(obs, mode, latent)
        result = dict(mode=mode, latent=latent, caps=caps, pattern=pattern)
        if encode_actions:
            result['actions'] = caps_to_actions(caps)
        return result

    def forward(self, obs):
        return self.sample(obs, deterministic=True)['actions']


class HybridCapPolicy(nn.Module):
    is_recurrent = False
    action_distribution = 'hybrid_caps'

    def __init__(self, obs_dim, **config):
        super().__init__()
        self.actor = HybridCapActor(obs_dim, **config)

    def forward(self, obs):
        return self.actor(obs)


class ReplayBuffer:
    """Ring buffer, retaining whole transitions and actual n-step discounts."""
    def __init__(self, capacity, device='cpu'):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity, self.device = capacity, torch.device(device)
        self.data, self.position, self.size = {}, 0, 0

    def add(self, **batch):
        if len({len(value) for value in batch.values()}) != 1:
            raise ValueError('Replay transition fields differ in batch length')
        n = len(next(iter(batch.values())))
        if n >= self.capacity:
            batch = {key: value[-self.capacity:] for key, value in batch.items()}
            n = self.capacity
        if not self.data:
            self.data = {key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self.device)
                         for key, value in batch.items()}
        if self.data.keys() != batch.keys():
            raise ValueError('Replay transition schema changed')
        indices = (torch.arange(n, device=self.device)+self.position) % self.capacity
        for key, value in batch.items():
            self.data[key][indices] = value.detach().to(self.device)
        self.position = (self.position+n) % self.capacity
        self.size = min(self.capacity, self.size+n)

    def sample(self, batch_size, device):
        if not self.size:
            raise ValueError('Cannot sample empty replay')
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return {key: value[indices].to(device) for key, value in self.data.items()}

    def state_dict(self):
        return dict(capacity=self.capacity, position=self.position, size=self.size,
                    data={key: value[:self.size].cpu().clone() for key, value in self.data.items()})

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity:
            raise ValueError('Replay capacity differs from checkpoint')
        self.data = {key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self.device)
                     for key, value in state['data'].items()}
        for key, value in state['data'].items():
            self.data[key][:state['size']] = value.to(self.device)
        self.position, self.size = state['position'], state['size']


class NStepTransitions:
    """Never bootstrap through a failure or motion boundary into a reset state."""
    def __init__(self, steps, gamma):
        if steps < 1 or not 0 <= gamma <= 1:
            raise ValueError('Invalid n-step return configuration')
        self.steps, self.gamma, self.pending = steps, gamma, deque()

    def add(self, *, state_is_owned=False, **transition):
        # The runner already snapshots pre-step observations. Reuse those owned
        # tensors, but always copy the simulator's mutable reward/done buffers.
        # Only the newest next-state is needed when an n-step return matures.
        state_keys = ('obs', 'critic_obs', 'caps')
        self.pending.append({key: value.detach() if state_is_owned and key in state_keys else value.detach().clone()
                             for key, value in transition.items() if not key.startswith('next_')})
        if len(self.pending) < self.steps:
            return None
        first = self.pending[0]
        reward, discount = torch.zeros_like(first['reward']), torch.ones_like(first['reward'])
        for item in self.pending:
            reward += discount*item['reward']
            discount *= self.gamma*(~item['done']).to(discount)
        result = {key: first[key] for key in ('obs', 'critic_obs', 'caps')}
        result.update(reward=reward, discount=discount)
        for key in ('next_obs', 'next_critic_obs'):
            # Owned-state callers consume this transition immediately into replay.
            value = transition[key].detach()
            result[key] = value if state_is_owned else value.clone()
        self.pending.popleft()
        return result


class TwinQ(nn.Module):
    def __init__(self, obs_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.normalizer = RunningNorm(obs_dim)
        self.q1, self.q2 = mlp(obs_dim+8, hidden_dims, 1), mlp(obs_dim+8, hidden_dims, 1)

    def forward(self, obs, caps):
        obs = self.normalizer(obs).expand(*caps.shape[:-1], obs.shape[-1])
        inputs = torch.cat((obs, caps), -1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)


def frozen_copy(module):
    return copy.deepcopy(module).requires_grad_(False)


@torch.no_grad()
def update_target(target, source, tau):
    for old, new in zip(target.parameters(), source.parameters()):
        old.lerp_(new, tau)
    # Normalization is a coordinate transform, not a slowly learned parameter.
    for old, new in zip(target.buffers(), source.buffers()):
        old.copy_(new)

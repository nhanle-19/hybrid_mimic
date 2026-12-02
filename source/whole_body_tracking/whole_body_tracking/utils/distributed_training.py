"""Simulator-independent reductions for RSL-RL's distributed PPO runner."""

import hashlib

import torch
import torch.distributed as dist
from rsl_rl.modules import EmpiricalNormalization


@torch.no_grad()
def global_moments(x):
    """Return population mean, variance and count over every rank's batch axis."""
    values = x.double()
    local_var, local_mean = torch.var_mean(values, dim=0, correction=0, keepdim=True)
    count = x.shape[0]
    size = local_mean.numel()
    packed = torch.cat(((local_mean * count).flatten(),
                        ((local_var + local_mean.square()) * count).flatten(),
                        values.new_tensor([count])))
    dist.all_reduce(packed)
    total = packed[-1]
    mean = (packed[:size] / total).reshape(local_mean.shape)
    variance = ((packed[size:2*size] / total).reshape(local_mean.shape) - mean.square()).clamp_min_(0)
    return mean.to(x.dtype), variance.to(x.dtype), total.to(torch.long)


class DistributedEmpiricalNormalization(EmpiricalNormalization):
    """Use pooled observations while retaining ordinary checkpoint buffer names."""

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return
        mean, variance, count = global_moments(x)
        self.count += count
        rate = count / self.count
        delta = mean - self._mean
        self._mean += rate * delta
        self._var += rate * (variance - self._var + delta * (mean - self._mean))
        self._std = self._var.clamp_min(0).sqrt()


@torch.no_grad()
def normalize_global_advantages(advantages):
    """Match RSL-RL's sample standard deviation over the combined rollout."""
    mean, variance, count = global_moments(advantages.reshape(-1, 1))
    std = (variance * count / (count - 1).clamp_min(1)).sqrt()
    return (advantages - mean.squeeze()) / (std.squeeze() + 1e-8)


def state_fingerprint(modules):
    """Exact end-of-run check of model parameters and normalizer buffers."""
    digest = hashlib.sha256()
    finite = True
    for prefix, module in modules.items():
        for name, value in sorted(module.state_dict().items()):
            value = value.detach().cpu().contiguous()
            finite = finite and bool(torch.isfinite(value).all())
            digest.update(f'{prefix}.{name}:{value.dtype}:{tuple(value.shape)}'.encode())
            digest.update(value.numpy().tobytes())
    return {'sha256': digest.hexdigest(), 'finite': finite}

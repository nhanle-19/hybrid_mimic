"""Equal clip sampling for warmup, then selection proportional to clip length."""
from dataclasses import dataclass

import torch


@dataclass
class ForceSamplingCfg:
    enabled: bool = True
    length_weighted_after_iterations: int = 3000


def clip_sampling_probabilities(lengths, iteration, cfg):
    """Return clip selection probabilities and whether length weighting is active.

    Iteration is the number of completed PPO updates. Draws stay uniform below
    the configured threshold and use frame counts from that threshold onward.
    All library clips share the same frame rate,
    so this is exactly proportional to duration. Phase sampling is separate.
    """
    threshold = cfg.length_weighted_after_iterations
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError('length_weighted_after_iterations must be a nonnegative integer')
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError('Sampling iteration must be a nonnegative integer')
    lengths = torch.as_tensor(lengths, dtype=torch.float64)
    if lengths.ndim != 1 or not len(lengths) or not bool(torch.isfinite(lengths).all() & (lengths > 0).all()):
        raise ValueError('Clip lengths must be a nonempty vector of positive finite values')
    weighted = cfg.enabled and iteration >= threshold
    weights = lengths if weighted else torch.ones_like(lengths)
    return weights/weights.sum(), weighted

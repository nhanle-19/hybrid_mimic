"""FORCE contact phase timing and weighted statistics, without simulator imports."""
import math
import torch


def orientation_error_radians(actual, reference):
    """Shortest full 3D rotation angle between WXYZ quaternions, in [0, pi]."""
    # conjugate(reference) * actual. atan2 is stable near zero and pi, and
    # abs(w) makes opposite quaternion signs represent the same orientation.
    scalar = (reference*actual).sum(-1).abs()
    vector = (reference[..., :1]*actual[..., 1:]-actual[..., :1]*reference[..., 1:]
              -torch.cross(reference[..., 1:], actual[..., 1:], dim=-1))
    return 2.*torch.atan2(vector.norm(dim=-1), scalar)


def swing_weights(clearance, low=.001, high=.005):
    if not 0 <= low < high:
        raise ValueError('Invalid swing clearance thresholds')
    phase = ((clearance-low)/(high-low)).clamp(0., 1.)
    return phase.square()*(3.-2.*phase)


def unloading_weights(swing, lead_time, dt):
    """Ramp unloading before swing; never extend it past reference touchdown.

    A future swing weight is discounted linearly with its time ahead. The
    endpoint is held, never wrapped to the start of another motion.
    """
    if not math.isfinite(lead_time) or lead_time < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError('Unloading lead time must be nonnegative and dt positive')
    steps = int(round(lead_time/dt))
    result = swing.clone()
    frames = torch.arange(len(swing), device=swing.device)
    for offset in range(1, min(steps, len(swing)-1)+1):
        future = swing[(frames+offset).clamp_max(len(swing)-1)]
        result = torch.maximum(result, future*(1.-offset/(steps+1.)))
    return result


class ForceMetrics:
    """Accumulate numerators/denominators on device; drain once per PPO rollout.

    Conditional means omit missing data instead of reporting a false zero.
    Counts and episode weighting are independent of the number of resets in a
    simulator step. Episode state itself lives in MotionCompletionReward.
    """
    def __init__(self):
        self.sums = {}
        self.counts = {}
        self.totals = {}

    def mean(self, name, values, mask=None):
        values = values.detach().double()
        if mask is None:
            total, count = values.sum(), values.new_tensor(values.numel())
        else:
            mask = torch.broadcast_to(mask, values.shape)
            total = torch.where(mask, values, 0.).sum()
            count = mask.sum().to(values.dtype)
        if name not in self.sums:
            self.sums[name], self.counts[name] = total.clone(), count.clone()
        else:
            self.sums[name] += total
            self.counts[name] += count

    def count(self, name, values):
        value = values.detach().double().sum()
        if name not in self.totals:
            self.totals[name] = value.clone()
        else:
            self.totals[name] += value

    def drain(self, distributed=False, device=None):
        names = list(self.sums)
        totals = list(self.totals)
        if distributed:
            # A rank may have no finished episodes, or a different set of clips.
            # Reduce sums/counts, not the already-divided per-rank means.
            import torch.distributed as dist
            keys = [None] * dist.get_world_size()
            dist.all_gather_object(keys, (names, totals))
            names = sorted({name for means, _ in keys for name in means})
            totals = sorted({name for _, counts in keys for name in counts})
        if not names and not totals:
            return {}
        if distributed:
            zero = torch.zeros((), dtype=torch.float64, device=device)
            packed = torch.stack([self.sums.get(n, zero) for n in names]
                                 + [self.counts.get(n, zero) for n in names]
                                 + [self.totals.get(n, zero) for n in totals])
            dist.all_reduce(packed)
        else:
            packed = torch.stack([self.sums[n] for n in names] + [self.counts[n] for n in names]
                                 + [self.totals[n] for n in totals])
        packed = packed.cpu().tolist()
        size = len(names)
        result = {f'WBCForce/{n}': packed[i]/packed[size+i] for i, n in enumerate(names)
                  if packed[size+i] > 0}
        result.update({f'WBCForce/{n}': packed[2*size+i] for i, n in enumerate(totals)})
        self.sums.clear()
        self.counts.clear()
        self.totals.clear()
        return result

"""Clip selection for the original flat BeyondMimic motion command."""

import math
from collections.abc import Sequence

import torch

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand


class FlatMotionCommand(MotionCommand):
    """Keep baseline resets and tracking, adding balanced sampling for motion folders."""

    supports_motion_library = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if self.motion.num_clips > 1:
            self._configure_motion_library_sampling(env.step_dt)

    def _adaptive_sampling(self, env_ids):
        if self.motion.num_clips == 1:
            return super()._adaptive_sampling(env_ids)
        return self._adaptive_library_sampling(env_ids)

    def _advance_time_steps(self):
        if self.motion.num_clips == 1:
            return super()._advance_time_steps()
        starts, lengths = self.motion.clip_bounds(self.time_steps)
        next_frames = self.time_steps + 1
        ended = next_frames >= starts + lengths
        # Keep ended clips on their last valid frame until the inherited reset
        # samples their next clip. Failure-bin lookups must not enter a neighbor.
        self.time_steps.copy_(torch.minimum(next_frames, starts + lengths - 1))
        return torch.where(ended)[0]

    def _configure_motion_library_sampling(self, step_dt: float):
        counts = [int((end - start) * step_dt) + 1 for start, end in self.motion.clip_slices]
        self.clip_bin_slices = []
        frame_bins, bin_clips, local_bins, counts_per_bin = [], [], [], []
        offset = 0
        for clip, ((start, end), count) in enumerate(zip(self.motion.clip_slices, counts)):
            self.clip_bin_slices.append((offset, offset + count))
            frame_bins.append(torch.arange(end - start, device=self.device) * count // (end - start) + offset)
            bin_clips.extend([clip] * count)
            local_bins.extend(range(count))
            counts_per_bin.extend([count] * count)
            offset += count
        self.frame_bins = torch.cat(frame_bins)
        self.bin_clips = torch.tensor(bin_clips, device=self.device)
        self.local_bins = torch.tensor(local_bins, device=self.device)
        self.counts_per_bin = torch.tensor(counts_per_bin, device=self.device)
        self.clip_bin_starts = torch.tensor(
            [start for start, _ in self.clip_bin_slices], dtype=torch.long, device=self.device
        )
        self.bin_count = offset
        self.bin_failed_count = torch.zeros(offset, device=self.device)
        self._current_bin_failed = torch.zeros_like(self.bin_failed_count)
        print('[INFO] Equal-probability motion library: ' + ', '.join(
            f'{name} ({end - start} frames)'
            for name, (start, end) in zip(self.motion.clip_names, self.motion.clip_slices)
        ), flush=True)

    def _adaptive_library_sampling(self, env_ids: Sequence[int]):
        """Sample clips uniformly, then adapt the phase distribution inside each clip."""
        start_probability = self.cfg.start_from_beginning_probability
        if not 0. <= start_probability <= 1.:
            raise ValueError('start_from_beginning_probability must lie in [0, 1]')
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            fail_bins = self.frame_bins[self.time_steps[env_ids]][episode_failed]
            self._current_bin_failed += torch.bincount(fail_bins, minlength=self.bin_count)

        if self.cfg.adaptive_kernel_size == 1:
            # The flat task uses a one-bin kernel. Normalize all clips with two
            # scatter operations instead of launching a separate GPU reduction
            # for every clip on every reset.
            weights = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / self.counts_per_bin
            clip_totals = torch.zeros(self.motion.num_clips, device=self.device)
            clip_totals.scatter_add_(0, self.bin_clips, weights)
            sampling_probabilities = weights / clip_totals[self.bin_clips] / self.motion.num_clips
        else:
            pieces = []
            for start, end in self.clip_bin_slices:
                weights = self.bin_failed_count[start:end] + self.cfg.adaptive_uniform_ratio / (end - start)
                weights = torch.nn.functional.pad(
                    weights[None, None], (0, self.cfg.adaptive_kernel_size - 1), mode='replicate'
                )
                weights = torch.nn.functional.conv1d(weights, self.kernel[None, None]).flatten()
                pieces.append(weights / weights.sum() / self.motion.num_clips)
            sampling_probabilities = torch.cat(pieces)
        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)
        clips = self.bin_clips[sampled_bins]
        lengths = self.motion.clip_lengths[clips]
        starts = self.motion.clip_starts[clips]
        frames = (
            (self.local_bins[sampled_bins] + torch.rand(len(env_ids), device=self.device))
            / self.counts_per_bin[sampled_bins]
            * (lengths - 1)
        ).long()
        if start_probability > 0.:
            frames = torch.where(
                torch.rand(len(env_ids), device=self.device) < start_probability, 0, frames
            )
        self.time_steps[env_ids] = starts + frames

        sampling_probabilities *= 1. - start_probability
        sampling_probabilities[self.clip_bin_starts] += start_probability / self.motion.num_clips
        entropy = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        entropy /= math.log(self.bin_count)
        maximum, index = sampling_probabilities.max(0)
        self.metrics['sampling_entropy'][:] = entropy
        self.metrics['sampling_top1_prob'][:] = maximum
        self.metrics['sampling_top1_bin'][:] = index.float() / self.bin_count

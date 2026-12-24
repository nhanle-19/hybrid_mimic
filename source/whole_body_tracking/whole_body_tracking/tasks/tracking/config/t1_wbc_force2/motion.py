"""Warm up with equal clips, then favor long clips; preserve phase sampling."""
import math
import os
import torch
from ..t1_wbc_acc.motion import WBCACCTrainingMotion
from whole_body_tracking.utils.force_sampling import ForceSamplingCfg, clip_sampling_probabilities
from whole_body_tracking.utils.wbc_force_learning import ForceMetrics


class WBCForceTrainingMotion(WBCACCTrainingMotion):
    supports_motion_library = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._compact_logging = (hasattr(env.cfg, 'physical_reward')
                                 and not env.cfg.actions.wbc_force.record_diagnostics)
        action_cfg = getattr(getattr(env.cfg, 'actions', None), 'wbc_force', None)
        self._skip_legacy_metrics = action_cfg is not None and not (
            action_cfg.record_diagnostics or getattr(action_cfg, 'log_step_diagnostics', False))
        if self._skip_legacy_metrics:
            # FORCE publishes ForceMetrics instead. An empty dict also avoids
            # the parent's reset-time mean().item() synchronization per metric.
            self.metrics.clear()
        if self.motion.num_clips > 1:
            counts = [int((end-start)*env.step_dt)+1 for start, end in self.motion.clip_slices]
            self.clip_bin_slices = []
            frame_bins, bin_clips, local_bins, counts_per_bin = [], [], [], []
            offset = 0
            for clip, ((start, end), count) in enumerate(zip(self.motion.clip_slices, counts)):
                self.clip_bin_slices.append((offset, offset+count))
                frame_bins.append(torch.arange(end-start, device=self.device)*count//(end-start)+offset)
                bin_clips.extend([clip]*count)
                local_bins.extend(range(count))
                counts_per_bin.extend([count]*count)
                offset += count
            self.frame_bins = torch.cat(frame_bins)
            self.bin_clips = torch.tensor(bin_clips, device=self.device)
            self.local_bins = torch.tensor(local_bins, device=self.device)
            self.counts_per_bin = torch.tensor(counts_per_bin, device=self.device)
            self.bin_count = offset
            self.bin_failed_count = torch.zeros(offset, device=self.device)
            self._current_bin_failed = torch.zeros_like(self.bin_failed_count)
        self.sampling_cfg = getattr(env.cfg, 'force_sampling', ForceSamplingCfg(enabled=False))
        self.sampling_iteration = 0
        self.length_weighted = None
        self.set_sampling_iteration(0)

    def _update_metrics(self):
        if not getattr(self, '_skip_legacy_metrics', False):
            super()._update_metrics()

    def _update_relative_reference(self):
        # FORCE rewards/observations use world or COM-relative targets. The
        # inherited anchor-aligned targets only feed legacy metrics and debug
        # visualization. Retain them when either diagnostic path is requested.
        if not self._skip_legacy_metrics or getattr(self.cfg, 'debug_vis', False):
            super()._update_relative_reference()

    def set_sampling_iteration(self, iteration):
        probabilities, weighted = clip_sampling_probabilities(self.motion.clip_lengths, iteration, self.sampling_cfg)
        changed = self.length_weighted is not None and weighted != self.length_weighted
        if (self.length_weighted is None or changed) and os.environ.get('RANK', '0') == '0':
            mode = 'length-proportional' if weighted else 'equal-probability'
            print(f'[INFO] Motion sampling: {mode}, iteration {iteration}, '
                  f'{self.motion.num_clips} clips; length weighting after '
                  f'{self.sampling_cfg.length_weighted_after_iterations} iterations '
                  f'(enabled={self.sampling_cfg.enabled})', flush=True)
        self.sampling_iteration = iteration
        self.clip_probabilities, self.length_weighted = probabilities, weighted
        return changed

    def _adaptive_sampling(self, env_ids):
        if self.motion.num_clips == 1:
            return super()._adaptive_sampling(env_ids)
        probability = self.cfg.start_from_beginning_probability
        if not 0. <= probability <= 1.:
            raise ValueError('start_from_beginning_probability must lie in [0, 1]')
        failed = self._env.termination_manager.terminated[env_ids]
        bins = self.frame_bins[self.time_steps[env_ids]][failed]
        self._current_bin_failed += torch.bincount(bins, minlength=self.bin_count)
        pieces = []
        for clip, (start, end) in enumerate(self.clip_bin_slices):
            weights = self.bin_failed_count[start:end]+self.cfg.adaptive_uniform_ratio/(end-start)
            weights = torch.nn.functional.pad(weights[None, None],
                (0, self.cfg.adaptive_kernel_size-1), mode='replicate')
            weights = torch.nn.functional.conv1d(weights, self.kernel[None, None]).flatten()
            pieces.append(weights/weights.sum()*self.clip_probabilities[clip])
        probabilities = torch.cat(pieces)
        sampled = torch.multinomial(probabilities, len(env_ids), replacement=True)
        clips = self.bin_clips[sampled]
        lengths, starts = self.motion.clip_lengths[clips], self.motion.clip_starts[clips]
        frames = ((self.local_bins[sampled]+torch.rand(len(env_ids), device=self.device))
                  /self.counts_per_bin[sampled]*(lengths-1)).long()
        frames = torch.where(torch.rand(len(env_ids), device=self.device) < probability, 0, frames)
        self.time_steps[env_ids] = starts+frames
        if self._skip_legacy_metrics:
            return
        probabilities *= 1.-probability
        for clip, (start, _) in enumerate(self.clip_bin_slices):
            probabilities[start] += probability*self.clip_probabilities[clip]
        entropy = -(probabilities*(probabilities+1e-12).log()).sum()/math.log(self.bin_count)
        maximum, index = probabilities.max(0)
        self.metrics['sampling_entropy'][:] = entropy
        self.metrics['sampling_top1_prob'][:] = maximum
        self.metrics['sampling_top1_bin'][:] = index.float()/self.bin_count

    def log_force_sampling(self):
        """Log the schedule used for this rollout on every training rank."""
        if not hasattr(self._env, '_wbc_force_metrics'):
            self._env._wbc_force_metrics = ForceMetrics()
        metrics = self._env._wbc_force_metrics
        if self._compact_logging:
            metrics.mean('Sampling/length_weighted', torch.tensor(int(self.length_weighted), device=self.device))
            return
        for name, value in (('iteration', self.sampling_iteration),
                            ('length_weighted', int(self.length_weighted))):
            metrics.mean('Sampling/'+name, torch.tensor(value, device=self.device))
        metrics.mean('Sampling/clip_probability_min_percent', 100*self.clip_probabilities.min())
        metrics.mean('Sampling/clip_probability_max_percent', 100*self.clip_probabilities.max())
        for clip, name in enumerate(self.motion.clip_names):
            metrics.mean(f'Sampling/Motion/{name}/probability_percent', 100*self.clip_probabilities[clip])

    def _update_command(self):
        # ManagerBasedRLEnv resets done environments before command.compute().
        # They have not executed an action at their newly sampled phase yet.
        # The parent advances one frame, so cancel that advance only on reset.
        starts, lengths = self.motion.clip_bounds(self.time_steps)
        self.time_steps -= (self._env.episode_length_buf == 0).long()
        # End-of-clip termination normally resets first; clamp defensively so
        # neither a held endpoint nor a missed reset enters the next clip.
        self.time_steps.copy_(torch.minimum(self.time_steps, starts+lengths-2))
        super()._update_command()

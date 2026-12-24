import os
import json
from pathlib import Path

import torch
import torch.distributed as dist

from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_onnx

import wandb
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx
from whole_body_tracking.utils.distributed_training import (
    DistributedEmpiricalNormalization, normalize_global_advantages, state_fingerprint,
)
from whole_body_tracking.utils.force_ppo import force_ppo_updater
from whole_body_tracking.utils.beta_ppo import install_beta_ppo
from whole_body_tracking.utils.force_logging import BatchedWandbSummaryWriter, compact_force2_metrics


class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"
            export_policy_as_onnx(self.alg.policy, path=policy_path, filename=filename)
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.compact_logging = hasattr(env.unwrapped.cfg, 'physical_reward')
        self.registry_name = registry_name
        self._force_sampling_iteration = self.current_learning_iteration
        if getattr(self.alg.policy, 'action_distribution', None) == 'beta':
            controller = env.unwrapped.cfg.actions.wbc_force.controller
            if controller.action_mapping != 'beta' or controller.learned_posture_gains:
                raise ValueError('Beta PPO requires the eight-action Beta FORCE environment')
            regularization = train_cfg.get('force_mean_regularization') or {}
            if regularization.get('coefficient', 0.):
                raise ValueError('Gaussian mean regularization is incompatible with Beta PPO')
            install_beta_ppo(self.alg)
        self._local_update = self.alg.update
        if train_cfg.get('force_mean_regularization') is not None:
            self._local_update = force_ppo_updater(self.alg, train_cfg['force_mean_regularization'])
        if self.is_distributed:
            if self.training_type != 'rl' or self.alg.rnd is not None:
                raise ValueError('Distributed MotionOnPolicyRunner currently supports PPO without RND')
            paths = [self.log_dir]
            dist.broadcast_object_list(paths, src=0)
            self.log_dir = paths[0]
            sizes = [None] * self.gpu_world_size
            dist.all_gather_object(sizes, (self.env.num_envs, self.num_steps_per_env))
            if len(set(sizes)) != 1:
                raise ValueError('Distributed PPO requires equal rollout sizes on all ranks')
            if self.empirical_normalization:
                for name in ('obs_normalizer', 'privileged_obs_normalizer'):
                    original = getattr(self, name)
                    normalizer = DistributedEmpiricalNormalization(
                        original._mean.shape[1:], eps=original.eps, until=original.until).to(self.device)
                    normalizer.load_state_dict(original.state_dict())
                    setattr(self, name, normalizer)
            self._local_compute_returns = self.alg.compute_returns
            self.alg.compute_returns = self._distributed_compute_returns
            self.alg.update = self._distributed_update
            self._distributed_force_values = {}
        else:
            self.alg.update = self._single_update

    def _update_force_sampling(self):
        command = self.env.unwrapped.command_manager.get_term('motion')
        if hasattr(command, 'set_sampling_iteration'):
            command.log_force_sampling()
            # Base runner updates current_learning_iteration after alg.update;
            # keep the completed-update count explicitly to avoid a late switch.
            self._force_sampling_iteration += 1
            command.set_sampling_iteration(self._force_sampling_iteration)

    def _single_update(self):
        losses = self._local_update()
        self._update_force_sampling()
        return losses

    def _distributed_compute_returns(self, last_critic_obs):
        self._local_compute_returns(last_critic_obs)
        if not self.alg.normalize_advantage_per_mini_batch:
            storage = self.alg.storage
            storage.advantages = normalize_global_advantages(storage.returns - storage.values)

    def _distributed_update(self):
        # This hook runs on ALL ranks. Base runner.log/save only run on rank 0,
        # so putting a collective in either method would deadlock training.
        losses = self._local_update()
        names = sorted(losses)
        packed = torch.tensor([losses[n] for n in names], device=self.device)
        dist.all_reduce(packed)
        losses = dict(zip(names, (packed / self.gpu_world_size).tolist()))
        self._update_force_sampling()
        metrics = getattr(self.env.unwrapped, '_wbc_force_metrics', None)
        self._distributed_force_values = (
            metrics.drain(distributed=True, device=self.device) if metrics is not None else {})
        if getattr(self, 'compact_logging', False):
            return losses
        command = self.env.unwrapped.command_manager.get_term('motion')
        motion = command.motion
        counts = torch.bincount(motion.frame_clip_ids[command.time_steps], minlength=motion.num_clips)
        self._local_clip_counts = counts.tolist()
        dist.all_reduce(counts)
        self._distributed_force_values.update({
            'WBCForce/Sampling/active_clips': int((counts > 0).sum()),
            'WBCForce/Sampling/min_active_envs_per_clip': int(counts.min()),
            'WBCForce/Sampling/max_active_envs_per_clip': int(counts.max()),
        })
        dr = getattr(self.env.unwrapped, '_force2_domain_randomization_metrics', {})
        for suffix, operation in (('_min', dist.ReduceOp.MIN), ('_max', dist.ReduceOp.MAX),
                                  ('_total', dist.ReduceOp.SUM)):
            keys = sorted(n for n in dr if n.endswith(suffix))
            if keys:
                values = torch.tensor([dr[n] for n in keys], device=self.device, dtype=torch.float64)
                dist.all_reduce(values, op=operation)
                self._distributed_force_values.update(
                    {f'DomainRandomization/{n}': v for n, v in zip(keys, values.tolist())})
        return losses

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if (getattr(self, 'compact_logging', False) and self.log_dir is not None
                and self.writer is None and not self.disable_logs
                and self.cfg.get('logger', 'tensorboard').lower() == 'wandb'):
            self.logger_type = 'wandb'
            self.writer = BatchedWandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
            self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
        command = self.env.unwrapped.command_manager.get_term('motion')
        if hasattr(command, 'set_sampling_iteration'):
            changed = command.set_sampling_iteration(self._force_sampling_iteration)
            if changed:
                # The vector wrapper resets before loading a checkpoint. On a
                # resumed length-weighted run, resample those initial episodes
                # before collecting any training data.
                self.env.reset()
        super().learn(num_learning_iterations, init_at_random_ep_len)
        if self.is_distributed:
            if getattr(self, 'compact_logging', False):
                self._local_clip_counts = torch.bincount(command.motion.frame_clip_ids[command.time_steps],
                    minlength=command.motion.num_clips).tolist()
            state = state_fingerprint({'policy': self.alg.policy, 'actor_normalizer': self.obs_normalizer,
                                       'critic_normalizer': self.privileged_obs_normalizer})
            state.update(rank=self.gpu_global_rank, device=str(self.device), num_envs=self.env.num_envs,
                         seed=self.env.unwrapped.cfg.seed, learning_rate=self.alg.learning_rate,
                         active_envs_per_clip=getattr(self, '_local_clip_counts', []))
            ranks = [None] * self.gpu_world_size
            dist.all_gather_object(ranks, state)
            passed = (all(rank['finite'] for rank in ranks)
                      and len({rank['sha256'] for rank in ranks}) == 1
                      and len({rank['learning_rate'] for rank in ranks}) == 1)
            report = dict(passed=passed, world_size=self.gpu_world_size,
                          total_envs=sum(rank['num_envs'] for rank in ranks), ranks=ranks)
            if not self.disable_logs and self.log_dir:
                Path(self.log_dir, 'distributed_verification.json').write_text(json.dumps(report, indent=2)+'\n')
            if not passed:
                raise RuntimeError('Distributed policy/normalizer verification failed; see distributed_verification.json')

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        metrics = getattr(self.env.unwrapped, '_wbc_force_metrics', None)
        if metrics is None:
            return super().log(locs, width, pad)
        if getattr(self, 'is_distributed', False):
            values = dict(self._distributed_force_values)
        else:
            values = metrics.drain()
            if not getattr(self, 'compact_logging', False):
                for name, value in getattr(self.env.unwrapped, '_force2_domain_randomization_metrics', {}).items():
                    values['DomainRandomization/'+name] = value
        if getattr(self, 'compact_logging', False):
            for name, value in compact_force2_metrics(values).items():
                self.writer.add_scalar(name, value, locs['it'])
            super().log(dict(locs, ep_infos=[]), width, pad)
            if hasattr(self.writer, 'flush_scalars'):
                self.writer.flush_scalars()
            def percent(name):
                value = values.get('WBCForce/Physical/'+name)
                return 'n/a' if value is None else f'{value:.1f}%'
            print('  Foot lift L/R: '+percent('left_swing_lift_percent')+' / '
                  +percent('right_swing_lift_percent')+'; full-motion completion '
                  +percent('full_motion_completion_percent'))
            return
        policy = self.alg.policy
        std = policy.action_std.detach().mean(0)
        per_foot = std[:8].reshape(2, -1)
        if std.numel() == 10:
            for i, name in enumerate(('kp', 'kd')):
                values[f'WBCForce/Policy/posture_{name}_noise_std'] = float(std[8+i].detach())
        for i, side in enumerate(('left', 'right')):
            values[f'WBCForce/Policy/{side}_noise_std'] = float(per_foot[i].mean().detach())
            if per_foot.shape[1] == 4:
                for corner in range(4):
                    values[f'WBCForce/Policy/{side}_corner_{corner}_noise_std'] = float(per_foot[i, corner].detach())
        for name, value in values.items():
            self.writer.add_scalar(name, value, locs['it'])
        # FORCE's old reset-time means and per-step termination counts are
        # replaced by rollout totals with explicit, population-weighted units.
        # Keep the standard PPO losses/reward/length curves and concise output.
        forwarded = dict(locs, ep_infos=[])
        super().log(forwarded, width, pad)

        def number(name, suffix='', digits=1):
            value = values.get('WBCForce/'+name)
            return 'n/a' if value is None else f'{value:.{digits}f}{suffix}'

        fraction = getattr(self.env.unwrapped, '_wbc_force_success_fraction', None)
        if 'WBCForce/Physical/contact_cost' in values:
            print('  FORCE2 physical costs: contact '+number('Physical/contact_cost', digits=3)
                  +', movement '+number('Physical/movement_cost', digits=3)
                  +', balance '+number('Physical/balance_cost', digits=3)
                  +', load '+number('Physical/load_cost', digits=3))
            print('  Physical lift L/R: '+number('Physical/left_swing_lift_percent', '%')+' / '
                  +number('Physical/right_swing_lift_percent', '%')+'; full-motion completion '
                  +number('Physical/full_motion_completion_percent', '%')+' ('
                  +number('Physical/full_motion_attempts', digits=0)+' attempts)')
            return
        if fraction is not None:
            print('  FORCE: full-motion completion '+number('FullMotion/completion_percent', '%')
                  +' ('+number('FullMotion/episode_count', digits=0)+' episodes), success '
                  +number('FullMotion/success_percent', '%')+' ('
                  +number('FullMotion/success_eligible_count', digits=0)+' swing attempts; lift & tracking >= '
                  +f'{fraction*100:g}%)')
            print('  Suffix: completion '+number('Episode/suffix_completion_percent', '%')+', success '
                  +number('Episode/suffix_success_percent', '%')+' ('
                  +number('Episode/success_eligible_count', digits=0)+' swing attempts; '
                  +number('Episode/no_swing_count', digits=0)+' without swing), mean start '
                  +number('Episode/start_phase_percent', '%')+' into clip')
            print('  Actual swing lift L/R: '+number('Contact/left_swing_actual_lift_percent', '%')+' / '
                  +number('Contact/right_swing_actual_lift_percent', '%')+'; tracking within tolerance: '
                  +number('Tracking/within_success_tolerance_percent', '%'))
        else:
            # Archived FORCE metrics called clip completion "success".
            print('  FORCE: full-motion completion '+number('FullMotion/success_percent', '%')
                  +' ('+number('FullMotion/episode_count', digits=0)+' episodes), suffix completion '
                  +number('Episode/suffix_success_percent', '%')+', mean start '
                  +number('Episode/start_phase_percent', '%')+' into clip')
        print('  Swing zero cap L/R: '+number('Contact/left_swing_zero_cap_percent', '%')+' / '
              +number('Contact/right_swing_zero_cap_percent', '%')+'; swing mean cap L/R: '
              +number('Contact/left_swing_cap_mean', digits=3)+' / '+number('Contact/right_swing_cap_mean', digits=3))
        if 'WBCForce/Reward/swing_contact_force_points_per_step' in values:
            print('  Swing measured load L/R (policy-step mean): '
                  +number('Contact/left_swing_interval_normal_force_N', ' N')+' / '
                  +number('Contact/right_swing_interval_normal_force_N', ' N'))
        if 'WBCForce/Reward/support_deficit_points_per_step' in values:
            print('  Reference support insufficient: '+number('Support/insufficient_percent', '%')
                  +'; requested/capacity: '+number('Support/requested_force_N', ' N')+' / '
                  +number('Support/reference_capacity_N', ' N')
                  +'; mean deficit: '+number('Support/deficit_N', ' N'))
        if 'WBCForce/Sampling/clip_probability_min_percent' in values:
            mode = ('length-proportional' if values.get('WBCForce/Sampling/length_weighted', 0.) >= .5
                    else 'equal-probability')
            print('  Sampling: '+mode+' clips; clip probability min/max '
                  +number('Sampling/clip_probability_min_percent', '%')
                  +' / '+number('Sampling/clip_probability_max_percent', '%'))

    def load(self, path: str, load_optimizer: bool = True):
        infos = super().load(path, load_optimizer=load_optimizer)
        if load_optimizer and getattr(self, 'training_type', None) == 'rl':
            # RSL-RL restores Adam's rate, but leaves the adaptive scheduler's
            # scalar at the configured initial rate. Its first update would
            # overwrite the checkpoint rate, disrupting a continuation.
            rates = {float(group['lr']) for group in self.alg.optimizer.param_groups}
            if len(rates) != 1 or not all(0. <= rate < float('inf') for rate in rates):
                raise ValueError('PPO resume requires one finite nonnegative optimizer learning rate')
            self.alg.learning_rate = rates.pop()
            print(f'[RESUME] Restored PPO learning rate: {self.alg.learning_rate:.10g}')
        # Legacy checkpoints store the last completed zero-based iteration.
        # New checkpoints persist this count explicitly, including resumes.
        self._force_sampling_iteration = (infos.get('force_sampling_next_iteration', self.current_learning_iteration+1)
                                          if isinstance(infos, dict) else self.current_learning_iteration+1)
        return infos

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        command = self.env.unwrapped.command_manager.get_term('motion')
        if hasattr(command, 'set_sampling_iteration'):
            if infos is not None and not isinstance(infos, dict):
                raise TypeError('Motion runner checkpoint infos must be a dictionary')
            infos = dict(infos or {}, force_sampling_next_iteration=self._force_sampling_iteration)
        super().save(path, infos)
        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"
            export_motion_policy_as_onnx(
                self.env.unwrapped, self.alg.policy, path=policy_path, filename=filename
            )
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

            # link the artifact registry to this run
            if self.registry_name is not None:
                wandb.run.use_artifact(self.registry_name)
                self.registry_name = None

"""Native vector-simulator runner for Hybrid MPO and search/distillation."""
import copy
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from .force_learning_core import HybridCapPolicy, caps_to_actions, distributed
from .force_mpo import HybridMPO
from .force_search import SearchDistillation, SequenceCEM
from .force_learning_console import format_learning_block


def observation_pair(result, extras=None):
    if isinstance(result, tuple):
        result, extras = result
    if isinstance(result, torch.Tensor):
        critic = (extras or {}).get('observations', {}).get('critic', result)
        return result, critic
    return result['policy'], result.get('critic', result['policy'])


def average_update_metrics(updates):
    """One device-to-host transfer per update batch, rather than per loss/step."""
    names = list(updates[0])
    packed = torch.stack([torch.stack([update[name] for update in updates]).mean() for name in names])
    return dict(zip(names, packed.cpu().tolist()))


class ForceLearningRunner:
    def __init__(self, env, train_cfg, log_dir=None, device='cpu', registry_name=None):
        self.env, self.cfg, self.device = env, copy.deepcopy(train_cfg), torch.device(device)
        self.method = self.cfg['learner']
        if self.method not in ('hybrid_mpo', 'search_distill'):
            raise ValueError(f'Unknown FORCE learner: {self.method}')
        self.gpu_global_rank = int(os.environ.get('RANK', 0))
        self.gpu_world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.is_distributed = self.gpu_world_size > 1
        if self.is_distributed and not distributed():
            if self.device.type == 'cuda':
                torch.cuda.set_device(self.device)
            torch.distributed.init_process_group('nccl' if self.device.type == 'cuda' else 'gloo')
        if self.is_distributed:
            paths = [log_dir]
            torch.distributed.broadcast_object_list(paths, src=0)
            log_dir = paths[0]
        self.log_dir, self.disable_logs = log_dir, self.gpu_global_rank != 0
        self.writer = None
        self.current_learning_iteration, self.total_steps = 0, 0
        self.obs_normalizer = torch.nn.Identity()
        obs, critic = observation_pair(env.get_observations())
        self.obs_dim, self.critic_dim = obs.shape[-1], critic.shape[-1]
        base = env.unwrapped
        if self.method == 'search_distill':
            # Retain checkpoint metadata even when this environment already has
            # the policy-only runtime installed from a previous runner.
            dimensions = getattr(base.observation_manager, 'group_obs_dim', {})
            self.critic_dim = dimensions.get('critic', (self.critic_dim,))[0]
        if base.observation_manager.active_terms['policy'][-1] != 'previous_cap_memory':
            raise ValueError('Hybrid policy requires previous_cap_memory as the final observation term')
        if env.num_actions != 8 or base.cfg.actions.wbc_force.controller.action_mapping != 'beta':
            raise ValueError('Hybrid learning requires the eight-cap bounded FORCE decoder')
        self.inference_only = log_dir is None
        if self.inference_only:
            self.alg = SimpleNamespace(policy=HybridCapPolicy(self.obs_dim, **self.cfg['policy']).to(device))
        elif self.method == 'hybrid_mpo':
            self.alg = HybridMPO(self.obs_dim, self.critic_dim, self.cfg['policy'], self.cfg['algorithm'], device)
        else:
            self._validate_search()
            self.alg = SearchDistillation(self.obs_dim, self.cfg['policy'], self.cfg['algorithm'], device)
        if self.is_distributed:
            for module in (getattr(self.alg, name, None) for name in ('policy', 'q', 'target_policy', 'target_q')):
                if module is not None:
                    for value in module.state_dict().values():
                        torch.distributed.broadcast(value, src=0)
            sizes = [None]*self.gpu_world_size
            torch.distributed.all_gather_object(sizes, env.num_envs)
            if len(set(sizes)) != 1:
                raise ValueError('All learner ranks must have the same number of environments')
        if not self.inference_only and self.method == 'search_distill':
            from .force_training_runtime import disable_unused_search_critic
            if disable_unused_search_critic(base) and not self.disable_logs:
                print('[FORCE] Skipping unused critic observations during search/distillation.', flush=True)

    def _validate_search(self):
        cfg, base = self.cfg['algorithm'], self.env.unwrapped
        if self.env.num_envs % cfg['candidates'] or self.env.num_envs < cfg['candidates']:
            raise ValueError('Search num_envs must be a positive multiple of algorithm.candidates')
        if min(cfg['horizon'], cfg['chunk_steps'], cfg['rounds']) < 1:
            raise ValueError('Search horizon, chunk_steps and rounds must be positive')
        action = base.cfg.actions.wbc_force
        motion = base.command_manager.get_term('motion')
        if not hasattr(motion, 'set_search_frames'):
            raise ValueError('Search training requires WBCForceSearchMotion paired resets')
        if (action.domain_randomization or action.state_noise.enabled
                or base.cfg.observations.policy.enable_corruption
                or motion.cfg.pose_range or motion.cfg.velocity_range
                or tuple(motion.cfg.joint_position_range) != (0., 0.)):
            raise ValueError('Search requires nominal physics, sensors and deterministic paired reference resets')

    def add_git_repo_to_log(self, path):
        # Configuration and revision identify each run without copying unrelated working changes.
        if self.log_dir and not self.disable_logs:
            import subprocess
            Path(self.log_dir).mkdir(parents=True, exist_ok=True)
            revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
            (Path(self.log_dir)/'revision.txt').write_text(revision.stdout.strip()+'\n')

    def _logger(self):
        if self.disable_logs or not self.log_dir or self.writer is not None:
            return
        if self.cfg['logger'] == 'wandb':
            from .force_logging import BatchedWandbSummaryWriter
            self.writer = BatchedWandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
            self.writer.log_config(self.env.unwrapped.cfg, self.cfg, self.cfg['algorithm'], self.cfg['policy'])
        elif self.cfg['logger'] == 'tensorboard':
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
        else:
            raise ValueError('Native FORCE runners support wandb and tensorboard loggers')

    def _mpo_iteration(self, obs, critic):
        start = time.perf_counter()
        reward_sum = torch.zeros((), device=self.device)
        for _ in range(self.cfg['num_steps_per_env']):
            with torch.no_grad():
                old_obs, old_critic = obs.clone(), critic.clone()
                sample = self.alg.policy.actor.sample(old_obs)
                next_result, reward, done, extras = self.env.step(sample['actions'])
                obs, critic = observation_pair(next_result, extras)
                self.alg.observe(state_is_owned=True, obs=old_obs, critic_obs=old_critic, caps=sample['caps'],
                                 reward=reward.reshape(-1), done=done.reshape(-1).bool(),
                                 next_obs=obs, next_critic_obs=critic)
                reward_sum += reward.mean()
        collected = time.perf_counter()
        values = {}
        if self.alg.replay.size >= self.cfg['algorithm']['warmup_transitions']:
            updates = [self.alg.update() for _ in range(self.cfg['algorithm']['updates_per_iteration'])]
            values.update(average_update_metrics(updates))
        values.update(reward_per_step=float(reward_sum/self.cfg['num_steps_per_env']),
                      collection_seconds=collected-start, learning_seconds=time.perf_counter()-collected)
        return obs, critic, values, self.cfg['num_steps_per_env']*self.env.num_envs

    @torch.no_grad()
    def _search_rollout(self, frames, modes, residual, horizon, chunk_steps):
        env, device = self.env, self.device
        command = env.unwrapped.command_manager.get_term('motion')
        command.set_search_frames(frames)
        obs, critic = observation_pair(env.reset())
        groups, candidates = modes.shape[:2]
        paired = obs.reshape(groups, candidates, -1)
        error = (paired-paired[:, :1]).abs().max()
        if float(error) > self.cfg['algorithm']['paired_reset_tolerance']:
            deviation = (paired-paired[:, :1]).abs().amax((0, 1))
            largest = deviation.topk(min(8, len(deviation)))
            raise RuntimeError(f'Search candidate initial observations differ by {float(error):.6g}; '
                               f'feature indices {largest.indices.tolist()}, errors {largest.values.tolist()}')
        alive = torch.ones(env.num_envs, device=device, dtype=torch.bool)
        returns = torch.zeros(env.num_envs, device=device)
        traces = dict(obs=obs.new_empty(env.num_envs, horizon, obs.shape[-1]),
                      pattern=modes.new_empty(env.num_envs, horizon),
                      latent=obs.new_empty(env.num_envs, horizon, 8),
                      valid=alive.new_empty(env.num_envs, horizon))
        for step in range(horizon):
            actor = self.alg.policy.actor
            logits, mean = actor.parameters_for_observation(obs)
            student_pattern = actor.resolve_pattern(obs, logits.argmax(-1))
            override = modes[:, :, step//chunk_steps].flatten()
            pattern = torch.where(override == 256, student_pattern, override)
            latent = mean+residual[:, :, step//chunk_steps].reshape(-1, 8)
            caps = actor.pattern_table[pattern]*latent.sigmoid()
            for key, value in dict(obs=obs, pattern=pattern, latent=latent, valid=alive).items():
                traces[key][:, step].copy_(value)
            next_result, reward, done, extras = env.step(caps_to_actions(caps))
            returns += self.cfg['algorithm']['gamma']**step*reward.reshape(-1)*alive
            alive &= ~done.reshape(-1).bool()
            obs, critic = observation_pair(next_result, extras)
        # Explicitly exclude every sample after a candidate's first termination.
        traces = {key: value.view(groups, candidates, horizon, *value.shape[2:])
                  for key, value in traces.items()}
        return returns.reshape(groups, candidates), traces, float(error), obs, critic

    def _search_iteration(self):
        start = time.perf_counter()
        cfg, env, device = self.cfg['algorithm'], self.env, self.device
        command = env.unwrapped.command_manager.get_term('motion')
        motion = command.motion
        groups = env.num_envs//cfg['candidates']
        clips = torch.multinomial(command.clip_probabilities, groups, replacement=True)
        lengths, starts = motion.clip_lengths[clips], motion.clip_starts[clips]
        phase = (torch.rand(groups, device=device)*(lengths-1)).long()
        phase[torch.rand(groups, device=device) < command.cfg.start_from_beginning_probability] = 0
        frames = (starts+phase).repeat_interleave(cfg['candidates'])
        search = SequenceCEM(groups, cfg['candidates'], math.ceil(cfg['horizon']/cfg['chunk_steps']), cfg, device)
        teacher, baseline, pair_error = None, None, 0.
        for _ in range(cfg['rounds']):
            modes, residual = search.sample()
            scores, trace, error, obs, critic = self._search_rollout(frames, modes, residual, cfg['horizon'], cfg['chunk_steps'])
            pair_error = max(pair_error, error)
            if baseline is None:
                baseline = scores[:, 0].clone()
            index, improved = search.update(modes, residual, scores)
            selected = {key: value[torch.arange(groups, device=device), index] for key, value in trace.items()}
            if teacher is None:
                teacher = selected
            else:
                for key in teacher:
                    teacher[key][improved] = selected[key][improved]
            # Keep only the selected teacher before allocating the next round's trajectories.
            del trace, selected
        good = search.best_return > baseline+cfg['improvement_threshold']
        valid = teacher['valid'] & good[:, None]
        if bool(valid.any()):
            self.alg.add_teacher(teacher['obs'][valid], teacher['pattern'][valid], teacher['latent'][valid])
        # All ranks participate even if a rank found no improving teacher.
        self.alg.policy.actor.normalizer.update(teacher['obs'][teacher['valid']][..., :-9])
        ready = torch.tensor(int(self.alg.replay.size > 0), device=device)
        if distributed():
            torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
        values = dict(baseline_return=float(baseline.mean()), best_return=float(search.best_return.mean()),
                      teacher_improvement=float((search.best_return-baseline).mean()),
                      improved_groups_fraction=float(good.float().mean()), teacher_samples=int(valid.sum()),
                      paired_reset_error=pair_error)
        collected = time.perf_counter()
        if bool(ready):
            updates = [self.alg.update() for _ in range(cfg['updates_per_iteration'])]
            values.update(average_update_metrics(updates))
        values.update(collection_seconds=collected-start, learning_seconds=time.perf_counter()-collected)
        return obs, critic, values, cfg['rounds']*cfg['horizon']*env.num_envs

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.inference_only:
            raise RuntimeError('Training requires a log directory')
        self._logger()
        obs, critic = observation_pair(self.env.get_observations())
        start_iteration = self.current_learning_iteration
        total_iterations = start_iteration+num_learning_iterations
        session_start = time.perf_counter()
        saved_iteration = None
        for _ in range(num_learning_iterations):
            start = time.perf_counter()
            if self.method == 'hybrid_mpo':
                obs, critic, values, steps = self._mpo_iteration(obs, critic)
            else:
                obs, critic, values, steps = self._search_iteration()
            self.current_learning_iteration += 1
            self.total_steps += steps*self.gpu_world_size
            values['replay_size'] = self.alg.replay.size
            if distributed():
                names = sorted(values)
                packed = torch.tensor([values[name] for name in names], device=self.device)
                torch.distributed.all_reduce(packed)
                values = dict(zip(names, (packed/self.gpu_world_size).tolist()))
            command = self.env.unwrapped.command_manager.get_term('motion')
            command.set_sampling_iteration(self.current_learning_iteration)
            command.log_force_sampling()
            metrics = self.env.unwrapped._wbc_force_metrics.drain(distributed=distributed(), device=self.device)
            # Search rollouts are teacher candidates, never a policy success estimate.
            prefix = 'SearchCandidates/' if self.method == 'search_distill' else ''
            values = {'Learner/'+name: value for name, value in values.items()}
            values.update({prefix+name: value for name, value in metrics.items()})
            values.update(iteration=self.current_learning_iteration, total_steps=self.total_steps,
                          seconds=time.perf_counter()-start)
            if not all(math.isfinite(float(v)) for v in values.values()):
                raise FloatingPointError('Nonfinite FORCE training metrics')
            if not self.disable_logs:
                with (Path(self.log_dir)/'training_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(values)+'\n')
                for key, value in values.items():
                    self.writer.add_scalar(key, value, self.current_learning_iteration)
                if hasattr(self.writer, 'flush_scalars'):
                    self.writer.flush_scalars()
                print(format_learning_block(
                    self.method, values, total_iterations=total_iterations,
                    completed_iterations=self.current_learning_iteration-start_iteration,
                    elapsed=time.perf_counter()-session_start, iteration_steps=steps*self.gpu_world_size,
                    success_fraction=getattr(self.env.unwrapped, '_wbc_force_success_fraction', None)), flush=True)
                if self.current_learning_iteration % self.cfg['save_interval'] == 0:
                    self.save(str(Path(self.log_dir)/f'model_{self.current_learning_iteration}.pt'))
                    saved_iteration = self.current_learning_iteration
        if not self.disable_logs and saved_iteration != self.current_learning_iteration:
            self.save(str(Path(self.log_dir)/f'model_{self.current_learning_iteration}.pt'))

    def save(self, path, infos=None):
        state = dict(format_version=1, learner=self.method, config=self.cfg,
                     obs_dim=self.obs_dim, critic_dim=self.critic_dim,
                     iteration=self.current_learning_iteration, total_steps=self.total_steps,
                     learner_state=self.alg.state_dict(replay=self.cfg['save_replay']), infos=infos)
        temporary = str(path)+'.tmp'
        torch.save(state, temporary)
        os.replace(temporary, path)
        if hasattr(self.env.unwrapped.cfg, 'force_learning_method'):
            from .exporter import export_motion_policy_as_onnx, attach_onnx_metadata
            export_motion_policy_as_onnx(self.env.unwrapped, self.alg.policy, path=self.log_dir)
            attach_onnx_metadata(self.env.unwrapped, Path(self.log_dir).name, path=self.log_dir)
        if self.writer is not None and self.cfg['logger'] == 'wandb':
            import wandb
            wandb.save(path, base_path=self.log_dir)
            exported = Path(self.log_dir)/'policy.onnx'
            if exported.exists():
                wandb.save(str(exported), base_path=self.log_dir)

    def load(self, path, load_optimizer=True):
        # Replay may be large and CPU-resident; do not stage it through GPU memory.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state.get('format_version') != 1 or state.get('learner') != self.method:
            raise ValueError('Checkpoint learner differs from task; old Beta checkpoints use Tracking-WBC-FORCE-BETA-T1-v0')
        if state['obs_dim'] != self.obs_dim or state['critic_dim'] != self.critic_dim:
            raise ValueError('Checkpoint observation dimensions differ from environment')
        if self.inference_only:
            self.alg.policy = HybridCapPolicy(self.obs_dim, **state['config']['policy']).to(self.device)
            self.alg.policy.load_state_dict(state['learner_state']['policy'])
        else:
            if self.cfg['policy'] != state['config']['policy'] or self.cfg['algorithm'] != state['config']['algorithm']:
                raise ValueError('Resume requires the saved policy and algorithm configuration')
            self.alg.load_state_dict(state['learner_state'], optimizer=load_optimizer)
            if 'replay' not in state['learner_state']:
                print('[FORCE] Resumed weights/optimizers; replay warms up again (save_replay was false).', flush=True)
        self.current_learning_iteration, self.total_steps = state['iteration'], state['total_steps']
        return state.get('infos')

    def get_inference_policy(self, device=None):
        if device is not None:
            self.alg.policy.to(device)
        self.alg.policy.eval()
        return self.alg.policy.actor

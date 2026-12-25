# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments per GPU/process.")
parser.add_argument("--distributed", action="store_true", help="Train with one torchrun process per GPU.")
parser.add_argument("--task", type=str, default="Tracking-WBC-FORCE-T1-v0",
                    help="Task name (default: FORCE with domain randomization).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--profile_env_steps", type=int, default=0,
    help="Time environment stages for N steps after 24 warmup and N baseline steps (default: 0, disabled).",
)
parser.add_argument(
    "--start_from_beginning_probability", type=float, default=None,
    help="Probability that a sampled motion clip starts at frame zero.",
)
motion_source = parser.add_mutually_exclusive_group(required=True)
motion_source.add_argument("--registry_name", type=str, help="The name of the wand registry.")
motion_source.add_argument("--motion_file", "--motion_dir", dest="motion_file", type=str,
                           help="Training NPZ, or a folder of compatible NPZ clips.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
cli_args.add_reference_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.profile_env_steps < 0:
    parser.error('--profile_env_steps must be nonnegative')
world_size = int(os.environ.get('WORLD_SIZE', '1'))
if args_cli.distributed != (world_size > 1):
    parser.error('Multi-GPU training requires both --distributed and torchrun --nproc_per_node=N (N > 1)')

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import hashlib
import inspect
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
import torch
from datetime import datetime

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


class EnvStepProfiler:
    """Warm up, time normal steps, then time stages and restore every wrapped method.

    CUDA synchronization makes stage costs attributable but changes execution
    overlap. The preceding baseline window has no stage instrumentation.
    """

    def __init__(self, env, output_path, steps=24, warmup_steps=24):
        if steps < 1 or warmup_steps < 0:
            raise ValueError('Profile steps must be positive and warmup steps nonnegative')
        self.env = env
        self.output_path = Path(output_path)
        self.steps = steps
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.baseline_seconds = 0.
        self.profiled_seconds = 0.
        self.stats = defaultdict(lambda: dict(seconds=0., exclusive_seconds=0., calls=0))
        self.stack = []
        self.originals = []
        self.original_step = env.step
        env.step = self._step

    def _synchronize(self):
        if str(self.env.device).startswith('cuda'):
            torch.cuda.synchronize(self.env.device)

    def _wrap(self, obj, name, label):
        original = getattr(obj, name)
        self.originals.append((obj, name, original))

        def timed(*args, **kwargs):
            self._synchronize()
            frame = [time.perf_counter(), 0.]
            self.stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                self._synchronize()
                duration = time.perf_counter() - frame[0]
                self.stack.pop()
                if self.stack:
                    self.stack[-1][1] += duration
                row = self.stats[label]
                row['seconds'] += duration
                row['exclusive_seconds'] += duration - frame[1]
                row['calls'] += 1

        setattr(obj, name, timed)

    def _install_stages(self):
        env = self.env
        for obj, method, label in (
            (env.action_manager, 'process_action', 'action_process'),
            (env.action_manager, 'apply_action', 'action_apply'),
            (env.scene, 'write_data_to_sim', 'scene_write'),
            (env.scene, 'update', 'scene_update'),
            (env.sim, 'step', 'physics'),
            (env.sim, 'forward', 'physics_forward'),
            (env.sim, 'render', 'render'),
            (env.termination_manager, 'compute', 'terminations'),
            (env.reward_manager, 'compute', 'rewards'),
            (env, '_reset_idx', 'reset'),
            (env.command_manager, 'compute', 'commands'),
            (env.event_manager, 'apply', 'events'),
            (env.observation_manager, 'compute', 'observations'),
        ):
            self._wrap(obj, method, label)
        command = env.command_manager.get_term('motion')
        for method in ('_adaptive_sampling', '_resample_command', '_update_metrics', '_update_command'):
            self._wrap(command, method, 'motion' + method)
        for name, sensor in env.scene.sensors.items():
            self._wrap(sensor, '_update_buffers_impl', 'sensor/' + name)

    def _restore(self):
        for obj, name, original in reversed(self.originals):
            setattr(obj, name, original)
        self.originals.clear()
        self.env.step = self.original_step

    def _step(self, *args, **kwargs):
        try:
            if self.step_count < self.warmup_steps:
                result = self.original_step(*args, **kwargs)
                self.step_count += 1
                return result
            profiling = self.step_count >= self.warmup_steps + self.steps
            if self.step_count == self.warmup_steps + self.steps:
                self._install_stages()
            self._synchronize()
            start = time.perf_counter()
            result = self.original_step(*args, **kwargs)
            self._synchronize()
        except BaseException:
            self._restore()
            raise
        duration = time.perf_counter() - start
        if profiling:
            self.profiled_seconds += duration
        else:
            self.baseline_seconds += duration
        self.step_count += 1
        if self.step_count == self.warmup_steps + 2 * self.steps:
            self._restore()
            self._save()
        return result

    def _metadata(self):
        env = self.env
        command = env.command_manager.get_term('motion')
        sources = {}
        for name, obj in (('environment', env), ('motion_command', command)):
            path = Path(inspect.getfile(type(obj)))
            sources[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return dict(
            hostname=platform.node(), pid=os.getpid(), python=platform.python_version(),
            torch=torch.__version__, torch_threads=torch.get_num_threads(),
            cpu_affinity_count=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            device=str(env.device), gpu=torch.cuda.get_device_name(env.device)
            if str(env.device).startswith('cuda') else None,
            num_envs=env.num_envs, physics_dt=env.cfg.sim.dt, decimation=env.cfg.decimation,
            gui=bool(env.sim.has_gui()), rtx_sensors=bool(env.sim.has_rtx_sensors()),
            motion_file=command.cfg.motion_file, motion_clips=command.motion.num_clips,
            motion_frames=command.motion.time_step_total,
            start_from_beginning_probability=command.cfg.start_from_beginning_probability,
            sources=sources,
            runtime_environment={key: os.environ.get(key) for key in
                                 ('CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        )

    def _save(self):
        rows = {label: dict(**row, ms_per_step=row['seconds'] * 1000 / self.steps,
                           exclusive_ms_per_step=row['exclusive_seconds'] * 1000 / self.steps)
                for label, row in sorted(self.stats.items(), key=lambda item: -item[1]['seconds'])}
        report = dict(
            metadata=self._metadata(), warmup_steps=self.warmup_steps, steps_per_window=self.steps,
            baseline_step_ms=self.baseline_seconds * 1000 / self.steps,
            profiled_step_ms=self.profiled_seconds * 1000 / self.steps, stages=rows,
            note='Environment steps only; policy inference and PPO are outside these timers. '
                 'CUDA stage synchronization changes overlap. Stages nest: do not sum inclusive times. '
                 'The baseline window precedes the profiled window, so robot states can differ.',
        )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(report, indent=2) + '\n')
        print(f'\n[PROFILE] Environment timing saved to {self.output_path}', flush=True)
        metadata = report['metadata']
        print(f'[PROFILE] {metadata["gpu"] or metadata["device"]}; '
              f'{metadata["num_envs"]} environments, {metadata["motion_clips"]} clips; '
              f'dt={metadata["physics_dt"]}, decimation={metadata["decimation"]}; '
              f'GUI={metadata["gui"]}, RTX sensors={metadata["rtx_sensors"]}', flush=True)
        print(f'[PROFILE] Baseline {report["baseline_step_ms"]:.2f} ms/step; '
              f'with stage timing {report["profiled_step_ms"]:.2f} ms/step', flush=True)
        for name, row in rows.items():
            print(f'[PROFILE] {name}: {row["ms_per_step"]:.2f} ms/step inclusive, '
                  f'{row["exclusive_ms_per_step"]:.2f} ms/step exclusive', flush=True)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    cli_args.update_reference_cfg(env_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    if args_cli.distributed:
        agent_cfg.seed += app_launcher.global_rank
        env_cfg.sim.device = f'cuda:{app_launcher.local_rank}'
    else:
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.seed = agent_cfg.seed
    # Keep PPO, rollout storage and simulation on the same device.
    agent_cfg.device = env_cfg.sim.device

    import pathlib

    registry_name = args_cli.registry_name
    if args_cli.motion_file:
        motion_path = pathlib.Path(args_cli.motion_file).expanduser().resolve()
        if not motion_path.exists():
            raise FileNotFoundError(f"Converted motion source not found: {motion_path}")
    else:
        import wandb

        if ":" not in registry_name:
            registry_name += ":latest"
        artifact = wandb.Api().artifact(registry_name)
        motion_path = pathlib.Path(artifact.download()) / "motion.npz"
    env_cfg.commands.motion.motion_file = str(motion_path)
    if args_cli.start_from_beginning_probability is not None:
        env_cfg.commands.motion.start_from_beginning_probability = args_cli.start_from_beginning_probability
    if motion_path.is_dir() and not getattr(env_cfg.commands.motion.class_type, 'supports_motion_library', False):
        raise ValueError(f'--motion_dir is not supported by {args_cli.task}')

    if hasattr(env_cfg.actions, 'wbc_force'):
        if hasattr(env_cfg, 'physical_reward'):
            print('[FORCE2 rewards] physical contact/movement/balance/load rates; '
                  'Huber error tails; failure is a fixed one-time cost', flush=True)
            for name in ('contact_shape', 'ground_movement', 'balance', 'unwanted_load', 'failure'):
                print(f'[FORCE2 rewards] {name}: weight={getattr(env_cfg.rewards, name).weight}', flush=True)
        elif hasattr(env_cfg, 'force_reward_rate'):
            print(f'[FORCE rewards] fixed running rate={env_cfg.force_reward_rate:.8g} points/s; '
                  'independent of clip length; failure weight is a fraction of full-clip alive reward', flush=True)
        for name in ('sole_point_tracking', 'grounded_corner_velocity', 'com_tracking', 'swing_force', 'swing_clearance',
                     'false_zero', 'failure_termination'):
            term = getattr(env_cfg.rewards, name, None)
            if term is not None:
                loss = f'position_loss={term.func.position_loss}, ' if hasattr(term.func, 'position_loss') else ''
                print(f'[FORCE rewards] {name}: {loss}'
                      f'weight={term.weight}, params={term.params}', flush=True)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video and (not args_cli.distributed or app_launcher.global_rank == 0):
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # create runner from rsl-rl
    runner_class = OnPolicyRunner
    if getattr(agent_cfg, 'learner', None) in ('hybrid_mpo', 'search_distill'):
        from whole_body_tracking.utils.force_learning_runner import ForceLearningRunner
        runner_class = ForceLearningRunner
    runner = runner_class(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, registry_name=registry_name
    )
    from whole_body_tracking.utils.force_training_runtime import disable_unused_force_episode_logs
    if disable_unused_force_episode_logs(env.unwrapped):
        print('[FORCE] Skipping discarded legacy episode telemetry; rollout metrics remain enabled.', flush=True)
    # The runner broadcasts rank 0's directory after NCCL initialization.
    log_dir = runner.log_dir
    if args_cli.profile_env_steps:
        filename = (f'performance_profile_rank{runner.gpu_global_rank}.json'
                    if args_cli.distributed else 'performance_profile.json')
        EnvStepProfiler(env.unwrapped, pathlib.Path(log_dir) / filename, steps=args_cli.profile_env_steps)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = (get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
                       if not runner.disable_logs else None)
        if args_cli.distributed:
            paths = [resume_path]
            torch.distributed.broadcast_object_list(paths, src=0)
            resume_path = paths[0]
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    if not runner.disable_logs:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        print(f'[INFO] {runner.gpu_world_size} GPU process(es), {env.num_envs} environments per process, '
              f'{env.num_envs * runner.gpu_world_size} total environments')
    #dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    #dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    # FORCE randomizes motion phase directly. Randomizing an unrelated timeout
    # counter would truncate some of the frame-zero monitoring episodes.
    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations,
                     init_at_random_ep_len=not hasattr(env.unwrapped, '_wbc_force_metrics'))
    finally:
        # Isaac shutdown can bypass Python's exit handlers. Finish the logger
        # explicitly so queued W&B history and TensorBoard events reach disk.
        try:
            if runner.writer is not None:
                if hasattr(runner.writer, 'stop'):
                    runner.writer.stop()
                runner.writer.close()
        finally:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        simulation_app.close()

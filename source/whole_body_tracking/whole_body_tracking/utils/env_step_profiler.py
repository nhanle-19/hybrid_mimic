"""Bounded startup wall-time profiling of IsaacLab environment steps."""

from collections import defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import time

import torch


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

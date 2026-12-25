"""Learning, terminal boundaries, search supervision and inference without Isaac Sim."""
import copy
import os
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/whole_body_tracking/whole_body_tracking'
PACKAGE = 'force_learning_test_utils'
package = ModuleType(PACKAGE)
package.__path__ = [str(SOURCE/'utils')]
sys.modules[PACKAGE] = package
from force_learning_test_utils.force_learning_core import (HybridCapPolicy, ReplayBuffer, NStepTransitions,
                                                         caps_pattern, pattern_bits)
from force_learning_test_utils.force_mpo import HybridMPO
from force_learning_test_utils.force_search import SearchDistillation, SequenceCEM
from force_learning_test_utils.force_learning_runner import ForceLearningRunner, observation_pair
from force_learning_test_utils import force_learning_core as core

torch.set_num_threads(1)


def config(method='hybrid_mpo'):
    path = SOURCE/'tasks/tracking/config/t1_wbc_force_learning/agents/runner_cfg.py'
    spec = importlib.util.spec_from_file_location('force_learning_config_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = (module.ForceMPORunnerCfg() if method == 'hybrid_mpo' else module.ForceSearchRunnerCfg()).to_dict()
    cfg['policy']['hidden_dims'] = [32, 32]
    cfg['algorithm'].update(batch_size=64, replay_capacity=2048, updates_per_iteration=4)
    cfg.update(logger='tensorboard', num_steps_per_env=5, save_interval=10, save_replay=True)
    if method == 'hybrid_mpo':
        cfg['algorithm'].update(critic_hidden_dims=[32, 32], warmup_transitions=1,
                                action_samples=12, target_samples=2)
    else:
        cfg['algorithm'].update(candidates=16, elites=4, horizon=8, chunk_steps=2, rounds=3)
    return cfg


def observations(n=32):
    obs = torch.randn(n, 12)
    obs[:, -9:-1] = pattern_bits(torch.full((n,), 240))*.4
    obs[:, -1] = 1.
    return obs


def test_hybrid_encoding_reset_repeat_and_checkpoint():
    torch.manual_seed(2)
    policy = HybridCapPolicy(12, hidden_dims=[16])
    obs = observations()
    with torch.no_grad():
        policy.actor.mode_head.weight.zero_()
        policy.actor.mode_head.bias[256] = 100
        sample = policy.actor.sample(obs, deterministic=True)
        assert (sample['pattern'] == 240).all()
        assert (sample['actions'][:, :4] == 0).all()
        assert ((sample['actions'][:, 4:] > .1) & (sample['actions'][:, 4:] < 1)).all()
        obs[:, -1] = 0
        sample = policy.actor.sample(obs, deterministic=True)
        assert (sample['mode'] != 256).all()
    clone = HybridCapPolicy(12, hidden_dims=[16])
    clone.load_state_dict(policy.state_dict())
    torch.testing.assert_close(policy(obs), clone(obs))


def test_n_step_does_not_bootstrap_into_reset_and_keeps_terminal_cost():
    returns = NStepTransitions(3, .5)
    obs = torch.zeros(2, 12)
    for t in range(3):
        result = returns.add(obs=obs+t, critic_obs=obs+t, caps=torch.zeros(2, 8),
                             reward=torch.tensor([[-5., 2., 100.][t], 1.]),
                             done=torch.tensor([t == 1, False]), next_obs=obs+t+1, next_critic_obs=obs+t+1)
    torch.testing.assert_close(result['reward'], torch.tensor([-4., 1.75]))
    torch.testing.assert_close(result['discount'], torch.tensor([0., .125]))
    assert (result['obs'] == 0).all() and (result['next_obs'] == 3).all()


@pytest.mark.parametrize('owned', [False, True])
def test_replay_keeps_snapshots_when_simulator_reuses_buffers(owned):
    cfg = config()
    alg = HybridMPO(12, 12, cfg['policy'], cfg['algorithm'], 'cpu')
    obs, reward = torch.zeros(2, 12), torch.zeros(2)
    for step in range(3):
        previous = obs.clone()
        obs.fill_(step+1)
        reward.fill_(step+1)
        alg.observe(state_is_owned=owned, obs=previous, critic_obs=previous.clone(), caps=torch.full((2, 8), .4),
                    reward=reward, done=torch.tensor([step == 1, False]), next_obs=obs, next_critic_obs=obs)
    obs.fill_(99)
    reward.fill_(99)
    assert (alg.replay.data['obs'][:2] == 0).all()
    assert (alg.replay.data['next_obs'][:2] == 3).all()
    torch.testing.assert_close(alg.replay.data['reward'][:2], torch.tensor([1+2*.99, 1+2*.99+3*.99**2]))
    torch.testing.assert_close(alg.replay.data['discount'][:2], torch.tensor([0., .99**3]))
    assert all('next_obs' not in item for item in alg.returns.pending)


def test_running_normalization_empty_updates_and_pooled_statistics():
    norm = core.RunningNorm(3)
    norm.update(torch.empty(0, 3))
    torch.testing.assert_close(norm.var, torch.ones(3))
    values = torch.randn(50, 3)
    norm.update(values[:10])
    norm.update(torch.empty(0, 3))
    norm.update(values[10:])
    torch.testing.assert_close(norm.mean, values.mean(0))
    torch.testing.assert_close(norm.var, values.var(0, unbiased=False))
    assert norm.count == 50


def test_gradient_buckets_preserve_averages_and_missing_gradients(monkeypatch):
    monkeypatch.setattr(core, 'distributed', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 2)
    calls = []
    def reduce(values):
        calls.append(values.numel())
        values.add_(4.)
    monkeypatch.setattr(torch.distributed, 'all_reduce', reduce)
    parameters = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3)),
                  torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))]
    parameters[0].grad, parameters[1].grad = torch.ones(2), torch.full((3,), 2.)
    core.average_gradients(iter(parameters))
    assert calls == [5, 1]
    torch.testing.assert_close(parameters[0].grad, torch.full((2,), 2.5))
    torch.testing.assert_close(parameters[1].grad, torch.full((3,), 3.))
    torch.testing.assert_close(parameters[2].grad, torch.full((1,), 2., dtype=torch.float64))


def test_replay_wraparound_and_roundtrip():
    replay = ReplayBuffer(5)
    replay.add(x=torch.arange(4)[:, None])
    replay.add(x=torch.arange(4, 8)[:, None])
    assert set(replay.data['x'].flatten().tolist()) == set(range(3, 8))
    state = replay.state_dict()
    restored = ReplayBuffer(5)
    restored.load_state_dict(state)
    replay.add(x=torch.zeros(1, 1, dtype=torch.long))
    assert set(restored.data['x'].flatten().tolist()) == set(range(3, 8))


def test_mpo_updates_actor_critic_duals_and_reloads():
    torch.manual_seed(5)
    cfg = config()
    alg = HybridMPO(12, 12, cfg['policy'], cfg['algorithm'], 'cpu')
    obs = observations(128)
    for _ in range(5):
        with torch.no_grad():
            sample = alg.policy.actor.sample(obs)
        reward = 3*(sample['caps'][:, 4:].mean(-1)-sample['caps'][:, :4].mean(-1))
        alg.observe(obs=obs, critic_obs=obs, caps=sample['caps'], reward=reward,
                    done=torch.ones(128, dtype=torch.bool), next_obs=obs, next_critic_obs=obs)
    initial_actor = copy.deepcopy(alg.policy.state_dict())
    initial_q = copy.deepcopy(alg.q.state_dict())
    metrics = [alg.update() for _ in range(60)]
    assert all(torch.isfinite(torch.tensor(list(item.values()))).all() for item in metrics)
    assert metrics[-1]['critic_loss'] < metrics[0]['critic_loss']
    assert not torch.equal(alg.policy.state_dict()['actor.mode_head.weight'], initial_actor['actor.mode_head.weight'])
    assert not torch.equal(alg.q.state_dict()['q1.0.weight'], initial_q['q1.0.weight'])
    assert not torch.equal(alg.log_duals, torch.zeros(4))
    restored = HybridMPO(12, 12, cfg['policy'], cfg['algorithm'], 'cpu')
    restored.load_state_dict(alg.state_dict(replay=True))
    torch.testing.assert_close(alg.policy(obs), restored.policy(obs))
    assert restored.replay.size == alg.replay.size
    assert len(restored.actor_optimizer.state) > 0


def test_cem_finds_temporal_patterns_then_student_learns_them():
    torch.manual_seed(7)
    cfg = config('search_distill')
    search = SequenceCEM(8, 64, 4, cfg['algorithm'], 'cpu')
    target = torch.tensor([15, 15, 240, 240])
    best = []
    for _ in range(8):
        modes, residual = search.sample()
        returns = (modes == target).float().sum(-1)-.01*residual.square().mean((-1, -2))
        search.update(modes, residual, returns)
        best.append(search.best_return.clone())
    assert all((later >= earlier).all() for earlier, later in zip(best, best[1:]))
    assert (search.best_modes == target).float().mean() > .95
    student = SearchDistillation(12, cfg['policy'], cfg['algorithm'], 'cpu')
    obs = observations(128)
    obs[:, -1] = 0
    pattern = torch.where(obs[:, 0] > 0, 240, 15)
    student.add_teacher(obs, pattern, torch.full((128, 8), .5))
    before = student.update()['distillation_loss']
    for _ in range(400):
        after = student.update()['distillation_loss']
    assert after < before*.6
    predicted = student.policy.actor.sample(obs, deterministic=True)['pattern']
    assert (predicted == pattern).float().mean() > .85


def test_mpo_learns_to_favor_a_rewarded_contact_pattern():
    torch.manual_seed(29)
    cfg = config()
    alg = HybridMPO(12, 12, cfg['policy'], cfg['algorithm'], 'cpu')
    obs = observations(256)
    obs[:, -1] = 0
    for _ in range(8):
        with torch.no_grad():
            sample = alg.policy.actor.sample(obs)
        reward = 3*(sample['caps'][:, 4:].mean(-1)-sample['caps'][:, :4].mean(-1))
        alg.observe(obs=obs, critic_obs=obs, caps=sample['caps'], reward=reward,
                    done=torch.ones(256, dtype=torch.bool), next_obs=obs, next_critic_obs=obs)
    with torch.no_grad():
        before = alg.policy.actor.distributions(obs)[0].probs[:, 240].mean()
    for _ in range(400):
        alg.update()
    with torch.no_grad():
        after = alg.policy.actor.distributions(obs)[0].probs[:, 240].mean()
    assert after > before+.15


def test_student_executes_learned_switches_with_its_own_action_memory():
    torch.manual_seed(31)
    cfg = config('search_distill')
    student = SearchDistillation(12, cfg['policy'], cfg['algorithm'], 'cpu')
    pattern = torch.tensor([15]*4+[240]*4)
    obs = torch.zeros(8, 12)
    obs[:, 0] = torch.arange(8)/7
    obs[1:, -9:-1] = pattern_bits(pattern[:-1])*.5
    obs[1:, -1] = 1
    student.policy.actor.normalizer.update(obs[:, :-9])
    student.add_teacher(obs, pattern, torch.zeros(8, 8))
    for _ in range(800):
        student.update()
    # Closed-loop rollout uses the student's previous caps, never teacher memory.
    state, predicted = torch.zeros(1, 12), []
    with torch.no_grad():
        for step in range(8):
            state[:, 0] = step/7
            sample = student.policy.actor.sample(state, deterministic=True)
            predicted.append(int(sample['pattern']))
            state[:, -9:-1], state[:, -1] = sample['caps'], 1.
    assert predicted == pattern.tolist()


def test_onnx_matches_torch_for_reset_and_repeat(tmp_path):
    from onnx.reference import ReferenceEvaluator
    policy = HybridCapPolicy(12, hidden_dims=[16]).actor.eval()
    obs = observations(1)
    path = tmp_path/'policy.onnx'
    torch.onnx.export(policy, obs, path, input_names=['obs'], output_names=['actions'], opset_version=11)
    session = ReferenceEvaluator(str(path))
    for valid in (0., 1.):
        obs[:, -1] = valid
        actual = torch.from_numpy(session.run(None, {'obs': obs.numpy()})[0])
        torch.testing.assert_close(actual, policy(obs).detach(), atol=1.e-6, rtol=1.e-5)


class ToyEnvironment:
    """A sequential cap-control task; resets after 5 steps to expose trace leakage."""
    def __init__(self, n=32):
        self.num_envs, self.num_actions, self.unwrapped = n, 8, self
        self.cfg = NS(actions=NS(wbc_force=NS(controller=NS(action_mapping='beta'),
                                             domain_randomization=False, state_noise=NS(enabled=False))),
                      observations=NS(policy=NS(enable_corruption=False)))
        self.observation_manager = NS(active_terms={'policy': ['state', 'previous_cap_memory']})
        self.motion = NS(time_step_total=40, clip_lengths=torch.tensor([40]), clip_starts=torch.tensor([0]))
        self.command = NS(motion=self.motion, clip_probabilities=torch.ones(1),
                          cfg=NS(pose_range={}, velocity_range={}, joint_position_range=(0., 0.),
                                 start_from_beginning_probability=.2),
                          set_search_frames=self.set_frames, set_sampling_iteration=lambda _: None,
                          log_force_sampling=lambda: None)
        self.command_manager = NS(get_term=lambda _: self.command)
        self._wbc_force_metrics = NS(drain=lambda **kwargs: {})
        self.frames = torch.zeros(n, dtype=torch.long)
        self.reset()

    def set_frames(self, frames):
        self.frames = frames.clone()

    def reset(self):
        self.t = torch.zeros(self.num_envs, dtype=torch.long)
        self.obs = torch.zeros(self.num_envs, 12)
        self.obs[:, 0] = self.frames/40
        return self.get_observations()

    def get_observations(self):
        return self.obs, {'observations': {'critic': self.obs}}

    def step(self, actions):
        caps = ((actions-.1)/.9).clamp(0, 1)
        reward = (caps[:, :4] == 0).float().mean(-1)-caps[:, :4].mean(-1)-(caps[:, 4:]-.5).square().mean(-1)
        self.t += 1
        done = self.t == 5
        self.obs[:, -9:-1], self.obs[:, -1] = caps, 1.
        self.obs[done, -9:] = 0.
        self.t[done] = 0
        return self.obs, reward, done, {'observations': {'critic': self.obs}}


@pytest.mark.parametrize('method', ['hybrid_mpo', 'search_distill'])
def test_runner_training_resume_and_task_rejection(tmp_path, method, monkeypatch):
    torch.manual_seed(11)
    cfg = config(method)
    cfg['save_interval'] = 1
    env = ToyEnvironment()
    runner = ForceLearningRunner(env, cfg, str(tmp_path))
    saved, original_save = [], runner.save
    def save(path, **kwargs):
        saved.append(Path(path).name)
        return original_save(path, **kwargs)
    monkeypatch.setattr(runner, 'save', save)
    runner.learn(2)
    assert saved == ['model_1.pt', 'model_2.pt']
    path = tmp_path/'model_2.pt'
    assert path.exists() and runner.alg.replay.size > 0
    obs, _ = observation_pair(env.get_observations())
    expected = runner.get_inference_policy()(obs).detach()
    inference = ForceLearningRunner(env, cfg)
    inference.load(path)
    torch.testing.assert_close(inference.get_inference_policy()(obs), expected)
    resumed = ForceLearningRunner(env, cfg, str(tmp_path/'resume'))
    resumed.load(path)
    assert resumed.current_learning_iteration == 2 and resumed.alg.replay.size == runner.alg.replay.size
    state = torch.load(path, weights_only=False)
    state['learner'] = 'wrong'
    torch.save(state, tmp_path/'wrong.pt')
    with pytest.raises(ValueError, match='Checkpoint learner'):
        inference.load(tmp_path/'wrong.pt')
    runner.writer.close()
    if method == 'search_distill':
        # Three post-reset steps per window are absent from the teacher replay.
        assert runner.alg.replay.size <= 2*2*5


def test_search_rejects_unpaired_noisy_configuration(tmp_path):
    env = ToyEnvironment()
    env.cfg.actions.wbc_force.state_noise.enabled = True
    with pytest.raises(ValueError, match='nominal physics'):
        ForceLearningRunner(env, config('search_distill'), str(tmp_path))


def distributed_worker(rank, rendezvous, destination, method):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE='2')
    torch.distributed.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(17+rank)
        runner = ForceLearningRunner(ToyEnvironment(), config(method), destination)
        runner.learn(2)
        modules = [runner.alg.policy]
        if method == 'hybrid_mpo':
            modules += [runner.alg.q, runner.alg.target_q, runner.alg.target_policy]
        values = torch.cat([tensor.detach().flatten().double() for module in modules
                            for tensor in module.state_dict().values()])
        states = [torch.empty_like(values), torch.empty_like(values)]
        torch.distributed.all_gather(states, values)
        torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
        if runner.writer is not None:
            runner.writer.close()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('method', ['hybrid_mpo', 'search_distill'])
def test_two_rank_updates_stay_identical(tmp_path, method):
    torch.multiprocessing.spawn(distributed_worker,
                               args=(str(tmp_path/'rendezvous'), str(tmp_path/'run'), method), nprocs=2, join=True)

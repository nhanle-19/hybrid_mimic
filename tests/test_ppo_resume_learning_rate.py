"""A resumed adaptive PPO update must match uninterrupted training."""
import ast
import copy
from pathlib import Path

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner

from test_force_ppo import make_ppo, fill


def runner_with_load(ppo):
    # Exercise the production override and real upstream checkpoint loader
    # without importing the simulator/exporter dependencies.
    path = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionOnPolicyRunner')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'load']
    namespace = {'OnPolicyRunner': OnPolicyRunner}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), namespace)
    runner = namespace['MotionOnPolicyRunner'].__new__(namespace['MotionOnPolicyRunner'])
    runner.alg = ppo
    runner.training_type = 'rl'
    runner.empirical_normalization = False
    return runner


def checkpoint(tmp_path, ppo):
    path = tmp_path / 'model.pt'
    torch.save(dict(model_state_dict=ppo.policy.state_dict(),
                    optimizer_state_dict=ppo.optimizer.state_dict(), iter=6000, infos=None), path)
    return path


def test_resume_matches_uninterrupted_adaptive_update(tmp_path):
    torch.manual_seed(42)
    original = make_ppo(schedule='adaptive', desired_kl=.01, learning_rate=2.25e-5)
    fill(original)
    original.update()  # Populate Adam state, including any adapted rate.
    path = checkpoint(tmp_path, original)
    resumed = make_ppo(schedule='adaptive', desired_kl=.01, learning_rate=.001)
    runner_with_load(resumed).load(str(path))
    assert resumed.learning_rate == original.learning_rate
    torch.manual_seed(43)
    fill(original)
    resumed.storage = copy.deepcopy(original.storage)
    torch.manual_seed(44)
    expected = original.update()
    torch.manual_seed(44)
    actual = resumed.update()
    assert actual == pytest.approx(expected, abs=1e-7)
    assert resumed.learning_rate == original.learning_rate
    for name, value in original.policy.state_dict().items():
        torch.testing.assert_close(resumed.policy.state_dict()[name], value, rtol=0, atol=1e-7)


def test_weights_only_load_keeps_requested_learning_rate(tmp_path):
    saved = make_ppo(learning_rate=2.25e-5)
    resumed = make_ppo(learning_rate=.001)
    runner_with_load(resumed).load(str(checkpoint(tmp_path, saved)), load_optimizer=False)
    assert resumed.learning_rate == .001
    assert resumed.optimizer.param_groups[0]['lr'] == .001


def test_fixed_schedule_can_restore_zero_learning_rate(tmp_path):
    saved = make_ppo(schedule='fixed', learning_rate=0.)
    resumed = make_ppo(schedule='fixed', learning_rate=.001)
    runner_with_load(resumed).load(str(checkpoint(tmp_path, saved)))
    assert resumed.learning_rate == resumed.optimizer.param_groups[0]['lr'] == 0.

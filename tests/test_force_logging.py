"""Keep useful curves and batch W&B without contacting the service."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter


ROOT = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'
spec = importlib.util.spec_from_file_location('force_logging_test', ROOT/'utils/force_logging.py')
logging = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logging)


def test_wandb_batches_scalars_and_preserves_tensorboard_steps(tmp_path, monkeypatch):
    def init(self, log_dir, **kwargs):
        SummaryWriter.__init__(self, log_dir)
        self.name_map = {'Train/mean_reward/time': 'Train/mean_reward_time'}
    monkeypatch.setattr(logging.WandbSummaryWriter, '__init__', init)
    batches = []
    monkeypatch.setattr(logging.wandb, 'log', lambda data, **kw: batches.append((dict(data), kw)))
    writer = logging.BatchedWandbSummaryWriter(log_dir=str(tmp_path))
    writer.add_scalar('Rewards/contact_shape', 2., 7)
    writer.add_scalar('Loss/value_function', .1, 7)
    assert batches == []
    writer.flush_scalars()
    assert batches == [({'Rewards/contact_shape': 2., 'Loss/value_function': .1}, {'step': 7, 'commit': True})]
    writer.add_scalar('Train/mean_reward/time', 3., 8)
    writer.add_scalar('Rewards/contact_shape', 4., 9)  # Advancing the step flushes the prior one.
    writer.close()  # The last step must not be lost.
    assert [kw['step'] for _, kw in batches] == [7, 8, 9]
    assert batches[1][0] == {'Train/mean_reward_time': 3.}
    events = EventAccumulator(str(tmp_path)).Reload()
    assert [(event.step, event.value) for event in events.Scalars('Rewards/contact_shape')] == [(7, 2.), (9, 4.)]


def test_compact_runner_keeps_rewards_and_policy_health_and_drops_wbc_details():
    tree = ast.parse((ROOT/'utils/my_on_policy_runner.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionOnPolicyRunner')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'log']
    class Parent:
        def log(self, locs, width, pad):
            assert locs['ep_infos'] == []
            self.writer.add_scalar('Loss/value_function', .5, locs['it'])
            self.writer.add_scalar('Perf/learning_time', .2, locs['it'])
    namespace = dict(OnPolicyRunner=Parent, compact_force2_metrics=logging.compact_force2_metrics)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<compact_runner>', 'exec'), namespace)
    runner = namespace['MotionOnPolicyRunner']()
    runner.compact_logging = True
    values = {'WBCForce/'+key: float(i) for i, key in enumerate(logging.FORCE2_METRICS)}
    values.update({'WBCForce/Sampling/Motion/test/probability_percent': 50.,
                   'WBCForce/Policy/left_corner_0_noise_std': 1., 'DomainRandomization/mass_min': 20.})
    runner.env = NS(unwrapped=NS(_wbc_force_metrics=NS(drain=lambda: values)))
    written, flushed = {}, []
    runner.writer = NS(add_scalar=lambda name, value, step: written.update({name: value}),
                       flush_scalars=lambda: flushed.append(True))
    runner.log({'it': 20, 'ep_infos': [{'discarded': 7.}]})
    assert set(written) == set(logging.FORCE2_METRICS.values()) | {'Loss/value_function', 'Perf/learning_time'}
    assert all(not name.startswith(('WBC', 'DomainRandomization')) for name in written)
    assert flushed == [True]

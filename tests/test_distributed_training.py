"""Check distributed statistics against one pooled batch, without Isaac Sim."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.modules import EmpiricalNormalization


UTILS = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/utils'


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, UTILS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        helpers = load_module('distributed_training')
        metrics_module = load_module('wbc_force_learning')
        normalizer = helpers.DistributedEmpiricalNormalization([2], until=100)
        reference = EmpiricalNormalization([2], until=100)
        # Unequal sample counts and strongly different means catch averaging
        # rank means/variances instead of pooling the underlying observations.
        batches = [torch.tensor([[1., 3.], [2., 8.], [7., -1.]]), torch.tensor([[20., 40.]])]
        for offset in (0., 5., -7.):
            expected = reference(torch.cat(batches) + offset)
            with torch.inference_mode():
                actual = normalizer(batches[rank] + offset)
            start = 0 if rank == 0 else 3
            torch.testing.assert_close(actual, expected[start:start+len(batches[rank])])
            for name, value in reference.state_dict().items():
                torch.testing.assert_close(normalizer.state_dict()[name], value)
        # Checkpoint compatibility in both directions; eval performs no collective.
        restored = helpers.DistributedEmpiricalNormalization([2], until=100)
        restored.load_state_dict(reference.state_dict())
        restored.eval()
        normalizer.eval()
        torch.testing.assert_close(restored(batches[rank]), normalizer(batches[rank]))
        reference.load_state_dict(normalizer.state_dict())
        normalizer.train()
        normalizer.until = normalizer.count.item()
        before = helpers.state_fingerprint({'normalizer': normalizer})
        normalizer(batches[rank])
        assert before == helpers.state_fingerprint({'normalizer': normalizer})

        raw = batches[rank].reshape(-1, 1)
        pooled = torch.cat(batches).reshape(-1, 1)
        actual = helpers.normalize_global_advantages(raw)
        torch.testing.assert_close(actual, (raw - pooled.mean()) / (pooled.std() + 1e-8))

        metrics = metrics_module.ForceMetrics()
        metrics.mean('success', torch.full((9 if rank == 0 else 1,), 100. if rank == 0 else 0.))
        metrics.count('episodes', torch.ones(9 if rank == 0 else 1))
        metrics.mean(f'clip_{rank}', torch.tensor([float(rank)]))
        metrics.mean('empty', torch.ones(2), torch.zeros(2, dtype=torch.bool))
        assert metrics.drain(distributed=True, device='cpu') == {
            'WBCForce/success': 90., 'WBCForce/episodes': 10., 'WBCForce/clip_0': 0., 'WBCForce/clip_1': 1.}
        # One completely empty rank must still participate in the collective.
        if rank == 1:
            metrics.count('only_rank_1', torch.ones(3))
        assert metrics.drain(distributed=True, device='cpu') == {'WBCForce/only_rank_1': 3.}
        assert metrics.drain(distributed=True, device='cpu') == {}
    finally:
        dist.destroy_process_group()


def test_two_process_normalization_and_weighted_metrics(tmp_path):
    mp.spawn(distributed_worker, args=((tmp_path / 'rendezvous').as_uri(),), nprocs=2, join=True)

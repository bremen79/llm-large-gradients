"""Check the native replay accumulator against independent per-window gradients on two CPU ranks."""
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from clipping_replay import gradients, measure_full_validation, window_sums


class ToyLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1., -.5]))
        self.bias = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, inputs, targets):
        return (inputs @ self.weight + self.bias - targets).square().sum()


def check_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = ToyLoss()
        samples = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2) / 8
        samples[0].zero_()
        targets = torch.tensor([[0., 0., 0.], [1., -1., .5], [3., 8., -7.], [2., 0., 3.]])
        params = list(model.parameters())
        per_window = []
        for inputs, labels in zip(samples, targets):
            derivs = torch.autograd.grad(model(inputs, labels) / labels.numel(), params)
            per_window.append(torch.cat([grad.flatten() for grad in derivs]))
        vectors = torch.stack(per_window)
        norms = vectors.norm(dim=1)
        cap = 2.
        assert norms[0] == 0 and 0 < norms[1] < cap and norms[3] > cap

        local = (samples.chunk(2)[rank], targets.chunk(2)[rank])
        gradients(model, local, microbatch=1)
        native = torch.cat([p.grad.flatten() for p in params]).clone()
        for threshold in (math.inf, cap):
            loss, magnitudes = window_sums(model, local, threshold, collect=True)
            dist.all_reduce(loss)
            torch.testing.assert_close(loss, model(samples, targets).detach())
            torch.testing.assert_close(torch.tensor(magnitudes), norms)
            # The optimizer takes the sum of token losses; the cap uses the mean.
            weights = (threshold / norms.clamp_min(1e-12)).clamp_max(1.)
            expected = targets.shape[1] * (vectors * weights[:, None]).sum(0)
            actual = torch.cat([p.grad.flatten() for p in params])
            torch.testing.assert_close(actual, expected)
            if math.isinf(threshold):
                torch.testing.assert_close(actual, native)
    finally:
        dist.destroy_process_group()


class ReplayTests(unittest.TestCase):
    def test_native_units_and_clipping_across_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            mp.spawn(check_rank, args=(rendezvous,), nprocs=2)

    def test_full_validation_schedule(self):
        for mode in ("raw", "seq_once"):
            self.assertTrue(all(measure_full_validation(mode, lag, 20) for lag in range(20)))
        measured = [lag for lag in range(20) if measure_full_validation("seq_p95_once", lag, 20)]
        self.assertEqual(measured, [0, 1, 2, 19])
        self.assertFalse(measure_full_validation("raw_fixed", 0, 20))
        for mode in ("raw", "seq_once", "seq_p95_once", "batch_once"):
            self.assertTrue(all(measure_full_validation(mode, lag, 20, dense=True) for lag in range(20)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

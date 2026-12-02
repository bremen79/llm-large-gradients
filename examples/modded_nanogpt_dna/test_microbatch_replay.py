"""Check microbatch clipping against independently differentiated group means."""
import math
import unittest

import torch

from microbatch_replay import microbatch_gradients, spread_order
from test_clipping_replay import ToyLoss


class MicrobatchTests(unittest.TestCase):
    def test_spread_is_a_permutation_and_changes_only_23_pairs(self):
        order = spread_order()
        self.assertEqual(sorted(order), list(range(512)))
        self.assertEqual([order[i] for i in order], list(range(512)))
        self.assertEqual(sum(i != v for i, v in enumerate(order)), 46)
        destinations = [i for i, old in enumerate(order) if 219 <= old < 245]
        self.assertEqual(len(destinations), 26)
        self.assertEqual(len({d // 16 for d in destinations}), 26)
        self.assertTrue(all(i % 16 == v % 16 for i, v in enumerate(order)))

    def test_sum_units_grouping_and_partial_group(self):
        model = ToyLoss()
        x = torch.arange(30, dtype=torch.float32).reshape(5, 3, 2) / 8
        y = torch.tensor([[0., 0., 0.], [1., -1., .5], [3., 8., -7.], [2., 0., 3.], [0., 1., 3.]])
        params = list(model.parameters())
        for size in (1, 2, 5):
            groups = list(zip(x.split(size), y.split(size), strict=True))
            means = [torch.autograd.grad(model(a,b) / b.numel(), params) for a,b in groups]
            reference = [torch.cat([g.flatten() for g in row]) for row in means]
            norms = torch.stack([v.norm() for v in reference])
            for cap in (0., 2., math.inf):
                loss, measured = microbatch_gradients(model, (x,y), size, cap, collect=True)
                weights = (cap / norms.clamp_min(1e-20)).clamp_max(1.)
                expected = sum(b.numel() * w * v for (_,b),w,v in zip(groups,weights,reference,strict=True))
                torch.testing.assert_close(torch.tensor(measured),norms)
                torch.testing.assert_close(torch.cat([p.grad.flatten() for p in params]),expected)
                torch.testing.assert_close(loss,model(x,y).detach())


if __name__ == "__main__":
    unittest.main()

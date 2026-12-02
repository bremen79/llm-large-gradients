"""Verify all trainable tensors against independently clipped single-sequence gradients."""
import unittest
import torch
from native import GPT
from bk_clip import bookkeeping_sums
from clipping_replay import calibration_norms, window_sums


class BookkeepingTest(unittest.TestCase):
    def test_against_autograd(self):
        torch.manual_seed(17)
        model = GPT(29, 1, 128).double()
        # Include repeated IDs within and across sequences, plus a partial final microbatch.
        tokens = torch.tensor([[1,1,2,1],[2,1,2,1],[3,4,5,6],[1,1,1,1],[7,6,6,5]])
        targets = (tokens + 1) % 29
        grads = []
        for i in range(len(tokens)):
            loss = model(tokens[i:i+1], targets[i:i+1])
            grads.append(torch.autograd.grad(loss, list(model.parameters())))
        norms = torch.stack([sum(g.square().sum() for g in row).sqrt()/tokens.size(1) for row in grads])
        cap = norms.median().item()
        for backend in ("bk", "bk-ghost-head"):
            calibrated = calibration_norms(model, (tokens, targets), backend, 3)
            torch.testing.assert_close(torch.tensor(calibrated, dtype=torch.float64), norms, rtol=3e-6, atol=1e-7)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
        for threshold in (0.0, cap, float("inf")):
            coeff = (threshold / norms).clamp_max(1)
            for ghost in (True, False):
                _, found = window_sums(model, (tokens, targets), threshold, micro=3,
                                       backend="bk-ghost-head" if ghost else "bk", collect=True)
                torch.testing.assert_close(torch.tensor(found, dtype=torch.float64), norms, rtol=3e-6, atol=1e-7)
                for j,(name,p) in enumerate(model.named_parameters()):
                    ref = sum(w * row[j] for w,row in zip(coeff,grads))
                    torch.testing.assert_close(p.grad, ref, rtol=8e-5, atol=2e-6, msg=name)
                    self.assertTrue(p.requires_grad)
    def test_reject_tied_parameters(self):
        model = GPT(29, 1, 128).double()
        model.proj.weight = model.embed.weight
        x = torch.tensor([[1,2,1]])
        with self.assertRaisesRegex(ValueError, "tied"):
            bookkeeping_sums(model, (x,x), 1)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_reject_reused_layer(self):
        model = GPT(29, 2, 128).double()
        model.blocks[1].attn.q = model.blocks[0].attn.q
        x = torch.tensor([[1, 2, 1]])
        with self.assertRaisesRegex(ValueError, "reused layer"):
            window_sums(model, (x,x), 1, backend="bk")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


if __name__=="__main__":
    unittest.main()

"""Exact-in-real-arithmetic per-sequence clipping for the untied native GPT.

Bu et al. (ICML 2023): retain each layer's activations and output adjoints
from one batched backward. Use direct per-example products or token Gram
matrices for the large output projection, and coalesce repeated embeddings.
"""
import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F

from native import Linear, RMSNorm


def softcap_loss(logits, targets):
    logits = logits.float()
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")


def row_energy(x):
    return x.to(torch.float64 if x.dtype == torch.float64 else torch.float32).square().sum(1)


def weighted_add(acc, rows, weights):
    acc.add_((rows.to(acc.dtype) * weights[:, None]).sum(0))


def gain_rows(x, delta):
    normalized = F.rms_norm(x, (x.shape[-1],))
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    return (normalized.to(dtype) * delta.to(dtype)).sum(1).to(x.dtype)


fast_loss = torch.compile(softcap_loss, dynamic=False)
fast_energy = torch.compile(row_energy, dynamic=True)
fast_add = torch.compile(weighted_add, dynamic=True)
fast_gains = torch.compile(gain_rows, dynamic=True)


def mm32(x, y):
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
        return torch.bmm(x, y, out_dtype=torch.float32)
    return torch.bmm(x, y)


@contextmanager
def parameter_tape(model):
    """Request activation adjoints only. Restore original grad flags and hooks on exit."""
    records, handles = [], []
    params = list(model.parameters())
    if any(not p.requires_grad for p in params):
        raise ValueError("This replay expects the fully trainable native model")
    seen = set()
    def record(module, inputs, output):
        if isinstance(module, torch.nn.Embedding):
            output = output.requires_grad_()
        records.append((module, inputs[0], output))
        return output

    try:
        for module in model.modules():
            own = list(module.parameters(recurse=False))
            if not own:
                continue
            if not isinstance(module, (Linear, RMSNorm, torch.nn.Embedding)) or any(id(p) in seen for p in own):
                raise ValueError("Unsupported parameter type or tied parameter")
            seen.update(id(p) for p in own)
            handles.append(module.register_forward_hook(record))
        for p in params:
            p.requires_grad_(False)
        yield records
    finally:
        for h in handles:
            h.remove()
        for p in params:
            p.requires_grad_(True)


def microbatch(model, tokens, targets, sums, cap, records, ghost_head):
    """Compute a single per-window weight from the full parameter gradient."""
    b, length = tokens.shape
    cuda = tokens.is_cuda
    dtype = torch.float64 if model.proj.weight.dtype == torch.float64 else torch.float32
    x = model.norm1(model.embed(tokens))
    for block in model.blocks:
        x = block(x)
    logits = model.proj(model.norm2(x))
    if len({id(layer) for layer, _, _ in records}) != len(records):
        raise ValueError("A reused layer needs its gradient contributions combined before clipping")
    loss = (fast_loss if cuda else softcap_loss)(logits, targets)
    adjoints = torch.autograd.grad(loss, [y for _, _, y in records])
    rows = []
    embedding = head = None
    sqnorm = torch.zeros(b, device=tokens.device, dtype=dtype)

    def add(param, per_example):
        flat = per_example.reshape(b, -1)
        sqnorm.add_((fast_energy if cuda else row_energy)(flat))
        if sums is not None:
            rows.append((param, flat))

    for (layer, a, _), dy in zip(records, adjoints, strict=True):
        a, dy = a.detach(), dy.detach()
        if isinstance(layer, Linear):
            add(layer.bias, dy.sum(1))
            if ghost_head and layer is model.proj:
                # ||D' A||_F^2 = <A A', D D'>. Cross-token terms are essential.
                ga = mm32(a, a.transpose(1, 2))
                gd = mm32(dy, dy.transpose(1, 2))
                sqnorm.add_((ga * gd).sum((1, 2)).clamp_min_(0))
                head = (layer.weight, a, dy)
            else:
                add(layer.weight, torch.bmm(dy.transpose(1, 2), a))
        elif isinstance(layer, RMSNorm):
            add(layer.gains, (fast_gains if cuda else gain_rows)(a, dy))
        else:
            # Sum the adjoints of repeated token IDs before taking the norm.
            ids, order = a.long().sort(dim=1)
            segment = F.pad((ids[:, 1:] != ids[:, :-1]).long().cumsum(1), (1, 0))
            index = segment[..., None].expand_as(dy)
            grouped = torch.zeros_like(dy, dtype=dtype).scatter_add_(
                1, index, dy.gather(1, order[..., None].expand_as(dy)).to(dtype))
            grouped = grouped.to(dy.dtype)
            sqnorm.add_((fast_energy if cuda else row_energy)(grouped.flatten(1)))
            # Padded unused slots carry a zero gradient.
            locations = torch.zeros_like(ids).scatter_(1, segment, ids)
            embedding = (layer.weight, locations, grouped)
    records.clear()
    norms = sqnorm.sqrt() / length
    if sums is None:
        return loss.detach(), norms
    if math.isinf(cap):
        weights = torch.ones_like(norms)
    else:
        weights = torch.where(norms > cap, cap / norms.clamp_min(torch.finfo(dtype).tiny), 1.0)
    for param, values in rows:
        (fast_add if cuda else weighted_add)(sums[param].view(-1), values, weights)
    param, ids, grouped = embedding
    scaled = grouped.to(dtype) * weights[:, None, None]
    sums[param].index_add_(0, ids.flatten(), scaled.flatten(0, 1))
    if head is not None:
        param, a, dy = head
        # Scale the narrower factor before the final dense contraction.
        weighted = (a.to(dtype) * weights[:, None, None]).to(a.dtype)
        left, right = dy.flatten(0, 1).T, weighted.flatten(0, 1)
        update = mm32(left.unsqueeze(0), right.unsqueeze(0)).squeeze(0)
        sums[param].add_(update)
    return loss.detach(), norms


def bookkeeping_sums(model, batch, cap, micro=8, ghost_head=False, collect=False, norms_only=False):
    """With norms_only, return the local norms and skip the parameter-gradient update."""
    if not cap >= 0 or micro < 1:
        raise ValueError("A nonnegative cap and positive microbatch size are required")
    x, y = batch
    if x.ndim != 2 or x.shape != y.shape or not x.numel():
        raise ValueError("Expected equal, nonempty matrices of full sequences")
    dtype = torch.float64 if model.proj.weight.dtype == torch.float64 else torch.float32
    sums = None if norms_only else {p: torch.zeros_like(p, dtype=dtype) for p in model.parameters()}
    norms = []
    loss = torch.zeros((), device=x.device)
    with parameter_tape(model) as records:
        for start in range(0, len(x), micro):
            v, n = microbatch(model, x[start:start+micro], y[start:start+micro], sums, cap, records, ghost_head)
            loss += v
            norms.append(n)
    norms = torch.cat(norms)
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Invalid per-sequence gradient norm")
    if sums is not None:
        for p, grad in sums.items():
            if dist.is_initialized():
                dist.all_reduce(grad)
            p.grad = grad.to(p.dtype)
    return loss, norms.cpu().tolist() if collect or norms_only else []

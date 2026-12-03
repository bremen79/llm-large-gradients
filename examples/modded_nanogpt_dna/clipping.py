"""Exact-in-real-arithmetic per-sequence clipping for the untied native GPT.

Bu et al. (ICML 2023): retain each layer's activations and output adjoints
from one batched backward. Use direct per-example products and coalesce repeated embedding indices.
"""
import math
import hashlib
import numpy as np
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


def microbatch(model, tokens, targets, sums, cap, records):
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
    embedding = None
    sqnorm = torch.zeros(b, device=tokens.device, dtype=dtype)

    def add(param, per_example):
        flat = per_example.reshape(b, -1)
        sqnorm.add_((fast_energy if cuda else row_energy)(flat))
        rows.append((param, flat))

    for (layer, a, _), dy in zip(records, adjoints, strict=True):
        a, dy = a.detach(), dy.detach()
        if isinstance(layer, Linear):
            add(layer.bias, dy.sum(1))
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
    if math.isinf(cap):
        weights = torch.ones_like(norms)
    else:
        weights = torch.where(norms > cap, cap / norms.clamp_min(torch.finfo(dtype).tiny), 1.0)
    for param, values in rows:
        (fast_add if cuda else weighted_add)(sums[param].view(-1), values, weights)
    param, ids, grouped = embedding
    scaled = grouped.to(dtype) * weights[:, None, None]
    sums[param].index_add_(0, ids.flatten(), scaled.flatten(0, 1))
    return loss.detach(), norms


def sequence_gradients(model, batch, cap, micro=16):
    """Clip each window by its mean-loss norm; return native summed-token gradients."""
    if not cap >= 0 or micro < 1:
        raise ValueError("A nonnegative cap and positive microbatch size are required")
    x, y = batch
    if x.ndim != 2 or x.shape != y.shape or not x.numel():
        raise ValueError("Expected equal, nonempty matrices of full sequences")
    dtype = torch.float64 if model.proj.weight.dtype == torch.float64 else torch.float32
    sums = {p: torch.zeros_like(p, dtype=dtype) for p in model.parameters()}
    norms = []
    loss = torch.zeros((), device=x.device)
    with parameter_tape(model) as records:
        for start in range(0, len(x), micro):
            v, n = microbatch(model, x[start:start+micro], y[start:start+micro], sums, cap, records)
            loss += v
            norms.append(n)
    norms = torch.cat(norms)
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Invalid per-sequence gradient norm")
    for p, grad in sums.items():
        if dist.is_initialized():
            dist.all_reduce(grad)
        p.grad = grad.to(p.dtype)
    return loss, gather_norms(norms)


SEQUENCE_CAP = 1.075
MICROBATCH_CAP = 0.2919550225138664
MICROBATCH_WINDOWS = 16


def gather_norms(norms):
    local = norms.detach().cpu().tolist()
    if not dist.is_initialized():
        return local
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, local)
    return [value for part in parts for value in part]


def microbatch_gradients(model, batch, cap, micro=MICROBATCH_WINDOWS):
    """Apply one clipping weight to each GPU microbatch before accumulation."""
    x, y = batch
    params, accumulated, norms = list(model.parameters()), None, []
    loss = torch.zeros((), device=x.device)
    for inputs, targets in zip(x.split(micro), y.split(micro), strict=True):
        model.zero_grad(set_to_none=True)
        value = model(inputs, targets)
        value.backward()
        grads = [p.grad.detach() for p in params]
        dtype = torch.float64 if grads[0].dtype == torch.float64 else torch.float32
        sizes = torch._foreach_norm(grads, 2, dtype=dtype)
        norm = torch.linalg.vector_norm(torch.stack(sizes)) / targets.numel()
        weight = (cap / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1)
        torch._foreach_mul_(grads, weight)
        if accumulated is None:
            accumulated = grads
        else:
            torch._foreach_add_(accumulated, grads)
        loss += value.detach()
        norms.append(norm.detach())
    for p, total in zip(params, accumulated, strict=True):
        if dist.is_initialized():
            dist.all_reduce(total)
        p.grad = total
    return loss, gather_norms(torch.stack(norms))


def layout_orders():
    """The published packed, three shuffled and deliberately dispersed layouts."""
    orders = {"packed": np.arange(512)}
    for seed in (101, 202, 303):
        orders[str(seed)] = np.random.default_rng(seed).permutation(512)
    passage = range(219, 245)
    original_groups = sorted({i // MICROBATCH_WINDOWS for i in passage})
    keep = {next(i for i in passage if i // MICROBATCH_WINDOWS == g) for g in original_groups}
    move = [i for i in passage if i not in keep]
    available = [i for i in range(32) if i not in original_groups]
    chosen = [available[(2*i+1)*len(available)//(2*len(move))] for i in range(len(move))]
    spread = np.arange(512)
    for src, group in zip(move, chosen, strict=True):
        dest = group * MICROBATCH_WINDOWS + src % MICROBATCH_WINDOWS
        spread[src], spread[dest] = spread[dest], spread[src]
    orders["spread"] = spread
    return orders


def order_hash(order):
    return hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()


def report(output, rows, trigger_stats, baseline, elapsed):
    """Save the one combined comparison; no parameter or optimizer tensors."""
    import csv
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(r["layout"], r["method"], r["case"], r["update"]): r["validation_loss"]
              for r in rows}
    orders, combined, layouts = layout_orders(), [], {}
    for name, order in orders.items():
        series = []
        for update in range(2507, 2527):
            row = dict(layout=name, update=update)
            for method in ("ordinary", "microbatch", "sequence"):
                original = lookup[name, method, "dna", update]
                donor = lookup[name, method, "replaced", update]
                row.update({f"{method}_original": original, f"{method}_donor": donor,
                            f"{method}_excess": original - donor})
            series.append(row)
        combined.extend(series)
        peaks = {m: max(r[f"{m}_excess"] for r in series)
                 for m in ("ordinary", "sequence", "microbatch")}
        occupied = np.isin(order, np.arange(219, 245)).reshape(32, 16).any(1).sum()
        layouts[name] = dict(order_sha256=order_hash(order), occupied_groups=int(occupied),
            **{f"{m}_peak": value for m, value in peaks.items()},
            **{f"{m}_peak_reduction": 1 - peaks[m] / peaks["ordinary"]
               for m in ("sequence", "microbatch")},
            clipping=trigger_stats[name])
    with (output / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    summary = dict(sequence_cap=SEQUENCE_CAP, microbatch_cap=MICROBATCH_CAP,
        updates_per_branch=20, baseline_validation_loss=baseline,
        elapsed_seconds=elapsed, saved_checkpoints=0, layouts=layouts)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    spread = [r for r in combined if r["layout"] == "spread"]
    for method in ("ordinary", "sequence", "microbatch"):
        axes[0].plot([r["update"] for r in spread],
                     [r[f"{method}_excess"] for r in spread], label=method)
    axes[0].set(xlabel="Completed updates", ylabel="Excess validation loss (nats/token)",
                title="One passage window per group")
    axes[0].legend(fontsize=8)
    x = np.arange(len(layouts))
    for shift, method in ((-0.18, "sequence"), (0.18, "microbatch")):
        axes[1].bar(x + shift, [100*d[f"{method}_peak_reduction"] for d in layouts.values()],
                    width=0.36, label=method)
    axes[1].set_xticks(x, list(layouts))
    axes[1].set(ylabel="Reduction in peak excess loss (%)", xlabel="Trigger layout")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)

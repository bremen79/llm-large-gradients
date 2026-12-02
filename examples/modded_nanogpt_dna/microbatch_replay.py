"""Replay GPU microbatch clipping on the FineWeb trigger at update 2,507."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from benchmark_bk import gradient_metrics
from clipping_replay import restore, validation, window_sums
from data import BATCH, PROVENANCE, Batches
from native import GPT
from reproduce import gradients, initialize, set_learning_rate


def microbatch_gradients(model, batch, size, cap, collect=False):
    """Clip each local token-mean gradient. Return the global gradient in native sum units."""
    x, y = batch
    params = list(model.parameters())
    accumulated = None
    loss = torch.zeros((), device=x.device)
    norms = []
    for inputs, targets in zip(x.split(size), y.split(size), strict=True):
        model.zero_grad(set_to_none=True)
        value = model(inputs, targets)
        value.backward()
        grads = [p.grad.detach() for p in params]
        layer_norms = torch._foreach_norm(grads, 2, dtype=torch.float32)
        norm = torch.linalg.vector_norm(torch.stack(layer_norms)) / targets.numel()
        # A zero gradient gets unit weight for any positive threshold.
        weight = (cap / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1)
        torch._foreach_mul_(grads, weight)
        if accumulated is None:
            accumulated = grads
        else:
            torch._foreach_add_(accumulated, grads)
        loss += value.detach()
        if collect:
            norms.append(norm.detach())
    for p, total in zip(params, accumulated, strict=True):
        if dist.is_initialized():
            dist.all_reduce(total)
        p.grad = total
    if collect:
        local = torch.stack(norms)
        if dist.is_initialized():
            all_norms = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(all_norms, local)
            local = torch.cat(all_norms)
        return loss, local.tolist()
    return loss, []


def spread_order(size=16):
    """Place each of the 26 passage windows in its own group using 23 disjoint swaps."""
    if size != 16:
        raise ValueError("The controlled spread layout is defined for groups of 16")
    passage = range(219, 245)
    original_groups = sorted({index // size for index in passage})
    keep = {next(index for index in passage if index // size == group) for group in original_groups}
    move = [index for index in passage if index not in keep]
    available = [i for i in range(512 // size) if i not in original_groups]
    chosen = [available[(2*i+1)*len(available)//(2*len(move))] for i in range(len(move))]
    order = list(range(512))
    for src, group in zip(move, chosen, strict=True):
        dest = group * size + src % size
        order[src], order[dest] = order[dest], order[src]
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, choices=[8, 16], default=16)
    parser.add_argument("--arms", nargs="+", choices=["ordinary", "p95", "fixed1", "sequence"], required=True)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--layout", choices=["original", "spread"], default="original")
    parser.add_argument("--frozen-cap", type=float, help="Reuse this group-mean cap without recalibrating it")
    args = parser.parse_args()
    if args.frozen_cap is not None and not (math.isfinite(args.frozen_cap) and args.frozen_cap > 0):
        parser.error("--frozen-cap must be finite and positive")
    if args.layout == "spread" and (args.frozen_cap is None or args.size != 16):
        parser.error("Use --size 16 and the original layout's --frozen-cap for this comparison")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2 and len(set(args.arms)) == len(args.arms)
    torch.set_num_threads(2)
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(42)
    root, out, size = args.root, args.out, args.size
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, = (root / "replay-prefix").glob(f"*/2506-{rank}.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GPT(50304, 12, 768).cuda()
    model.compile(dynamic=False)
    opts = initialize(model)
    data = Batches(root / "fineweb")
    digest = hashlib.sha256(data.global_batch(2506)[0].tobytes()).hexdigest()
    assert digest == PROVENANCE["trigger"]["raw_uint16_sha256"]
    seq_cap = json.loads((root / "runs/replay-dense-01/replay/calibration.json").read_text())["sequence_p95"]

    def save(name, payload):
        if rank == 0:
            dest = out / name
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
            tmp.replace(dest)

    order = spread_order() if args.layout == "spread" else list(range(512))
    per_rank = 512 // world
    local_order = torch.tensor(order[rank*per_rank:(rank+1)*per_rank], device="cuda")

    def batch(index, replaced=False):
        if index == 2506 and args.layout == "spread":
            full = data.local_batch(index, 0, replaced=replaced, world_size=1)
            return tuple(t.index_select(0, local_order) for t in full)
        return data.local_batch(index, rank, replaced=replaced, world_size=world)

    def reset():
        restore(model, opts, state)

    def update(index):
        set_learning_rate(opts, index)
        for opt in opts:
            opt.step()
        model.zero_grad(set_to_none=True)

    reset()
    _, previous = microbatch_gradients(model, batch(2505), size, math.inf, collect=True)
    assert len(previous) == 512 // size and all(math.isfinite(v) for v in previous)
    previous_p95 = torch.tensor(previous, dtype=torch.float64).quantile(0.95).item()
    cap = previous_p95 if args.frozen_cap is None else args.frozen_cap
    save("layout.json", dict(layout=args.layout, indices=order,
                             passage_positions=[i for i,v in enumerate(order) if 219 <= v < 245],
                             effective_cap=cap, measured_previous_p95=previous_p95))
    save("config.json", dict(checkpoint=checkpoint.name.split("-")[0], seed=42, micro=size,
                             size_after_trigger=16, global_tokens=BATCH, arms=args.arms,
                             torch=torch.__version__, device=torch.cuda.get_device_name(), trigger_sha256=digest,
                             sequence_cap=seq_cap, previous_norms=previous, p95=previous_p95, effective_cap=cap, fixed_cap=1.0,
                             validation_tokens=10485760))

    def compute(arm, inputs, collect=False):
        if arm == "ordinary":
            return gradients(model, inputs, size), []
        if arm == "sequence":
            return window_sums(model, inputs, seq_cap, backend="bk", micro=16)
        return microbatch_gradients(model, inputs, size, cap if arm == "p95" else 1.0, collect)

    checks = []
    for replaced in [False, True]:
        inputs = batch(2506, replaced)
        reset()
        raw_loss = gradients(model, inputs, size)
        ref = [p.grad.detach().clone() for p in model.parameters()]
        reset()
        check_loss, norms = microbatch_gradients(model, inputs, size, math.inf, collect=True)
        metrics = gradient_metrics(list(model.parameters()), ref)
        assert len(norms) == len(previous) and all(math.isfinite(v) for v in norms)
        assert torch.equal(raw_loss, check_loss) and metrics["relative_error"] < 0.005, metrics
        checks.append(dict(replaced=replaced, norms=norms, no_clip_vs_native=metrics))
        del ref
    save("checks.json", checks)
    if rank == 0:
        print("CALIBRATION", size, cap, "clipped on trigger", sum(n > cap for n in checks[0]["norms"]), flush=True)

    if args.layout == "spread" and "p95" in args.arms:
        comparisons = []
        for replaced in (False, True):
            original = data.local_batch(2506, rank, replaced=replaced, world_size=world)
            dispersed = batch(2506, replaced)
            for arm in ("ordinary", "p95", "sequence"):
                reset()
                compute(arm, original)
                reference = [p.grad.detach().clone() for p in model.parameters()]
                reset()
                compute(arm, dispersed)
                comparisons.append(dict(replaced=replaced, arm=arm,
                                        **gradient_metrics(list(model.parameters()), reference)))
                del reference
        save("layout-gradients.json", comparisons)

    if args.timing:
        modes = ["ordinary", "p95"] + (["sequence"] if size == 16 else [])
        trial_rows = []
        cached = batch(2506)
        for repeat in range(-1, 5):
            for arm in (modes if repeat % 2 == 0 else list(reversed(modes))):
                reset()
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_time = time.perf_counter()
                loss, _ = compute(arm, cached)
                dist.all_reduce(loss)
                update(2506)
                torch.cuda.synchronize()
                stats = torch.tensor([time.perf_counter() - start_time, torch.cuda.max_memory_allocated() / 2**30],
                                     device="cuda", dtype=torch.float64)
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
                if repeat >= 0:
                    seconds, peak = stats.tolist()
                    trial_rows.append(dict(repeat=repeat, arm=arm, seconds=seconds, peak_gib=peak))
                    save("timing.json", trial_rows)
        if rank == 0:
            print("TIMED", size, len(trial_rows), flush=True)

    heldout = data.local_validation(rank, world)
    assert heldout[1].numel() * world == 10485760
    rows = []
    for arm in args.arms:
        for replaced in [False, True]:
            reset()
            for lag in range(20):
                index = 2506 + lag
                inputs = batch(index, replaced and lag == 0)
                if lag == 0:
                    loss, _ = compute(arm, inputs)
                else:
                    loss = gradients(model, inputs, 16)
                dist.all_reduce(loss)
                update(index)
                valid = validation(model, heldout, 16)
                assert math.isfinite(valid)
                rows.append(dict(arm=arm, replaced=replaced, lag=lag, validation=valid, training=loss.item()/BATCH))
                save("trajectories.json", rows)
                if rank == 0 and lag in (0, 9, 19):
                    print("VALIDATION", arm, replaced, lag, valid, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

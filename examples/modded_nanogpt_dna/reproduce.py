"""Train entry 6 from scratch; compare DNA/control continuations without saving weights."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import numpy as np

from data import BATCH, DEFAULT_DATA, PROVENANCE, Batches, save_dna, validate
from native import GPT, Muon


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def initialize(model):
    for name, p in model.named_parameters():
        if name.endswith("weight"):
            if "proj" in name:
                p.data.zero_()
            elif "embed" in name:
                p.data.normal_()
            else:
                p.data.normal_(std=0.33**0.5 / p.size(-1)**0.5)
        elif name.endswith("bias"):
            p.data.zero_()
        elif name.endswith("gains"):
            p.data.normal_(mean=1, std=0)
        else:
            raise ValueError(f"Uninitialized parameter: {name}")
    adam = torch.optim.AdamW(
        [dict(params=[model.embed.weight], lr=0.3),
         dict(params=[model.proj.weight], lr=1 / 320),
         dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],
        betas=(0.8, 0.95), eps=1e-10, weight_decay=0, fused=True
    )
    muon = Muon([p for p in model.blocks.parameters() if p.ndim >= 2], lr=0.025, weight_decay=0.025)
    optimizers = [adam, muon]
    assert {p for opt in optimizers for g in opt.param_groups for p in g["params"]} == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers


def set_learning_rate(optimizers, step):
    progress = step / 3375
    eta = 1.0 if progress < 0.3 else (1 - progress) / 0.7
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta


def gradients(model, batch, microbatch=64):
    inputs, targets = batch
    loss = torch.zeros((), device=inputs.device)
    # Keep 64-window microbatches and the full global batch on fewer GPUs.
    for i in range(0, len(inputs), microbatch):
        micro_loss = model(inputs[i : i + microbatch], targets[i : i + microbatch])
        micro_loss.backward()
        loss += micro_loss.detach()
    # Native optimizers consume SUMMED token gradients. Never rescale them here.
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    return loss.detach()


def gradient_rms(model):
    # Report the mean-token-loss gradient, before Muon modifies p.grad in place.
    squared = torch.stack([
        p.grad.detach().float().square().sum(dtype=torch.float64)
        for p in model.parameters()
    ]).sum()
    count = sum(p.numel() for p in model.parameters())
    return math.sqrt(squared.item() / count) / BATCH


@torch.no_grad()
def validation(model, batch, microbatch=64):
    model.eval()
    inputs, targets = batch
    loss = torch.zeros((), device="cuda")
    for i in range(0, len(inputs), microbatch):
        loss += model(inputs[i : i + microbatch], targets[i : i + microbatch])
    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
    model.train()
    return loss.item() / (20 * BATCH)


def describe(values):
    values = np.asarray(values)
    return dict(
        observations=len(values), mean=float(values.mean()), std=float(values.std()),
        minimum=float(values.min()), median=float(np.median(values)),
        p90=float(np.quantile(values, 0.9)), p95=float(np.quantile(values, 0.95)),
        p99=float(np.quantile(values, 0.99)), maximum=float(values.max()),
    )


def rms_statistics(rows):
    result = {}
    for case in ("prefix", "dna", "replaced"):
        selected = [r for r in rows if r["case"] == case]
        values = np.array([r["gradient_rms"] for r in selected])
        peak = selected[int(values.argmax())]
        result[case] = dict(describe(values), updates=len(selected), maximum_update=peak["update"])
    return result


def report(output, rows, baseline, elapsed, training_rows):
    dna = [r for r in rows if r["case"] == "dna"]
    control = [r for r in rows if r["case"] == "replaced"]
    peak = max(dna, key=lambda r: r["validation_loss"])
    recovery = next((r["update"] for r in dna if r["validation_loss"] <= baseline), None)
    summary = dict(
        baseline_validation_loss=baseline,
        initial_full_batch_rms_ratio=dna[0]["gradient_rms"] / control[0]["gradient_rms"],
        peak_dna_validation_loss=peak["validation_loss"],
        peak_dna_update=peak["update"],
        peak_above_baseline=peak["validation_loss"] - baseline,
        maximum_paired_validation_excess=max(a["validation_loss"] - b["validation_loss"] for a, b in zip(dna, control)),
        first_update_at_or_below_baseline=recovery,
        elapsed_seconds=elapsed,
        saved_checkpoints=0,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    statistics = dict(
        scope="Global mean-token-loss gradient RMS before each update, at evolving training weights. Prefix is shared by both branches; continuation statistics are separate.",
        statistics=rms_statistics(training_rows),
    )
    (output / "training-rms-statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")
    with (output / "measurements.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for label, series in [("Original DNA batch", dna), ("DNA windows replaced", control)]:
        steps = [r["update"] for r in series]
        axes[0].plot([2506] + steps, [baseline] + [r["validation_loss"] for r in series], label=label)
        axes[1].plot(steps, [r["gradient_rms"] for r in series], label=label)
    axes[0].axhline(baseline, color="gray", linestyle="--", linewidth=0.8)
    for ax, ylabel in zip(axes, ["Validation cross-entropy (nats/token)", "Full-batch gradient RMS (mean token loss)"]):
        ax.set(xlabel="Completed updates", ylabel=ylabel)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.legend(fontsize=8)
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    prefix = [r for r in training_rows if r["case"] == "prefix"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, metric, ylabel in zip(axes, ["gradient_rms", "training_loss"],
                                 ["Full-batch gradient RMS", "Training cross-entropy (nats/token)"]):
        ax.plot([r["update"] for r in prefix], [r[metric] for r in prefix], linewidth=0.6, label="Shared training prefix")
        for label, series in [("DNA", dna), ("Replacement", control)]:
            ax.plot([r["update"] for r in series], [r[metric] for r in series], label=label)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    axes[0].set_yscale("log")
    axes[1].set_xlabel("Completed updates")
    fig.tight_layout()
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


def state_hash(value):
    """Fingerprint the RAM branch state without serializing a checkpoint."""
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            h.update(str((str(v.dtype), tuple(v.shape))).encode())
            h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(v, dict):
            for key in sorted(v, key=repr):
                h.update(repr(key).encode())
                visit(v[key])
        elif isinstance(v, (tuple, list)):
            for item in v:
                visit(item)
        else:
            h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("runs/modded-nanogpt-dna"))
    parser.add_argument("--compare-clipping", action="store_true",
                        help="Run the published five-layout clipping comparison on two GPUs")
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size not in (1, 2, 4, 8):
        parser.error("Use torchrun with 1, 2, 4 or 8 CUDA GPUs")
    if args.compare_clipping and world_size != 2:
        parser.error("The recorded clipping comparison uses two GPUs and 16-window microbatches")
    microbatch = 16 if args.compare_clipping else 64
    if args.compare_clipping:
        import clipping
        torch._dynamo.config.recompile_limit = 64
        orders = clipping.layout_orders()
    torch.manual_seed(42)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    dist.barrier()
    rank = dist.get_rank()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        validate(args.data)
        files = ["native.py", "data.py", "reproduce.py", "provenance.json"]
        if args.compare_clipping:
            files.append("clipping.py")
        run = dict(
            recipe=PROVENANCE, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), world_size=world_size,
            microbatch_windows=microbatch,
            accumulation_steps=BATCH // (world_size * microbatch * PROVENANCE["sequence_length"]),
            source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files},
        )
        if args.compare_clipping:
            run["clipping_comparison"] = dict(sequence_cap=clipping.SEQUENCE_CAP,
                microbatch_cap=clipping.MICROBATCH_CAP,
                order_sha256={name: clipping.order_hash(order) for name, order in orders.items()})
        (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    dist.barrier()
    batches = Batches(args.data)
    if rank == 0:
        save_dna(batches, args.output)
    dist.barrier()
    val_batch = batches.local_validation(rank, world_size)
    model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)
    optimizers = initialize(model)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    started = time.perf_counter()
    log = (args.output / "progress.jsonl").open("w", buffering=1) if rank == 0 else None
    training_file = (args.output / "training.csv").open("w", buffering=1) if rank == 0 else None
    if rank == 0:
        fields = ["case", "update", "training_loss", "gradient_rms"]
        if args.compare_clipping:
            fields += ["layout", "method"]
        training_writer = csv.DictWriter(training_file, fieldnames=fields)
        training_writer.writeheader()
    training_rows = []

    def record(row):
        if rank == 0:
            log.write(json.dumps(row) + "\n")
            if "validation_loss" in row or row["update"] % 125 == 0:
                print(json.dumps(row), flush=True)

    def record_training(case, update, loss, rms, layout="prefix", method="ordinary"):
        row = dict(case=case, update=update, training_loss=loss.item() / BATCH, gradient_rms=rms)
        if args.compare_clipping:
            row.update(layout=layout, method=method)
        training_rows.append(row)
        if rank == 0:
            training_writer.writerow(row)
        return row

    for step in range(2507):
        if step % 125 == 0 or step == 2506:
            baseline = validation(model, val_batch, microbatch)
            record(dict(case="prefix", update=step, validation_loss=baseline, elapsed_seconds=time.perf_counter() - started))
        if step == 2506:
            break
        loss = gradients(model, batches.local_batch(step, rank, world_size=world_size), microbatch)
        rms = gradient_rms(model)
        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        record(record_training("prefix", step + 1, loss, rms))
        set_learning_rate(optimizers, step)
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)

    trigger, name, offset = batches.global_batch(2506)
    expected = PROVENANCE["trigger"]
    assert (name, offset) == (expected["shard"], expected["token_offset"])
    assert hashlib.sha256(trigger.tobytes()).hexdigest() == expected["raw_uint16_sha256"]
    # One in-memory branch point per rank, including the rank-owned Muon state.
    saved = cpu_copy(dict(model=model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers]))
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    if args.compare_clipping:
        local_hashes = dict(model=state_hash(saved["model"]),
            optimizers=state_hash(saved["optimizers"]), cpu_rng=state_hash(cpu_rng),
            cuda_rng=state_hash(cuda_rng.cpu()))
        hashes = [None] * world_size
        dist.all_gather_object(hashes, local_hashes)
        if rank == 0:
            run["branch_state_sha256_by_rank"] = hashes
            (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    rows = []
    experiments = [("packed", "ordinary", case, None) for case in ("dna", "replaced")]
    if args.compare_clipping:
        experiments = [(layout, method, case, order) for layout, order in orders.items()
                       for method in ("ordinary", "sequence", "microbatch")
                       for case in ("dna", "replaced")]
        trigger_stats = {name: {} for name in orders}
    for layout, method, case, order in experiments:
        model.load_state_dict(saved["model"])
        for opt, state in zip(optimizers, saved["optimizers"]):
            opt.load_state_dict(cpu_copy(state))
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        model.zero_grad(set_to_none=True)
        for step in range(2506, 2526):
            replaced = case == "replaced" and step == 2506
            if order is not None and step == 2506:
                full = batches.local_batch(step, 0, replaced=replaced, world_size=1)
                idx = torch.as_tensor(order, device=device)
                size = len(order) // world_size
                batch = tuple(t.index_select(0, idx)[rank*size:(rank+1)*size] for t in full)
            else:
                batch = batches.local_batch(step, rank, replaced=replaced, world_size=world_size)
            if step == 2506 and method != "ordinary":
                cap = clipping.SEQUENCE_CAP if method == "sequence" else clipping.MICROBATCH_CAP
                function = clipping.sequence_gradients if method == "sequence" else clipping.microbatch_gradients
                loss, norms = function(model, batch, cap, micro=microbatch)
                if not all(math.isfinite(v) for v in norms):
                    raise FloatingPointError("Invalid clipping norm")
                weights = np.minimum(1., cap / np.maximum(norms, np.finfo(float).tiny))
                window_weights = weights if method == "sequence" else np.repeat(weights, microbatch)
                stats = dict(clipped_units=int(np.count_nonzero(weights < 1)),
                    passage_mean_weight=float(window_weights[np.isin(order, np.arange(219, 245))].mean()))
                trigger_stats[layout].setdefault(method, {})[case] = stats
            else:
                loss = gradients(model, batch, microbatch)
            rms = gradient_rms(model)
            dist.all_reduce(loss, op=dist.ReduceOp.SUM)
            set_learning_rate(optimizers, step)
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
            row = record_training(case, step + 1, loss, rms, layout, method)
            row = dict(row, validation_loss=validation(model, val_batch, microbatch))
            rows.append(row)
            record(row)
    if rank == 0:
        log.close()
        training_file.close()
        elapsed = time.perf_counter() - started
        if args.compare_clipping:
            clipping.report(args.output, rows, trigger_stats, baseline, elapsed)
        else:
            report(args.output, rows, baseline, elapsed, training_rows)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

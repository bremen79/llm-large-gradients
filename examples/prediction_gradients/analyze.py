"""Stream prediction gradients and decompose the 1% periodic-payload batch effect."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import Engine, fingerprint
from data import digest, write
from models import model_arguments
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.compile(fullgraph=True)
def products(vector, reference):
    a, b = vector.double(), reference.double()
    return torch.stack((a.square().sum(), (a * b).sum()))


def gather(e, rows):
    if e.world == 1:
        return rows
    groups = [None] * e.world
    dist.all_gather_object(groups, rows)
    return [row for group in groups for row in group]


def shard(e, vector):
    if e.world == 1:
        return vector.clone()
    result = torch.empty(e.width, device=e.device)
    dist.reduce_scatter_tensor(result, vector)
    return result


def flat_gradient(e):
    if any(p.grad is None for p in e.parameters):
        raise RuntimeError("A trainable parameter has no gradient")
    torch.cat([p.grad.reshape(-1) for p in e.parameters], out=e.storage[: e.n])
    e.storage[e.n :].zero_()


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alignment(count, squared_sum, sum_norms, sum_squared_norms):
    """All inputs refer to unaveraged component gradients."""
    denominator = sum_norms**2 - sum_squared_norms
    return dict(
        components=count,
        norm_of_sum=math.sqrt(max(0, squared_sum)),
        sum_of_norms=sum_norms,
        sum_of_squared_norms=sum_squared_norms,
        rho=math.sqrt(max(0, squared_sum)) / sum_norms,
        squared_norm_vs_random_signs=squared_sum / sum_squared_norms,
        norm_weighted_pairwise_cosine=(squared_sum - sum_squared_norms) / denominator
        if denominator > 0 else None,
    )


def prediction_window(e, row, name, output, positions):
    summary_path = output / f"{name}.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text())
        assert prior["input_sha256"] == digest(row)
        return prior
    started = time.monotonic()
    count = min(positions or e.length, e.length)
    ids = torch.as_tensor(row.astype(np.int64), device=e.device)[None]
    logits = e.model(ids[:, :-1], use_cache=False).logits
    losses = F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten(), reduction="none")
    e.model.zero_grad(set_to_none=True)
    losses[:count].mean().backward(retain_graph=True)
    flat_gradient(e)
    reference = e.storage.clone()
    reference_squared = products(reference[: e.n], reference[: e.n])[0].item()
    accumulated = torch.zeros_like(e.storage)
    season = torch.zeros_like(e.storage) if name == "payload" else None
    records = []
    for step, position in enumerate(range(e.rank, count, e.world)):
        e.model.zero_grad(set_to_none=True)
        losses[position].backward(retain_graph=True)
        flat_gradient(e)
        norm_squared, dot = products(e.storage[: e.n], reference[: e.n]).tolist()
        if not math.isfinite(norm_squared) or norm_squared <= 0:
            raise RuntimeError(f"Invalid gradient at prediction {position}")
        accumulated.add_(e.storage, alpha=1 / count)
        target = int(row[position + 1])
        if season is not None and target == e.pattern[0]:
            season.add_(e.storage, alpha=1 / count)
        records.append(dict(
            position=position, context_tokens=position + 1,
            target_id=target, target=e.tokenizer.decode([target], clean_up_tokenization_spaces=False),
            loss=losses[position].item(), gradient_norm=math.sqrt(norm_squared),
            gradient_rms=math.sqrt(norm_squared / e.n),
            cosine_with_window=dot / math.sqrt(norm_squared * reference_squared),
            signed_squared_window_norm_contribution=dot / (count * reference_squared),
        ))
        if step % 128 == 0 and not e.rank:
            print("PREDICTIONS", name, min((step + 1) * e.world, count), "/", count,
                  "seconds", round(time.monotonic() - started, 1), flush=True)
    del logits, losses
    e.model.zero_grad(set_to_none=True)
    mean = shard(e, accumulated)
    del accumulated
    left, right = e.rank * e.width, (e.rank + 1) * e.width
    reference_shard = reference[left:right]
    reconstructed_squared = e.norm(mean)
    linearity_error = math.sqrt(e.norm(mean - reference_shard) / reference_squared)
    rows = sorted(gather(e, records), key=lambda r: r["position"])
    norms = np.array([r["gradient_norm"] for r in rows])
    result = dict(
        name=name, input_sha256=digest(row), measured_predictions=count,
        targets_per_window=e.length, all_predictions=count == e.length,
        mean_loss=float(np.mean([r["loss"] for r in rows])),
        window_gradient_rms=math.sqrt(reference_squared / e.n),
        reconstructed_gradient_rms=math.sqrt(reconstructed_squared / e.n),
        relative_gradient_reconstruction_error=linearity_error,
        signed_contributions_sum=sum(r["signed_squared_window_norm_contribution"] for r in rows),
        alignment=alignment(count, count**2 * reconstructed_squared,
                            float(norms.sum()), float(np.square(norms).sum())),
        individual_gradient_rms=dict(minimum=float(norms.min() / math.sqrt(e.n)),
            median=float(np.median(norms) / math.sqrt(e.n)), maximum=float(norms.max() / math.sqrt(e.n))),
        top_one_percent_squared_gradient_share=float(np.square(np.sort(norms)[-math.ceil(count / 100):]).sum() / np.square(norms).sum()),
        maximum_gradient_position=rows[int(norms.argmax())]["position"],
        seconds=time.monotonic() - started,
    )
    if season is not None:
        season_shard = shard(e, season)
        del season
        # The EOS gradient remains in the last prediction's owning rank buffer.
        has_eos = count == e.length and int(row[-1]) == e.eos
        if not has_eos or e.rank != (count - 1) % e.world:
            e.storage.zero_()
        eos = shard(e, e.storage) / count
        than = mean - season_shard - eos
        season_squared, than_squared = e.norm(season_shard), e.norm(than)
        cross = e.sum_scalar(products(season_shard, than)[1].item())
        result["payload_target_groups"] = dict(
            season_count=sum(r["target_id"] == e.pattern[0] for r in rows),
            than_count=sum(r["target_id"] == e.pattern[1] for r in rows),
            eos_count=int(has_eos),
            cosine_between_season_and_than_sums=cross / math.sqrt(season_squared * than_squared),
            season_contribution_norm=math.sqrt(season_squared),
            than_contribution_norm=math.sqrt(than_squared), eos_contribution_norm=math.sqrt(e.norm(eos)),
        )
        del season_shard, than, eos
    del reference, mean
    if not e.rank:
        csv_file(output / f"{name}.csv", rows)
        write(summary_path, result)
        print("WINDOW_COMPLETE", name, json.dumps(result), flush=True)
    if e.world > 1:
        dist.barrier()
    return result


def batches(e, args, payload):
    p = e.plan(1)
    e.storage.zero_()
    payload_loss = e.grad_add(payload, e.storage, 1)
    payload_gradient = e.storage.clone()
    prior_rows = list(csv.DictReader(Path("pythia-1b-results/all-results.csv").open()))
    results = []
    for index in args.batches:
        path = args.output / f"batch-{index:02d}.json"
        clean = e.data(index)
        if path.exists():
            results.append(json.loads(path.read_text()))
            continue
        started = time.monotonic()
        total, removed = torch.zeros_like(e.storage), torch.zeros_like(e.storage)
        records = []
        for i in range(e.rank, e.batch, e.world):
            e.storage.zero_()
            loss = e.grad_add(clean[i], e.storage, 1)
            norm_squared = products(e.storage[: e.n], e.storage[: e.n])[0].item()
            total.add_(e.storage, alpha=1 / e.batch)
            if i < p["changed"]:
                removed.add_(e.storage, alpha=1 / e.batch)
            records.append(dict(window=i, loss=loss, gradient_rms=math.sqrt(norm_squared / e.n)))
        original, replaced = shard(e, total), shard(e, removed)
        del total, removed
        retained = original - replaced
        partial = e.layout.partial(clean, e.payload_ids, p, e.eos)
        e.storage.zero_()
        tail_loss = e.grad_add(partial, e.storage, 1 / e.batch) if not e.rank else 0.0
        addition = shard(e, e.storage)
        left, right = e.rank * e.width, (e.rank + 1) * e.width
        addition.add_(payload_gradient[left:right], alpha=p["full"] / e.batch)
        injected = retained + addition
        original_sq, retained_sq, payload_sq, injected_sq = (
            e.norm(v) for v in (original, retained, addition, injected)
        )
        cross = e.sum_scalar(products(retained, addition)[1].item())
        rows = sorted(gather(e, records), key=lambda r: r["window"])
        norms = np.array([r["gradient_rms"] * math.sqrt(e.n) for r in rows])
        ratio = math.sqrt(injected_sq / original_sq)
        prior = next(r for r in prior_rows if int(r["batch_index"]) == index
                     and r["scenario"] == "common" and int(r["percent"]) == 1)
        relative_difference = abs(ratio / float(prior["rms_ratio"]) - 1)
        if relative_difference > 1e-3:
            raise RuntimeError(f"Published full-batch ratio mismatch: {relative_difference}")
        modified = clean.copy()
        modified[: p["full"]] = payload
        if p["tail"]:
            modified[p["full"]] = partial
        assert digest(modified) == prior["injected_batch_sha256"]
        result = dict(
            batch_index=index, clean_batch_sha256=digest(clean), injection=p,
            injected_batch_sha256=digest(modified), mean_loss=float(np.mean([r["loss"] for r in rows])),
            clean_gradient_rms=math.sqrt(original_sq / e.n),
            injected_gradient_rms=math.sqrt(injected_sq / e.n), rms_ratio=ratio,
            published_ratio=float(prior["rms_ratio"]), relative_ratio_difference=relative_difference,
            alignment=alignment(e.batch, e.batch**2 * original_sq,
                                float(norms.sum()), float(np.square(norms).sum())),
            decomposition=dict(retained_squared_norm=retained_sq, payload_squared_norm=payload_sq,
                twice_cross_term=2 * cross, injected_squared_norm=injected_sq,
                cosine_retained_payload=cross / math.sqrt(retained_sq * payload_sq)),
            payload_window_loss=payload_loss, partial_weighted_loss=e.sum_scalar(tail_loss),
            seconds=time.monotonic() - started,
        )
        if not e.rank:
            csv_file(args.output / f"batch-{index:02d}-windows.csv", rows)
            write(path, result)
            print("BATCH_COMPLETE", json.dumps(result), flush=True)
        results.append(result)
        del original, replaced, retained, addition, injected
    del payload_gradient
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--payload-manifest", type=Path, default=Path("pythia-1b-results/payloads/manifest.json"))
    parser.add_argument("--batches", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--window-index", type=int, default=0)
    parser.add_argument("--positions", type=int, help="Pilot: analyze only the first N predictions, retaining full context")
    parser.add_argument("--phase", choices=["all", "tokens", "batches"], default="all")
    args = parser.parse_args()
    if args.model != "1b" or args.positions is not None and args.positions < 2:
        parser.error("This analysis uses the published Pythia 1B payload; positions must be >=2")
    e = Engine(args)
    manifest = json.loads(args.payload_manifest.read_text())
    assert manifest["model_state"] == e.before
    e.pattern = manifest["payloads"]["common"]["pattern"]
    e.payload_ids = np.tile(np.resize(e.pattern, e.length - 1), math.ceil(e.plan(10)["content"] / (e.length - 1)))[:e.plan(10)["content"]].astype(np.uint32)
    assert digest(e.payload_ids) == manifest["payloads"]["common"]["token_sha256"]
    payload = e.layout.full_rows(e.payload_ids, e.eos)[0]
    config = dict(**e.metadata, arguments={k: str(v) for k,v in vars(args).items()},
        pattern=e.pattern, decoded_pattern=manifest["payloads"]["common"]["decoded_pattern"],
        payload_input_sha256=digest(payload),
        source_sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                       for f in [str(Path(__file__).relative_to(Path.cwd())), "core.py", "models.py", "data.py"]})
    config_path = args.output / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, "Resume configuration differs"
    elif not e.rank:
        write(config_path, config)
    windows, full_batches = [], []
    if args.phase in ("all", "tokens"):
        windows.append(prediction_window(e, payload, "payload", args.output, args.positions))
        for index in args.batches:
            row = e.data(index)[args.window_index]
            windows.append(prediction_window(e, row, f"clean-{index:02d}", args.output, args.positions))
    if args.phase in ("all", "batches"):
        full_batches = batches(e, args, payload)
    e.finish()
    if not e.rank:
        write(args.output / "summary.json", dict(config=config, windows=windows, batches=full_batches,
            state_unchanged=True, checkpoints_saved=0, gradient_vectors_saved=0))
        print("COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()

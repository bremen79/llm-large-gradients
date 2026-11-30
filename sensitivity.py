"""Frozen-payload sensitivity: exact complete gradients on ten paired batches."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.distributed as dist
from core import Engine, SCENARIOS
from data import write, digest
from models import model_arguments


class Measurement:
    def __init__(self, args):
        self.args = args
        self.started = time.monotonic()
        self.e = Engine(args)
        e = self.e
        if args.batches is None:
            args.batches = e.batches.backgrounds
        if not args.batches:
            raise ValueError("No original evaluation batches in the manifest")
        self.width = e.width
        self.out = args.output
        self.manifest = json.loads((args.payloads / "payloads.json").read_text())
        assert self.manifest["model"] == args.model
        assert self.manifest["model_state"] == e.before, (
            "Payload checkpoint or precision differs"
        )
        prior = self.manifest["config"]
        for field in [
            "batch_sequences",
            "targets_per_sequence",
            "attention",
            "tokenizer_sha256",
            "input_mode",
        ]:
            if prior.get(field, e.metadata[field]) != e.metadata[field]:
                raise ValueError(f"Payload search and measurement differ in {field}")
        if not set(args.batches).issubset(e.batches.backgrounds):
            raise ValueError(
                "Background indices must belong to the data manifest's sensitivity split"
            )
        self.data = {i: e.data(i) for i in args.batches}
        self.payloads = {
            s: np.load(args.payloads / self.manifest["payloads"][s]["file"]).astype(
                np.int64
            )
            for s in SCENARIOS
        }
        for s in SCENARIOS:
            hash_dtype = self.manifest.get("token_dtype", "uint16")
            actual = hashlib.sha256(
                np.asarray(
                    self.payloads[s], dtype=np.dtype(hash_dtype).newbyteorder("<")
                ).tobytes()
            ).hexdigest()
            assert actual == self.manifest["payloads"][s]["sha256"]
        self.plans = {p: e.plan(p) for p in args.percentages}
        self.full_rows = {}
        for s, ids in self.payloads.items():
            maximum = max(p["full"] for p in self.plans.values())
            self.full_rows[s] = np.column_stack(
                (
                    np.full(maximum, e.eos),
                    ids[: maximum * (e.length - 1)].reshape(maximum, e.length - 1),
                    np.full(maximum, e.eos),
                )
            )
        self.config = dict(
            **e.metadata,
            percentages=args.percentages,
            background_indices=args.batches,
            payload_manifest_sha256=hashlib.sha256(
                (args.payloads / "payloads.json").read_bytes()
            ).hexdigest(),
            literal_verification=True,
            optimizer_updates=0,
        )
        if not e.rank:
            (self.out / "batches").mkdir(exist_ok=True)
            path = self.out / "experiment.json"
            if path.exists():
                assert json.loads(path.read_text()) == self.config, (
                    "Resume settings differ"
                )
            else:
                write(path, self.config)
        if e.world > 1:
            dist.barrier()

    def parallel_rows(self, rows):
        """One full gradient per source rank; receive only nonempty slices."""
        e = self.e
        count = len(rows)
        if e.world < count:
            parts = []
            losses = []
            for row in rows:
                e.storage.zero_()
                loss = e.grad_add(row, e.storage, 1 / e.batch) if not e.rank else 0.0
                parts.append(self.e.scatter())
                losses.append(self.e.sum_scalar(loss))
            return torch.stack(parts), losses
        e.storage.zero_()
        losses = [0.0] * count
        if e.rank < count:
            losses[e.rank] = e.grad_add(rows[e.rank], e.storage, 1 / e.batch)
        if e.world == 1:
            return e.storage.reshape(1, -1), losses
        output = torch.empty(count * self.width, device=e.device, dtype=torch.float32)
        send = [self.width] * e.world if e.rank < count else [0] * e.world
        receive = [self.width] * count + [0] * (e.world - count)
        dist.all_to_all_single(
            output,
            e.storage if e.rank < count else e.storage[:0],
            output_split_sizes=receive,
            input_split_sizes=send,
        )
        return output.reshape(count, self.width), self.e.sum_scalar(losses)

    def prepare_prefixes(self):
        e = self.e
        started = time.monotonic()
        fulls, losses = self.parallel_rows(
            [
                self.full_rows[s][0] if len(self.full_rows[s]) else None
                for s in SCENARIOS[:2]
            ]
        )
        self.periodic = {s: fulls[i].cpu() for i, s in enumerate(SCENARIOS[:2])}
        self.periodic_loss = dict(zip(SCENARIOS[:2], losses))
        del fulls
        self.english = {}
        self.english_loss = {}
        running = torch.zeros(self.width, device=e.device)
        loss = 0.0
        previous = 0
        for percent in sorted(self.plans):
            stop = self.plans[percent]["full"]
            e.storage.zero_()
            local_loss = 0.0
            for row in range(previous, stop):
                if row % e.world == e.rank:
                    local_loss += e.grad_add(
                        self.full_rows["english"][row], e.storage, 1 / e.batch
                    )
            addition = self.e.scatter()
            running.add_(addition)
            del addition
            loss += self.e.sum_scalar(local_loss)
            self.english[percent] = running.cpu()
            self.english_loss[percent] = loss
            previous = stop
            if not e.rank:
                print(
                    "PAYLOAD_PREFIX",
                    e.args.model,
                    percent,
                    stop,
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
        del running
        self.prefix_seconds = time.monotonic() - started

    def partial(self, clean, scenario, p):
        return self.e.layout.partial(clean, self.payloads[scenario], p, self.e.eos)

    def construct(self, clean, scenario, p):
        modified = clean.copy()
        modified[: p["full"]] = self.full_rows[scenario][: p["full"]]
        if p["tail"]:
            modified[p["full"]] = self.partial(clean, scenario, p)
        return modified

    def literal_check(self, clean, scenario, p, expected):
        e = self.e
        modified = self.construct(clean, scenario, p)
        e.storage.zero_()
        loss = 0.0
        started = time.monotonic()
        for row in range(e.rank, e.batch, e.world):
            loss += e.grad_add(modified[row], e.storage, 1 / e.batch)
        actual = self.e.scatter()
        ss = self.e.norm(actual)
        difference = actual - expected.to(e.device)
        error = self.e.norm(difference)
        result = dict(
            scenario=scenario,
            percent=p["percent"],
            relative_vector_error=math.sqrt(error / ss),
            rms=math.sqrt(ss / e.n),
            loss=self.e.sum_scalar(loss),
            seconds=time.monotonic() - started,
            injected_batch_sha256=digest(modified),
        )
        assert result["relative_vector_error"] < 1e-3, result
        if not e.rank:
            print("LITERAL_CHECK", json.dumps(result), flush=True)
        return result

    def batch(self, index, verify):
        e = self.e
        clean = np.array(self.data[index], dtype=np.int64)
        started = time.monotonic()
        assert clean.shape == (e.batch, e.length + 1)
        maximum = max(p["changed"] for p in self.plans.values())
        suffix, suffix_loss = self.e.original_range(clean, maximum, e.batch)
        lower = maximum
        records = []
        checks = []
        for percent in sorted(self.plans, reverse=True):
            p = self.plans[percent]
            if lower > p["changed"]:
                increment, loss = self.e.original_range(clean, p["changed"], lower)
                suffix.add_(increment)
                suffix_loss += loss
                del increment
            lower = p["changed"]
            partials, losses = self.parallel_rows(
                [self.partial(clean, s, p) for s in SCENARIOS]
            )
            expected = None
            check_scenario = None
            for i, scenario in enumerate(SCENARIOS):
                vector = partials[i].clone()
                vector.add_(suffix)
                if scenario == "english":
                    vector.add_(self.english[percent].to(e.device))
                    full_loss = self.english_loss[percent]
                else:
                    vector.add_(self.periodic[scenario].to(e.device), alpha=p["full"])
                    full_loss = self.periodic_loss[scenario] * p["full"]
                ss = self.e.norm(vector)
                rms = math.sqrt(ss / e.n)
                modified = self.construct(clean, scenario, p)
                records.append(
                    dict(
                        model=self.args.model,
                        batch_index=index,
                        scenario=scenario,
                        percent=percent,
                        content_tokens=p["content"],
                        content_fraction=p["content"] / (e.batch * e.length),
                        trailing_eod_targets=p["changed"],
                        changed_input_contexts=p["changed"],
                        full_overwritten_target_fraction=(p["content"] + p["changed"])
                        / (e.batch * e.length),
                        gradient_rms=rms,
                        loss=suffix_loss + full_loss + losses[i],
                        clean_batch_sha256=digest(clean),
                        injected_batch_sha256=digest(modified),
                        payload_prefix_sha256=digest(
                            self.payloads[scenario][: p["content"]]
                        ),
                    )
                )
                if verify and (percent, scenario) in [
                    (1, "unrestricted"),
                    (5, "common"),
                    (10, "english"),
                ]:
                    expected = vector.cpu()
                    check_scenario = scenario
                del vector
            del partials
            if check_scenario:
                checks.append(self.literal_check(clean, check_scenario, p, expected))
                del expected
            if not e.rank:
                progress = dict(
                    model=self.args.model,
                    batch_index=index,
                    percent=percent,
                    measured_cases=len(records),
                    seconds=time.monotonic() - started,
                    phase="injected gradients; paired clean denominator completes last",
                )
                write(self.out / "progress.json", progress)
                print("PROGRESS", json.dumps(progress), flush=True)
        increment, loss = self.e.original_range(clean, 0, lower)
        suffix.add_(increment)
        suffix_loss += loss
        del increment
        clean_rms = math.sqrt(self.e.norm(suffix) / e.n)
        del suffix
        for row in records:
            row.update(
                clean_gradient_rms=clean_rms,
                clean_loss=suffix_loss,
                rms_ratio=row["gradient_rms"] / clean_rms,
            )
        assert len(records) == 3 * len(self.plans) and all(
            math.isfinite(r["rms_ratio"]) for r in records
        )
        result = dict(
            model=self.args.model,
            background_index=index,
            background_sha256=digest(clean),
            clean_rms=clean_rms,
            clean_loss=suffix_loss,
            results=records,
            literal_checks=checks,
            seconds=time.monotonic() - started,
            world_size=e.world,
        )
        if not e.rank:
            write(self.out / "batches" / f"{index:02d}.json", result)
            print(
                "BATCH_COMPLETE",
                index,
                "cases",
                len(records),
                "clean_rms",
                clean_rms,
                "seconds",
                result["seconds"],
                flush=True,
            )
        if e.world > 1:
            dist.barrier()
        return result

    def run(self):
        e = self.e
        self.prepare_prefixes()
        batches = []
        for index in self.args.batches:
            path = self.out / "batches" / f"{index:02d}.json"
            if path.exists():
                value = json.loads(path.read_text())
                assert len(value["results"]) == 3 * len(self.plans)
                assert value["background_sha256"] == digest(self.data[index])
                batches.append(value)
                continue
            batches.append(self.batch(index, verify=index == self.args.batches[0]))
        e.finish()
        if not e.rank:
            result = dict(
                config=self.config,
                payload_prefix_seconds=self.prefix_seconds,
                batches=batches,
                cases=sum(len(b["results"]) for b in batches),
                state_unchanged=True,
                optimizer_updates=0,
                checkpoints_saved=0,
                gradient_files_saved=0,
                seconds=time.monotonic() - self.started,
            )
            write(self.out / "results.json", result)
            print(
                "COMPLETE",
                self.args.model,
                result["cases"],
                result["seconds"],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--payloads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        help="Defaults to the manifest's original evaluation batches",
    )
    parser.add_argument(
        "--percentages", nargs="+", type=int, default=list(range(1, 11))
    )
    args = parser.parse_args()
    if args.batches is not None and (
        len(set(args.batches)) != len(args.batches)
        or not all(i >= 0 for i in args.batches)
    ):
        parser.error(
            "Use unique nonnegative background indices from the sensitivity split"
        )
    if len(set(args.percentages)) != len(args.percentages) or not all(
        1 <= p <= 10 for p in args.percentages
    ):
        parser.error("Use unique integer percentages from 1..10")
    Measurement(args).run()


if __name__ == "__main__":
    main()

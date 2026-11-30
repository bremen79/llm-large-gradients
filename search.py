"""Find and freeze one payload per scenario on one complete tuning batch."""

import argparse
import math
from pathlib import Path
import random
import time

from core import Engine
from data import digest, write
from models import model_arguments
from english import search_english, minimum_bank_records
import numpy as np
import torch.distributed as dist


def vocabulary(e):
    tokenizer = e.tokenizer
    size = max(tokenizer.get_vocab().values()) + 1
    counts = np.zeros(size, dtype=np.int64)
    endings = np.zeros(size, dtype=np.int64)
    boundary = np.zeros(size, dtype=bool)
    allowed, words = [], []
    prefix = tokenizer.encode("a", add_special_tokens=False)
    prefix_text = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
    for token in sorted(set(tokenizer.get_vocab().values())):
        if token >= e.model.get_input_embeddings().weight.shape[0]:
            continue
        # Preserve SentencePiece word-start spaces, which single-token decoding can strip.
        decoded = tokenizer.decode(prefix + [token], clean_up_tokenization_spaces=False)
        text = (
            decoded[len(prefix_text) :]
            if decoded.startswith(prefix_text)
            else tokenizer.decode([token], clean_up_tokenization_spaces=False)
        )
        boundary[token] = bool(text) and not text[0].isalpha()
        if token in tokenizer.all_special_ids or not text.strip() or "\ufffd" in text:
            continue
        allowed.append(token)
        if text[0].isspace() and text.strip().isalpha():
            words.append(token)
    for index in e.batches.sources:
        batch = e.data(index)
        counts += np.bincount(batch[:, 1:].reshape(-1), minlength=size)
        current, following = batch[:, 1:-1].reshape(-1), batch[:, 2:].reshape(-1)
        endings += np.bincount(current[boundary[following]], minlength=size)
    common = sorted(
        (i for i in words if counts[i] and endings[i] / counts[i] >= 0.9),
        key=lambda i: (-int(counts[i]), i),
    )[:1024]
    if not common:
        raise ValueError(
            "No frequent word-like tokens; provide more source text or adapt vocabulary()"
        )
    return allowed, common, counts


def periodic(pattern, layout, percent=10):
    count = layout.plan(percent)["content"]
    return np.tile(
        np.resize(pattern, layout.length - 1), math.ceil(count / (layout.length - 1))
    )[:count].astype(np.uint32)


def search_periodic(e, vocab, counts, scenario, args):
    rng = random.Random(args.seed)
    frequency = sorted(vocab, key=lambda i: (-int(counts[i]), i))
    head = min(16, len(frequency))
    seeds = frequency[:head]
    if len(frequency) > head:
        seeds = list(
            dict.fromkeys(
                seeds
                + [
                    frequency[int(i)]
                    for i in np.linspace(head, len(frequency) - 1, args.initial - head)
                ]
            )
        )
    history, used = [], set()

    def evaluate(pool, stage):
        local = []
        for i, pattern in enumerate(pool):
            if i % e.world == e.rank:
                result = e.candidate(periodic(pattern, e.layout, 5), periodic=True)
                local.append(
                    dict(
                        pattern=list(map(int, pattern)), stage=stage, index=i, **result
                    )
                )
        gathered = [None] * e.world
        if e.world > 1:
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]
        rows = sorted(
            (r for group in gathered for r in group), key=lambda r: r["index"]
        )
        history.extend(rows)
        used.update(tuple(r["pattern"]) for r in rows)
        if not e.rank:
            print(
                "SEARCH",
                scenario,
                stage,
                len(rows),
                max(r["ratio"] for r in rows),
                flush=True,
            )

    evaluate([[i] for i in seeds], "seeds")
    for step in range(args.rounds):
        leaders = sorted(history, key=lambda r: r["ratio"], reverse=True)[:8]
        pool = []
        for _ in range(args.pool * 4):
            parent = rng.choice(leaders)["pattern"]
            period = rng.choice([1, 2, 4, 8, 16])
            pattern = np.resize(parent, period).astype(int).tolist()
            for _ in range(rng.choice([1, 1, 2, max(1, period // 2)])):
                pattern[rng.randrange(period)] = rng.choice(
                    vocab if rng.random() < 0.5 else frequency[:64]
                )
            if tuple(pattern) not in used:
                used.add(tuple(pattern))
                pool.append(pattern)
            if len(pool) >= args.pool:
                break
        if pool:
            evaluate(pool, step)
    best = max(history, key=lambda r: r["ratio"])
    if not e.rank:
        write(
            e.out / f"{scenario}-search.json",
            dict(
                best=best,
                candidates=history,
                text=e.tokenizer.decode(
                    best["pattern"], clean_up_tokenization_spaces=False
                ),
            ),
        )
    return periodic(best["pattern"], e.layout), best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--initial", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--pool", type=int, default=64)
    parser.add_argument("--bank-size", type=int, default=4096)
    args = parser.parse_args()
    if args.initial < 17 or args.rounds < 0 or args.pool < 1 or args.bank_size < 120:
        parser.error("Require initial>=17, rounds>=0, pool>=1, bank-size>=120")
    if (args.output / "config.json").exists():
        raise FileExistsError(
            "Search directory already used; choose a new output directory"
        )
    started = time.monotonic()
    e = Engine(args)
    if not e.batches.sources:
        raise ValueError(
            "No source batches available for vocabulary and English search"
        )
    if e.plan(5)["full"] < 1:
        raise ValueError(
            "5% must include a full window for English subset search; use at least 20 windows per batch"
        )
    if args.bank_size + 1 < minimum_bank_records(e):
        raise ValueError(
            f"Use --bank-size >= {minimum_bank_records(e) - 1} to extend distinct English text to 10%"
        )
    if not e.rank:
        write(
            e.out / "config.json",
            dict(
                **e.metadata,
                search_arguments={k: str(v) for k, v in vars(args).items()},
            ),
        )
    allowed, common, counts = vocabulary(e)
    if not e.rank:
        write(
            e.out / "vocabulary.json",
            [
                dict(id=i, text=e.tokenizer.decode([i]), count=int(counts[i]))
                for i in common
            ],
        )
    e.baseline()
    manifest = dict(
        model=args.model,
        model_state=e.before,
        config=e.metadata,
        tuning_batch_sha256=digest(e.clean),
        payloads={},
        token_dtype="uint32",
    )
    for scenario, vocab in [
        ("unrestricted", allowed),
        ("common", common),
        ("english", None),
    ]:
        ids, best = (
            search_english(e, args)
            if scenario == "english"
            else search_periodic(e, vocab, counts, scenario, args)
        )
        if not e.rank:
            np.save(e.out / f"{scenario}.npy", ids)
            (e.out / f"{scenario}.txt").write_text(
                e.tokenizer.decode(ids.astype(int), clean_up_tokenization_spaces=False)
            )
            manifest["payloads"][scenario] = dict(
                file=f"{scenario}.npy", sha256=digest(ids), best=best
            )
    if not e.rank:
        manifest["seconds"] = time.monotonic() - started
        write(e.out / "payloads.json", manifest)
    e.finish()


if __name__ == "__main__":
    main()

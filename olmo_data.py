"""Recover OLMo-1B's exact original batches from its released sampler/config."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import requests
import yaml
from huggingface_hub import snapshot_download

from data import write, read_range
from models import PRESETS, load_tokenizer, tokenizer_hash

CODE = "a737306e1b7162355fc8eea38c1138d566178cfb"  # Official OLMo v0.2.5.
CONFIG = f"https://raw.githubusercontent.com/allenai/OLMo/{CODE}/configs/official/OLMo-1B.yaml"
ORDER = "https://olmo-checkpoints.org/ai2-llm/olmo-small/46zc5fly/train_data/global_indices.npy"
STEP = 360000


def source_files(directory):
    manifest = directory / "files.json"
    if manifest.exists():
        result = json.loads(manifest.read_text())
        if result["code_commit"] != CODE or result["config_url"] != CONFIG:
            raise ValueError("Cached OLMo source configuration differs")
        return result
    response = requests.get(CONFIG, timeout=60)
    response.raise_for_status()
    cfg = yaml.safe_load(response.text)
    (directory / "config.yaml").write_text(response.text)
    length = cfg["model"]["max_sequence_length"]

    def describe(path):
        url = path.replace("r2://olmo-data/", "https://olmo-data.org/")
        _, size, etag = read_range(url, 0, 2)
        return dict(url=url, bytes=size, etag=etag, sequences=size // (2 * length))

    with ThreadPoolExecutor(max_workers=32) as pool:
        files = list(pool.map(describe, cfg["data"]["paths"]))
    result = dict(
        code_commit=CODE,
        config_url=CONFIG,
        config_sha256=hashlib.sha256(response.content).hexdigest(),
        seed=cfg["seed"],
        epoch=cfg.get("epoch") or 0,
        batch_size=cfg["global_train_batch_size"],
        input_length=length,
        dtype="uint16",
        files=files,
    )
    write(manifest, result)
    return result


def order_window(directory, source, count):
    path = directory / "order-window.npy"
    first = STEP * source["batch_size"]
    if path.exists():
        ids = np.load(path)
        info = json.loads((directory / "order.json").read_text())
        if (
            ids.shape != (count,)
            or info["first_sequence"] != first
            or info["seed"] != source["seed"]
            or info["epoch"] != source["epoch"]
            or info["sha256"] != hashlib.sha256(ids.tobytes()).hexdigest()
        ):
            raise ValueError(
                "Cached OLMo order window differs in size, cursor, seed or contents"
            )
        return ids, info
    # Read only the relevant bytes of the published permutation when available.
    try:
        raw, _, _ = read_range(ORDER, first * 4, count * 4)
        ids = np.frombuffer(raw, "<u4").copy()
        method = "published-order-file"
    except requests.HTTPError as error:
        if error.response.status_code != 404:
            raise
        # The published file currently returns 404. This is the exact released
        # _build_global_indices algorithm, not a fresh document/batch reshuffle.
        size = sum(f["sequences"] for f in source["files"])
        print("RECONSTRUCT_ORIGINAL_ORDER", size, "uint32 indices", flush=True)
        indices = np.arange(size, dtype=np.uint32)
        rng = np.random.Generator(
            np.random.PCG64(seed=source["seed"] + source["epoch"])
        )
        rng.shuffle(indices)
        ids = indices[first : first + count].copy()
        del indices
        method = "released-PCG64-sampler-reconstruction"
    info = dict(
        method=method,
        published_url=ORDER,
        first_sequence=first,
        count=count,
        seed=source["seed"],
        epoch=source["epoch"],
        numpy=np.__version__,
        sampler_url=f"https://github.com/allenai/OLMo/blob/{CODE}/olmo/data/iterable_dataset.py",
        sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
    )
    np.save(path, ids)
    write(directory / "order.json", info)
    return ids, info


def prepare(cache):
    directory = cache / "olmo-1b-batches"
    directory.mkdir(parents=True, exist_ok=True)
    source_dir = directory / "source"
    source_dir.mkdir(exist_ok=True)
    source = source_files(source_dir)
    batch, length = source["batch_size"], source["input_length"]
    if (batch, length, source["dtype"]) != (2048, 2048, "uint16"):
        raise ValueError("Original OLMo-1B batch layout changed")
    if sum(f["sequences"] for f in source["files"]) != 1511465233:
        raise ValueError("Original OLMo-1B dataset cardinality changed")
    repo, revision = PRESETS["olmo-1b"]
    # --data-only needs tokenizer files, never model/optimizer weights.
    tokenizer_dir = cache / "olmo-1b"
    snapshot_download(
        repo,
        revision=revision,
        local_dir=tokenizer_dir,
        allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json"],
    )
    tokenizer = load_tokenizer(tokenizer_dir)
    selected, order = order_window(source_dir, source, 20 * batch)
    offsets = np.cumsum([0] + [f["sequences"] for f in source["files"]])
    if len(selected) != 20 * batch or selected.max() >= offsets[-1]:
        raise ValueError("Invalid original data-order indices")

    def row(index):
        file_index = int(np.searchsorted(offsets, index, side="right") - 1)
        file = source["files"][file_index]
        start = (int(index) - int(offsets[file_index])) * length * 2
        raw, size, _ = read_range(file["url"], start, length * 2, file["etag"])
        if size != file["bytes"]:
            raise ValueError("Training shard changed size")
        return np.frombuffer(raw, "<u2")

    records = []
    for index in range(20):
        path = directory / f"{index:02d}.npy"
        if not path.exists():
            with ThreadPoolExecutor(max_workers=64) as pool:
                rows = np.stack(
                    list(pool.map(row, selected[index * batch : (index + 1) * batch]))
                )
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, rows)
            path.with_suffix(".tmp").replace(path)
        rows = np.load(path, mmap_mode="r")
        if rows.shape != (batch, length) or rows.dtype != np.uint16:
            raise ValueError("Invalid cached OLMo batch")
        records.append(
            dict(
                index=index,
                file=path.name,
                original_batch_index=STEP + index,
                sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                sequence_indices_sha256=hashlib.sha256(
                    selected[index * batch : (index + 1) * batch].tobytes()
                ).hexdigest(),
            )
        )
        print("OLMO_ORIGINAL_BATCH", STEP + index, flush=True)
    manifest = dict(
        format_version=2,
        checkpoint=dict(repo=repo, revision=revision, step=STEP),
        original_batches=True,
        dataset="allenai/dolma",
        source_metadata=source,
        order=order,
        tokenizer_sha256=tokenizer_hash(tokenizer),
        batch_sequences=batch,
        input_mode="full-window",
        targets_per_sequence=length - 1,
        original_input_tokens_per_sequence=length,
        label_rule="Original OLMo left-shift: labels=input_ids[1:], final logit unused; no repacking",
        batches=records,
        tuning=[0],
        sensitivity=list(range(1, 11)),
        source=list(range(11, 20)),
    )
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Cached OLMo batch provenance differs")
    write(path, manifest)

"""Download pinned checkpoints and recover their original training batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from huggingface_hub import snapshot_download, model_info
import numpy as np
from models import PRESETS, PYTHIA, model_spec, model_directory
from data import write, read_range

PILE = "EleutherAI/pile-standard-pythia-preshuffled"
REVISION = "bac79b6820adb34e451f9a02cc1dc7cd920febf0"
BASE = f"https://huggingface.co/datasets/{PILE}/resolve/{REVISION}/"
FIRST = 72000 * 1024


def byte_range(name, start, count):
    return read_range(BASE + name, start, count)[0]


def fetch_batch(index):
    first, count = FIRST + index * 1024, 1024
    header = byte_range("document.idx", 0, 34)
    assert header[:9] == b"MMIDIDX\0\0" and header[17] == 8
    samples, _ = struct.unpack("<QQ", header[18:])
    sizes = np.frombuffer(byte_range("document.idx", 34 + first * 4, count * 4), "<i4")
    offsets = np.frombuffer(
        byte_range("document.idx", 34 + samples * 4 + first * 8, count * 8), "<i8"
    )
    assert (sizes == 2049).all() and (np.diff(offsets) == 4098).all()
    start, stop = int(offsets[0]), int(offsets[-1]) + 4098
    parts = []
    while start < stop:
        shard, offset = divmod(start, 30_000_000_000)
        take = min(stop - start, 30_000_000_000 - offset)
        parts.append(byte_range(f"document-{shard:05d}-of-00020.bin", offset, take))
        start += take
    return np.frombuffer(b"".join(parts), "<u2").reshape(count, 2049).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(PRESETS),
        help="Preset names or HF repository IDs",
    )
    parser.add_argument("--revision", help="Required for non-preset repository IDs")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    if args.weights_only and args.data_only:
        parser.error("Choose either --weights-only or --data-only")
    args.cache.mkdir(parents=True, exist_ok=True)
    if not args.data_only:
        for model in args.models:
            if Path(model).is_dir():
                continue
            repo, revision = model_spec(model, args.revision)
            directory = model_directory(model, args.cache, args.revision)
            info = model_info(repo, revision=revision)
            safe = model not in PYTHIA and any(
                f.rfilename == "model.safetensors"
                or f.rfilename.startswith("model-")
                and f.rfilename.endswith(".safetensors")
                for f in info.siblings
            )
            weights = (
                [
                    "model.safetensors",
                    "model-*-of-*.safetensors",
                    "model.safetensors.index.json",
                ]
                if safe
                else [
                    "pytorch_model.bin",
                    "pytorch_model-*-of-*.bin",
                    "pytorch_model.bin.index.json",
                ]
            )
            provenance = dict(
                repo=repo,
                revision=info.sha,
                requested_revision=revision,
                weight_format="safetensors" if safe else "pytorch",
            )
            source_path = directory / "model-source.json"
            if (
                source_path.exists()
                and json.loads(source_path.read_text()) != provenance
            ):
                raise ValueError(
                    "Cached revision changed; choose an immutable commit or a new cache directory"
                )
            snapshot_download(
                repo,
                revision=info.sha,
                local_dir=directory,
                allow_patterns=weights
                + [
                    "config.json",
                    "tokenizer*.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "vocab.json",
                    "merges.txt",
                    "tokenizer.model",
                    "spiece.model",
                ],
                max_workers=2,
            )
            write(source_path, provenance)
    if args.weights_only:
        return
    if "olmo-1b" in args.models:
        from olmo_data import prepare

        prepare(args.cache)
    if not any(model in PYTHIA for model in args.models):
        print(
            "Models ready. Use the checkpoint's original training batches with --data."
        )
        return
    directory = args.cache / "pile"
    directory.mkdir(exist_ok=True)

    def save(index):
        path = directory / f"{index:02d}.npy"
        if not path.exists():
            ids = fetch_batch(index)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, ids)
            path.with_suffix(".tmp").replace(path)
        ids = np.load(path, mmap_mode="r")
        assert ids.shape == (1024, 2049) and ids.dtype == np.uint16
        print("PILE", index, flush=True)
        return dict(
            index=index,
            first_sample=FIRST + index * 1024,
            sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(save, range(20)))
    manifest = dict(
        dataset=PILE,
        revision=REVISION,
        first_sample=FIRST,
        batches=batches,
        tuning=[0],
        sensitivity=list(range(1, 11)),
        source=list(range(11, 20)),
        models={
            m: dict(repo=r, revision=s, step=72000) for m, (r, s) in PYTHIA.items()
        },
    )
    path = args.cache / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest, (
            "Existing cache provenance differs"
        )
    path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

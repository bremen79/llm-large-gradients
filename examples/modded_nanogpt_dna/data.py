"""Download only the original FineWeb token prefixes consumed by this example."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import requests


PROVENANCE = json.loads(Path(__file__).with_name("provenance.json").read_text())
BATCH = PROVENANCE["global_batch_tokens"]
LENGTH = PROVENANCE["sequence_length"]
DEFAULT_DATA = Path("cache/modded-nanogpt-dna")


def prefix_hash(path, count):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while count:
            chunk = f.read(min(count, 8 << 20))
            if not chunk:
                raise ValueError(f"Incomplete token prefix: {path}")
            h.update(chunk)
            count -= len(chunk)
    return h.hexdigest()


def required_files(survey=False):
    return {**PROVENANCE["files"], **(PROVENANCE["survey_files"] if survey else {})}


def validate(directory, survey=False):
    for name, record in required_files(survey).items():
        path = directory / name
        if prefix_hash(path, record["prefix_bytes"]) != record["prefix_sha256"]:
            raise ValueError(f"Token-prefix checksum mismatch: {path}")


def save_dna(batches, output):
    import tiktoken

    tokens, shard, offset = batches.global_batch(PROVENANCE["trigger"]["batch_index"])
    first, stop = 219 * LENGTH, 245 * LENGTH
    selected = np.asarray(tokens[first:stop], dtype="<u2")
    text = tiktoken.get_encoding("gpt2").decode(selected.tolist())
    (output / "dna-sample.txt").write_text(text, encoding="utf-8")
    metadata = dict(
        shard=shard, batch_token_offset=offset, input_token_slice=[first, stop],
        global_windows=[219, 245], tokens=len(selected), tokenizer="tiktoken:gpt2",
        scope="Original 26 input windows used by the DNA control, including surrounding text; not the complete biological document. Training uses original IDs, never retokenized text.",
        raw_uint16_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
        decoded_utf8_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
    (output / "dna-sample.json").write_text(json.dumps(metadata, indent=2) + "\n")


class Batches:
    def __init__(self, directory, survey=False):
        self.shards = []
        for name in required_files(survey):
            if "train" not in name:
                continue
            path = directory / name
            header = np.fromfile(path, dtype="<i4", count=256)
            if tuple(header[:2]) != (20240520, 1):
                raise ValueError(f"Unexpected shard header: {path}")
            tokens = np.memmap(path, dtype="<u2", mode="r", offset=1024)
            # Preserve the original >= end-of-shard test, including skipped tails.
            # Downloaded prefixes retain the ORIGINAL token count in their header.
            count = (int(header[2]) - 2) // BATCH
            self.shards.append((name, tokens, count))
        self.validation = np.memmap(
            directory / "fineweb_val_000000.bin", dtype="<u2", mode="r", offset=1024
        )

    def global_batch(self, index):
        for name, tokens, count in self.shards:
            if index < count:
                offset = index * BATCH
                result = tokens[offset : offset + BATCH + 1]
                if len(result) != BATCH + 1:
                    raise ValueError(f"Missing downloaded prefix in {name}")
                return result, name, offset
            index -= count
        raise IndexError("Training data exhausted")

    def local_batch(self, index, rank, replaced=False, world_size=8):
        import torch

        tokens, _, _ = self.global_batch(index)
        count = BATCH // world_size
        start = rank * count
        inputs = tokens[start : start + count].astype(np.int32).reshape(-1, LENGTH)
        targets = tokens[start + 1 : start + count + 1].astype(np.int64).reshape(-1, LENGTH)
        first_window = start // LENGTH
        left, right = max(219, first_window), min(245, first_window + len(inputs))
        if replaced and left < right:
            # Reference windows remain global 219:245, with donors 27:53,
            # regardless of how those windows are assigned to physical GPUs.
            donor = tokens[: BATCH // 8 + 1]
            local = slice(left - first_window, right - first_window)
            source = slice(left - 192, right - 192)
            inputs[local] = donor[:-1].reshape(64, LENGTH)[source]
            targets[local] = donor[1:].reshape(64, LENGTH)[source]
        return tuple(
            torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True)
            for a in (inputs, targets)
        )

    def local_validation(self, rank, world_size=8):
        import torch

        count = 20 * BATCH // world_size
        start = rank * count
        inputs = self.validation[start : start + count].astype(np.int32)
        targets = self.validation[start + 1 : start + count + 1].astype(np.int64)
        return tuple(
            torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True).view(-1, LENGTH)
            for a in (inputs, targets)
        )


def download(directory, survey=False):
    directory.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for name, record in required_files(survey).items():
            destination = directory / name
            partial = destination.with_suffix(".part")
            if destination.exists() and destination.stat().st_size < record["prefix_bytes"]:
                if destination.is_symlink():
                    raise ValueError(f"Cannot extend a symlinked prefix; use a separate cache: {destination}")
                if partial.exists():
                    raise ValueError(f"Both cached prefix and partial download exist: {destination}")
                destination.replace(partial)  # Extend a previously cached shorter prefix.
            if destination.exists():
                if prefix_hash(destination, record["prefix_bytes"]) != record["prefix_sha256"]:
                    raise ValueError(f"Existing token-prefix checksum mismatch: {destination}")
                print(f"Verified {name}", flush=True)
                continue
            total = record["prefix_bytes"]
            start = partial.stat().st_size if partial.exists() else 0
            if start > total:
                raise ValueError(f"Oversized partial download: {partial}")
            url = (
                f"https://huggingface.co/datasets/{PROVENANCE['dataset']}/resolve/"
                f"{PROVENANCE['revision']}/{name}"
            )
            with partial.open("ab") as f:
                while start < total:
                    end = min(start + (32 << 20), total) - 1
                    # Range-specific query avoids stale proxy/CDN range responses.
                    with session.get(
                        url, headers={"Range": f"bytes={start}-{end}"},
                        params={"range": f"{start}-{end}"}, stream=True, timeout=90
                    ) as response:
                        response.raise_for_status()
                        expected = f"bytes {start}-{end}/{record['full_bytes']}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError("Server ignored byte range; refusing whole-shard download")
                        received = 0
                        for chunk in response.iter_content(1 << 20):
                            if received + len(chunk) > end - start + 1:
                                raise ValueError("Server returned too many bytes")
                            f.write(chunk)
                            received += len(chunk)
                        if received != end - start + 1:
                            raise ValueError("Truncated download; rerun to resume")
                    start = end + 1
                    print(f"{name}: {start:,}/{total:,} bytes", flush=True)
            if prefix_hash(partial, total) != record["prefix_sha256"]:
                raise ValueError(f"Checksum mismatch: remove {partial} and retry")
            partial.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--survey", action="store_true", help="Also download prefixes for the full frozen-checkpoint corpus survey")
    args = parser.parse_args()
    download(args.data, args.survey)

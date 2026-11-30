"""Original training batches and model-independent payload layout."""

from dataclasses import dataclass
import hashlib
import json
import math
import threading
import time
import requests
from pathlib import Path

import numpy as np


LOCAL = threading.local()


def read_range(url, start, count, etag=None):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    headers = {"Range": f"bytes={start}-{start + count - 1}"}
    if etag:
        headers["If-Match"] = etag
    for attempt in range(4):
        try:
            with LOCAL.session.get(
                url,
                params={"range_probe": f"{start}-{count}"},
                headers=headers,
                stream=True,
                timeout=90,
            ) as response:
                response.raise_for_status()
                span = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not span.startswith(
                    f"bytes {start}-{start + count - 1}/"
                ):
                    raise ValueError(
                        "Server ignored the requested range; refusing whole-shard download"
                    )
                content = response.raw.read(count + 1)
                if len(content) != count:
                    raise ValueError("Truncated training-data range")
                return content, int(span.split("/")[1]), response.headers.get("ETag")
        except (requests.RequestException, ValueError) as error:
            if isinstance(error, requests.HTTPError) and error.response.status_code in [
                404,
                412,
            ]:
                raise
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(ids):
    """Canonical payload/input hashes use uint32, including vocabularies above 65,535."""
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


@dataclass(frozen=True)
class Layout:
    batch: int
    length: int

    def __post_init__(self):
        if self.batch < 1 or self.length < 2:
            raise ValueError("Need at least one window and two targets per window")

    def plan(self, percent):
        content = math.ceil(percent * self.batch * self.length / 100)
        full, tail = divmod(content, self.length - 1)
        changed = full + bool(tail)
        if changed > self.batch:
            raise ValueError("Content plus boundary markers does not fit this batch")
        return dict(
            percent=percent, content=content, full=full, tail=tail, changed=changed
        )

    def full_rows(self, ids, eos):
        count = len(ids) // (self.length - 1)
        return np.column_stack(
            (
                np.full(count, eos),
                ids[: count * (self.length - 1)].reshape(count, self.length - 1),
                np.full(count, eos),
            )
        )

    def partial(self, clean, ids, p, eos):
        if not p["tail"]:
            return None
        row = clean[p["full"]].copy()
        row[0] = eos
        start = p["full"] * (self.length - 1)
        row[1 : p["tail"] + 1] = ids[start : start + p["tail"]]
        row[p["tail"] + 1] = eos
        return row


class Batches:
    def __init__(self, directory, tokenizer, vocabulary_size, checkpoint, state_hash):
        self.directory = directory
        path = directory / "manifest.json"
        # Read the original Pythia cache without rewriting historical data.
        if not path.exists() and directory.name == "pile":
            path = directory.parent / "manifest.json"
        self.manifest = json.loads(path.read_text())
        if "checkpoint" in self.manifest:
            declared = self.manifest["checkpoint"]
            same_hash = declared.get("state_hash") == state_hash
            same_revision = all(
                declared.get(k) and declared[k] == checkpoint.get(k)
                for k in ["repo", "revision"]
            )
            if self.manifest.get("original_batches") is not True or not (
                same_hash or same_revision
            ):
                raise ValueError(
                    "Need original training batches paired with this exact checkpoint"
                )
        elif (
            self.manifest.get("dataset")
            == "EleutherAI/pile-standard-pythia-preshuffled"
        ):
            # Original published Pythia cache, shared by the three pinned step72000 presets.
            matching = any(
                all(spec.get(k) == checkpoint.get(k) for k in ["repo", "revision"])
                for spec in self.manifest.get("models", {}).values()
            )
            if not matching or self.manifest.get("first_sample") != 72000 * 1024:
                raise ValueError("Pythia batch cursor/checkpoint pairing differs")
        else:
            raise ValueError(
                "Missing original-batch provenance; repacked text is not accepted"
            )
        self.records = {r["index"]: r for r in self.manifest["batches"]}
        if not self.records:
            raise ValueError("No original batch records in the manifest")
        sample = np.load(self.path(next(iter(self.records))), mmap_mode="r")
        if sample.ndim != 2:
            raise ValueError("Each .npy batch must have shape [windows, targets+1]")
        self.layout = Layout(sample.shape[0], sample.shape[1] - 1)
        self.input_mode = self.manifest.get("input_mode", "lookahead")
        if self.input_mode not in ["lookahead", "full-window"]:
            raise ValueError("Unknown causal input/label layout")
        if (
            self.manifest.get("batch_sequences", self.layout.batch) != self.layout.batch
            or self.manifest.get("targets_per_sequence", self.layout.length)
            != self.layout.length
        ):
            raise ValueError("Manifest batch dimensions differ from stored arrays")
        self.vocabulary_size = vocabulary_size
        from models import tokenizer_hash

        expected = self.manifest.get("tokenizer_sha256")
        if expected is not None:
            if tokenizer_hash(tokenizer) != expected:
                raise ValueError(
                    "Batch tokenization differs from this checkpoint's original tokenizer"
                )
        else:
            # Legacy Pile IDs are meaningful only with the verified Pythia vocabulary.
            actual = hashlib.sha256(
                json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()
            ).hexdigest()
            if (
                self.manifest.get("dataset")
                != "EleutherAI/pile-standard-pythia-preshuffled"
                or actual
                != "23b67c08a5f80b6336a6ec4c199516003fa1a3012d2c4463499b3eb74cdea014"
            ):
                raise ValueError(
                    "Original-batch provider must record models.tokenizer_hash()"
                )
        self.tuning = self.manifest.get("tuning", [0])[0]
        self.backgrounds = self.manifest.get("sensitivity", list(range(1, 11)))
        self.sources = self.manifest.get("source", list(range(11, 20)))
        groups = [{self.tuning}, set(self.backgrounds), set(self.sources)]
        if len(self.backgrounds) != len(groups[1]) or len(self.sources) != len(
            groups[2]
        ):
            raise ValueError("Batch splits contain duplicate indices")
        if not set.union(*groups).issubset(self.records):
            raise ValueError("Batch splits refer to missing original-batch records")
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Tuning, sensitivity and source batches must be disjoint")

    def path(self, index):
        return self.directory / self.records[index].get("file", f"{index:02d}.npy")

    def load(self, index):
        ids = np.load(self.path(index))
        if (
            ids.shape != (self.layout.batch, self.layout.length + 1)
            or ids.dtype.kind not in "ui"
        ):
            raise ValueError(
                "Expected integer batches with the same [windows, targets+1] layout"
            )
        if hashlib.sha256(ids.tobytes()).hexdigest() != self.records[index]["sha256"]:
            raise ValueError(f"Batch {index} hash differs from its manifest")
        if ids.min() < 0 or ids.max() >= self.vocabulary_size:
            raise ValueError("Token ID outside model vocabulary")
        return ids.astype(np.int64)

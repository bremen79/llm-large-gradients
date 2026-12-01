"""Recover the exact FineWeb batch and nine garbled-text contributor windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
import tiktoken


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/fineweb-garbled-text"))
    args = parser.parse_args()
    record = json.loads(Path(__file__).with_name("fineweb-garbled-text.json").read_text())
    source, batch, document = (record[key] for key in ("tokenized_corpus", "batch", "document"))
    first, stop = batch["file_byte_range"]
    url = (
        f"https://huggingface.co/datasets/{source['dataset']}/resolve/"
        f"{source['revision']}/{source['shard']}"
    )
    with requests.get(
        url,
        params={"range": f"{first}-{stop - 1}"},
        headers={"Range": f"bytes={first}-{stop - 1}"},
        stream=True,
        timeout=90,
    ) as response:
        response.raise_for_status()
        expected = f"bytes {first}-{stop - 1}/{source['full_file_bytes']}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Server ignored the byte range; refusing whole-shard download")
        raw = response.raw.read(stop - first + 1, decode_content=True)
    if len(raw) != stop - first or sha256(raw) != batch["raw_uint16_sha256"]:
        raise ValueError("Batch length or checksum differs from the recorded fixture")

    ids = np.frombuffer(raw, dtype="<u2")
    origin = batch["input_token_range_in_shard"][0]
    tokenizer = tiktoken.get_encoding("gpt2")
    start, end = document["input_token_range_in_shard"]
    full_text = tokenizer.decode(ids[start - origin : end - origin].tolist())
    if sha256(full_text.encode("utf-8")) != document["decoded_utf8_sha256"]:
        raise ValueError("Decoded document differs from the recorded upstream text")

    texts = []
    for window in record["windows"]:
        start, end = window["input_token_range_in_shard"]
        tokens = ids[start - origin : end - origin]
        text = tokenizer.decode(tokens.tolist())
        if sha256(tokens.tobytes()) != window["input_uint16_sha256"]:
            raise ValueError("Window token checksum mismatch")
        if sha256(text.encode("utf-8")) != window["decoded_utf8_sha256"]:
            raise ValueError("Window text checksum mismatch")
        left, right = window["document_character_range"]
        if full_text[left:right] != text:
            raise ValueError("Document character offsets do not match the window")
        texts.append((window, text))

    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "batch-tokens.npy", ids)
    (args.output / "document.txt").write_text(full_text, encoding="utf-8")
    for window, text in texts:
        name = f"sequence-{window['sequence_index']:03d}.txt"
        (args.output / name).write_text(text, encoding="utf-8")
        print(name, "shard token range", window["input_token_range_in_shard"])
    print(f"Verified {len(raw):,} downloaded bytes and all text hashes; saved to {args.output}")
    print("For an update: inputs=ids[:-1].reshape(512,1024), targets=ids[1:].reshape(512,1024).")


if __name__ == "__main__":
    main()

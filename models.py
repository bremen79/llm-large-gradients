"""Hugging Face decoder-only models; architecture details stay in this module."""

from functools import wraps
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

PYTHIA = {
    "14m": ("EleutherAI/pythia-14m", "a4bf1f4c48f4c48d384177116082d2ec87ac920e"),
    "1b": ("EleutherAI/pythia-1b", "566a4a2d532632221abdb8e8da1be1fb621a47a6"),
    "6.9b": ("EleutherAI/pythia-6.9b", "f5f3cf1b5184241a5896a4e0acda356625dd724a"),
}


PRESETS = dict(
    PYTHIA,
    **{
        "olmo-1b": ("allenai/OLMo-1B-hf", "450d4c473844cb100ce9b25e569398d9476ec134"),
    },
)


def model_spec(name, revision=None):
    if name in PRESETS:
        if revision is not None:
            raise ValueError(
                "Presets are pinned; use the full repository ID for another revision"
            )
        repo, revision = PRESETS[name]
        return repo, revision
    if not revision:
        raise ValueError(
            "Supply --revision for a Hugging Face repository, or use a local directory"
        )
    return name, revision


def model_directory(name, cache, revision=None):
    if Path(name).is_dir():
        return Path(name)
    model_spec(name, revision)
    key = (
        name
        if name in PRESETS
        else f"{name.replace('/', '--')}@{revision.replace('/', '--')}"
    )
    return cache / key


def default_data(name, cache):
    if name in PYTHIA:
        return cache / "pile"
    if name == "olmo-1b":
        return cache / "olmo-1b-batches"
    raise ValueError("Supply --data with this checkpoint's original training batches")


def model_arguments(parser, *, experiment=True):
    parser.add_argument(
        "--model",
        required=True,
        help="Preset, HF repository ID, or local model directory",
    )
    parser.add_argument(
        "--revision",
        help="Required for a repository ID; branch, tag or commit pinned on download",
    )
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    if experiment:
        parser.add_argument(
            "--data",
            type=Path,
            help="Directory of exact original training batches with a checkpoint-paired manifest",
        )
        parser.add_argument(
            "--blocks-path",
            help="Transformer ModuleList path if automatic discovery fails",
        )
        parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")


def load_tokenizer(directory):
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError(
            "The tokenizer must define an EOS token for payload boundaries"
        )
    return tokenizer


def tokenizer_hash(tokenizer):
    """Include tokenization rules, not just IDs: different models need their own data."""
    backend = (
        json.loads(tokenizer.backend_tokenizer.to_str()) if tokenizer.is_fast else None
    )
    value = dict(
        vocabulary=tokenizer.get_vocab(),
        backend=backend,
        special_tokens={k: str(v) for k, v in tokenizer.special_tokens_map.items()},
    )
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_model(directory, device, *, blocks_path=None, attention="sdpa"):
    safetensors = any(directory.glob("model*.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=safetensors,
        torch_dtype=torch.bfloat16,
        attn_implementation=attention,
    ).to(device)
    if model.config.is_encoder_decoder:
        raise ValueError("This experiment supports decoder-only causal language models")
    model.eval()
    model.config.use_cache = False
    paths = (
        [blocks_path]
        if blocks_path
        else [
            "model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "model.decoder.layers",
            "backbone.layers",
        ]
    )
    blocks = None
    for path in paths:
        try:
            candidate = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(candidate, torch.nn.ModuleList) and len(candidate):
            blocks, blocks_path = candidate, path
            break
    if blocks is None:
        raise ValueError(
            "Cannot locate decoder blocks; supply --blocks-path, e.g. model.layers"
        )
    # Native HF checkpointing is often disabled in eval mode; wrap just the blocks.
    for block in blocks:

        def wrap(function):
            @wraps(function)
            def forward(*a, **kw):
                return checkpoint(function, *a, use_reentrant=False, **kw)

            return forward

        block.forward = wrap(block.forward)
    vocabulary_parameters = {
        id(layer.weight)
        for layer in [model.get_input_embeddings(), model.get_output_embeddings()]
        if layer is not None
    }
    return model, vocabulary_parameters, blocks_path


def checkpoint_source(directory, name, revision):
    path = directory / "model-source.json"
    if path.exists():
        return json.loads(path.read_text())
    if name in PRESETS:
        repo, commit = PRESETS[name]
        return dict(
            repo=repo, revision=commit, step=72000 if name in PYTHIA else 360000
        )
    return dict(directory=str(directory.resolve()), requested_revision=revision)

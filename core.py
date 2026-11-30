"""Shared model, gradient, and injection conventions for every model size."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from models import (
    default_data,
    model_directory,
    load_model,
    load_tokenizer,
    checkpoint_source,
    tokenizer_hash,
)
from data import Batches

SCENARIOS = ("unrestricted", "common", "english")


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(str((name, str(value.dtype), tuple(value.shape))).encode())
        h.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def squared(vector):
    return sum(part.double().square().sum().item() for part in vector.split(1 << 20))


class Engine:
    def __init__(self, args):
        self.args = args
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(self.device)
        torch.set_num_threads(2)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This uniform experiment requires CUDA BF16 support")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self.world > 1:
            dist.init_process_group("nccl")
        self.out = args.output
        self.out.mkdir(parents=True, exist_ok=True)
        directory = model_directory(
            args.model, args.cache, getattr(args, "revision", None)
        )
        self.model, self.vocabulary_parameters, blocks_path = load_model(
            directory,
            self.device,
            blocks_path=getattr(args, "blocks_path", None),
            attention=getattr(args, "attention", "sdpa"),
        )
        self.tokenizer = load_tokenizer(directory)
        self.eos = self.tokenizer.eos_token_id
        data_path = getattr(args, "data", None)
        if data_path is None:
            data_path = default_data(args.model, args.cache)
        self.before = fingerprint(self.model)
        self.checkpoint = checkpoint_source(
            directory, args.model, getattr(args, "revision", None)
        )
        self.batches = Batches(
            data_path,
            self.tokenizer,
            self.model.get_input_embeddings().weight.shape[0],
            self.checkpoint,
            self.before,
        )
        self.layout = self.batches.layout
        self.batch, self.length = self.layout.batch, self.layout.length
        self.plan = self.layout.plan
        limit = getattr(self.model.config, "max_position_embeddings", None)
        input_length = self.length + int(self.batches.input_mode == "full-window")
        if limit is not None and input_length > limit:
            raise ValueError(
                f"Window length {input_length} exceeds model context {limit}"
            )
        self.parameters = tuple(self.model.parameters())
        self.n = sum(p.numel() for p in self.parameters)
        # Pad only communication buffers; RMS still divides by the real parameter count.
        self.width = math.ceil(self.n / self.world)
        self.storage = torch.empty(
            self.width * self.world, device=self.device, dtype=torch.float32
        )
        self.source = self.batches.manifest
        self.clean = self.data(self.batches.tuning)
        self.metadata = dict(
            model=args.model,
            checkpoint=self.checkpoint,
            source=self.source,
            tokenizer_sha256=tokenizer_hash(self.tokenizer),
            input_mode=self.batches.input_mode,
            input_tokens_per_sequence=input_length,
            parameters=self.n,
            state_hash=self.before,
            world_size=self.world,
            batch_sequences=self.batch,
            targets_per_sequence=self.length,
            precision="BF16 weights/backward; FP32 cross entropy and accumulation; FP64 norm",
            implementation="Hugging Face AutoModelForCausalLM, activation recomputation, eval",
            architecture=self.model.config.model_type,
            blocks_path=blocks_path,
            attention=getattr(args, "attention", "sdpa"),
            parameter_shard_padding=self.storage.numel() - self.n,
            torch=torch.__version__,
            transformers=__import__("transformers").__version__,
        )

    def data(self, index):
        return self.batches.load(index)

    def grad_add(self, row, into, weight):
        if row is None:
            return 0.0
        ids = torch.as_tensor(
            np.asarray(row, dtype=np.int64), device=self.device
        ).reshape(1, -1)
        self.model.zero_grad(set_to_none=True)
        full_window = self.batches.input_mode == "full-window"
        logits = self.model(ids if full_window else ids[:, :-1], use_cache=False).logits
        if full_window:
            logits = logits[:, :-1]
        loss = F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        offset = 0
        finite = []
        for parameter in self.parameters:
            gradient = parameter.grad
            if gradient is not None:
                finite.append(gradient.isfinite().all())
                into[offset : offset + parameter.numel()].add_(
                    gradient.flatten().float(), alpha=weight
                )
            offset += parameter.numel()
        assert finite and torch.stack(finite).all().item(), (
            "Nonfinite gradient; no samples are skipped"
        )
        self.model.zero_grad(set_to_none=True)
        return loss.detach().item() * weight

    def sum_scalar(self, value):
        result = torch.as_tensor(value, device=self.device, dtype=torch.float64)
        if self.world > 1:
            dist.all_reduce(result)
        return result.cpu().tolist()

    def scatter(self):
        if self.world == 1:
            return self.storage.clone()
        owned = torch.empty(self.width, device=self.device, dtype=torch.float32)
        dist.reduce_scatter_tensor(owned, self.storage)
        return owned

    def norm(self, owned):
        return self.sum_scalar(squared(owned))

    def original_range(self, clean, start, stop):
        self.storage.zero_()
        loss = 0.0
        for row in range(start, stop):
            if row % self.world == self.rank:
                loss += self.grad_add(clean[row], self.storage, 1 / self.batch)
        return self.scatter(), self.sum_scalar(loss)

    def baseline(self):
        changed = self.plan(5)["changed"]
        # The same CPU-rest policy for all models bounds GPU memory.
        rest, self.rest_loss = self.original_range(self.clean, changed, self.batch)
        if self.world > 1:
            # NCCL gathers shards on GPU; transfer each immediately afterwards.
            receive = torch.empty_like(self.storage)
            dist.all_gather_into_tensor(receive, rest)
            self.rest = receive.cpu()
            del receive
        else:
            self.rest = rest.cpu()
        old, old_loss = self.original_range(self.clean, 0, changed)
        self.base_sq = self.norm(old + rest)
        self.base_loss = self.rest_loss + old_loss
        if not self.rank:
            print("CLEAN", self.base_loss, math.sqrt(self.base_sq / self.n), flush=True)

    def candidate(self, ids, periodic=False):
        p = self.plan(5)
        rows = self.layout.full_rows(ids, self.eos)[: p["full"]]
        self.storage.zero_()
        if periodic:
            loss = (
                self.grad_add(rows[0], self.storage, p["full"] / self.batch)
                if p["full"]
                else 0.0
            )
            loss += self.grad_add(
                self.layout.partial(self.clean, ids, p, self.eos),
                self.storage,
                1 / self.batch,
            )
            self.storage.add_(self.rest.to(self.device))
            ss = squared(self.storage)
        else:
            loss = 0.0
            for i in range(self.rank, p["full"], self.world):
                loss += self.grad_add(rows[i], self.storage, 1 / self.batch)
            if p["full"] % self.world == self.rank:
                loss += self.grad_add(
                    self.layout.partial(self.clean, ids, p, self.eos),
                    self.storage,
                    1 / self.batch,
                )
            vector = self.scatter()
            vector.add_(
                self.rest[self.rank * self.width : (self.rank + 1) * self.width].to(
                    self.device
                )
            )
            ss, loss = self.norm(vector), self.sum_scalar(loss)
        return dict(
            loss=loss + self.rest_loss,
            rms=math.sqrt(ss / self.n),
            ratio=math.sqrt(ss / self.base_sq),
        )

    def finish(self):
        assert fingerprint(self.model) == self.before
        assert all(p.grad is None for p in self.parameters)
        if self.world > 1:
            dist.destroy_process_group()

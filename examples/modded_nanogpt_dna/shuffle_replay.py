"""Test sensitivity of FineWeb microbatch clipping to the grouping at update 2,507."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from clipping_replay import restore, validation, window_sums
from data import BATCH, PROVENANCE, Batches
from microbatch_replay import microbatch_gradients
from native import GPT
from reproduce import gradients, initialize, set_learning_rate


CAP = 0.2919550225138664
TRIGGER = 2506  # zero-based training-batch index
SIZE = 16
UNUSUAL = np.arange(219, 245)


def permutation(seed, spread):
    rng = np.random.default_rng(seed)
    if not spread:
        order = rng.permutation(512)
    else:
        groups = rng.choice(32, size=26, replace=False)
        positions = SIZE * groups + rng.integers(SIZE, size=26)
        order = np.empty(512, dtype=np.int64)
        order[positions] = rng.permutation(UNUSUAL)
        ordinary = np.setdiff1d(np.arange(512), UNUSUAL)
        order[np.setdiff1d(np.arange(512), positions)] = rng.permutation(ordinary)
    assert np.array_equal(np.sort(order), np.arange(512))
    return order


def assert_changes(original, donor, order):
    expected = np.isin(order, UNUSUAL)
    for a, b in zip(original, donor, strict=True):
        actual = (a != b).any(dim=1).cpu().numpy()
        assert np.array_equal(actual, expected)
    return expected.reshape(-1, SIZE).sum(axis=1).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    layout = p.add_mutually_exclusive_group(required=True)
    layout.add_argument("--seed", type=int)
    layout.add_argument("--order-file", type=Path, help="JSON array of the 512 original window indices")
    p.add_argument("--arm", choices=["ordinary","clip","sequence"], required=True)
    p.add_argument("--spread", action="store_true")
    p.add_argument("--sequence-cap", type=float, default=1.075)
    p.add_argument("--branch", choices=("original","donor","both"), default="both")
    args = p.parse_args()
    if args.order_file and args.spread:
        p.error("--spread applies to a seeded permutation")
    if not (math.isfinite(args.sequence_cap) and args.sequence_cap > 0):
        p.error("--sequence-cap must be finite and positive")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    torch.set_num_threads(2)
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(42)
    checkpoint, = (args.root/"replay-prefix").glob(f"*/2506-{rank}.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GPT(50304, 12, 768).cuda()
    model.compile(dynamic=False)
    opts = initialize(model)
    data = Batches(args.root/"fineweb")
    trigger_hash = hashlib.sha256(data.global_batch(TRIGGER)[0].tobytes()).hexdigest()
    assert trigger_hash == PROVENANCE["trigger"]["raw_uint16_sha256"]
    if args.order_file is None:
        order = permutation(args.seed, args.spread)
    else:
        order = np.asarray(json.loads(args.order_file.read_text()))
        if order.dtype.kind not in ("i", "u") or not np.array_equal(np.sort(order), np.arange(512)):
            raise ValueError("Expected a permutation of window indices 0 through 511")
        order = order.astype(np.int64)
    cap = args.sequence_cap if args.arm == "sequence" else CAP
    idx = torch.as_tensor(order, device="cuda")
    batches = []
    for replaced in (False, True):
        whole = data.local_batch(TRIGGER, 0, replaced=replaced, world_size=1)
        shuffled = tuple(t.index_select(0, idx) for t in whole)
        # Check both inputs and aligned targets, including across rank boundaries.
        invert = idx.argsort()
        assert all(torch.equal(t.index_select(0, invert), ref) for t,ref in zip(shuffled,whole,strict=True))
        batches.append(shuffled)
    occupancy = assert_changes(*batches, order)
    assert sum(occupancy) == 26 and (not args.spread or max(occupancy) == 1)
    local = [tuple(t[rank*256:(rank+1)*256] for t in batch) for batch in batches]
    heldout = data.local_validation(rank, 2)
    assert heldout[1].numel()*2 == 10485760
    def save(name, value):
        if rank == 0:
            target = args.out/name
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
            tmp.replace(target)
    save("config.json", dict(seed=args.seed, spread=args.spread, arm=args.arm, cap=cap, size=SIZE, branch=args.branch,
                             model_seed=42, order=order.tolist(), occupancy=occupancy, trigger_hash=trigger_hash,
                             checkpoint=checkpoint.parent.name, validation_tokens=10485760))
    rows = []
    norms = {}
    branches = (False, True) if args.branch == "both" else (args.branch == "donor",)
    for donor in branches:
        restore(model, opts, state)
        for lag in range(20):
            index = TRIGGER+lag
            batch = local[donor] if lag == 0 else data.local_batch(index, rank, world_size=2)
            if lag == 0 and args.arm != "ordinary":
                if args.arm == "sequence":
                    loss, values = window_sums(model, batch, cap, backend="bk", micro=SIZE, collect=True)
                    expected_norms = 512
                else:
                    loss, values = microbatch_gradients(model, batch, SIZE, cap, collect=True)
                    expected_norms = 32
                assert len(values) == expected_norms and all(math.isfinite(v) for v in values)
                norms["donor" if donor else "original"] = values
                save("norms.json",norms)
            else:
                loss = gradients(model, batch, SIZE)
            dist.all_reduce(loss)
            set_learning_rate(opts, index)
            for opt in opts:
                opt.step()
            model.zero_grad(set_to_none=True)
            valid = validation(model, heldout, SIZE)
            assert math.isfinite(valid)
            rows.append(dict(donor=donor, update=index+1, loss=valid, training=loss.item()/BATCH))
            save("loss.json", rows)
            if rank == 0 and lag in (0, 19):
                print("validation", args.seed, args.arm, donor, lag, valid, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

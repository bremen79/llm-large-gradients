"""Measure the separate pass used to estimate the microbatch norm cap."""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from data import Batches
from microbatch_replay import microbatch_gradients
from native import GPT


def main():
    root, out = map(Path, sys.argv[1:3])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    torch.set_num_threads(2)
    model = GPT(50304, 12, 768).cuda()
    checkpoint, = (root / "replay-prefix").glob(f"*/2506-{rank}.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    del state
    model.compile(dynamic=False)
    batch = Batches(root / "fineweb").local_batch(2505, rank, world_size=2)
    rows = []
    for repeat in range(-1, 5):
        for size in ([8, 16] if repeat % 2 else [16, 8]):
            model.zero_grad(set_to_none=True)
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            _, norms = microbatch_gradients(model, batch, size, math.inf, collect=True)
            cap = torch.tensor(norms, dtype=torch.float64).quantile(.95).item()
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter()-start, dtype=torch.float64, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            assert len(norms) == 512 // size and math.isfinite(cap)
            if rank == 0 and repeat >= 0:
                rows.append(dict(repeat=repeat, size=size, cap=cap, seconds=elapsed.item()))
                tmp = out / "calibration.tmp"
                tmp.write_text(json.dumps(rows, indent=2))
                tmp.replace(out / "calibration.json")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

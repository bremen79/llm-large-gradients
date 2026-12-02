"""Compare BK to per-example autograd on the same physical batch and precision."""
import os
import sys
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from bk_clip import bookkeeping_sums
from clipping_replay import window_sums
from benchmark_bk import gradient_metrics
from native import GPT
from data import Batches


@torch.compile(dynamic=False)
def individual_losses(logits,targets):
    logits=logits.float()
    logits=15*logits*(logits.square()+15**2).rsqrt()
    values=F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction="none")
    return values.reshape_as(targets).sum(1)


def main():
    root,out=map(Path,sys.argv[1:3])
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",device_id=torch.device("cuda",rank))
    assert dist.get_world_size()==2
    torch.manual_seed(42); torch.set_num_threads(2)
    state=torch.load(next((root/"replay-prefix").glob(f"*/2506-{rank}.pt")),map_location="cpu",weights_only=True)
    model=GPT(50304,12,768).cuda()
    model.load_state_dict(state["weights"]);del state
    model.compile(dynamic=False)
    cap=json.loads((root/"runs/replay-dense-01/replay/calibration.json").read_text())["sequence_p95"]
    full=Batches(root/"fineweb").local_batch(2506,0,world_size=1)
    first=217 if rank==0 else 0
    x,y=(v[first:first+16] for v in full)
    a=model.norm1(model.embed(x))
    for block in model.blocks:
        a=block(a)
    losses=individual_losses(model.proj(model.norm2(a)),y)
    params=list(model.parameters()); ref=[torch.zeros_like(p,dtype=torch.float32) for p in params]
    norms=[]
    for i in range(len(losses)):
        grads=torch.autograd.grad(losses[i],params,retain_graph=i+1<len(losses))
        norm=torch.stack([g.detach().float().square().sum(dtype=torch.float64) for g in grads]).sum().sqrt().item()/y.size(1)
        norms.append(norm)
        for s,g in zip(ref,grads):
            s.add_(g,alpha=min(1.,cap/norm))
    for j,p in enumerate(params):
        dist.all_reduce(ref[j]); ref[j]=ref[j].to(p.dtype)
    del grads,losses,a
    results=[]
    for mode in ("direct","ghost","single-sequence-oracle"):
        if mode=="single-sequence-oracle":
            _,found=window_sums(model,(x,y),cap,collect=True)
            found=found[16*rank:16*(rank+1)]
        else:
            _,found=bookkeeping_sums(model,(x,y),cap,micro=16,ghost_head=mode=="ghost",collect=True)
        metrics=gradient_metrics(params,ref)
        diff=[abs(b-a)/a for a,b in zip(norms,found)]
        parts=[None]*2
        dist.all_gather_object(parts,diff)
        metrics.update(method=mode,max_norm_relative_error=max(parts[0]+parts[1]),
                       mean_norm_relative_error=sum(parts[0]+parts[1])/32)
        results.append(metrics)
    if rank==0:
        with (out/"same-batch.json").open("x") as f:json.dump(results,f,indent=2)
        print("SAME BATCH",results,flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()

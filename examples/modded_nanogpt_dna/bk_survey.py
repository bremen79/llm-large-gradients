"""Measure exact per-window directional contributions at a fixed FineWeb checkpoint."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from clipping_replay import window_sums
from data import BATCH, LENGTH, PROVENANCE, Batches
from native import GPT


def metric(model, batch):
    x,y=batch
    _,norms=window_sums(model,batch,math.inf,collect=True)
    # The reference points along the summed unclipped batch gradient.
    direction=[p.grad.detach().float().flatten().clone() for p in model.parameters()]
    norm2=sum(v.double().dot(v.double()).item() for v in direction)
    projections=[]
    for xx,yy in zip(x.split(1),y.split(1)):
        model.zero_grad(set_to_none=True)
        model(xx,yy).backward()
        dots=[p.grad.detach().float().reshape(-1).dot(v) for p,v in zip(model.parameters(),direction)]
        projections.append(torch.stack(dots).sum().double())
    local=torch.stack(projections).cpu().tolist()
    parts=[None]*dist.get_world_size()
    dist.all_gather_object(parts,local)
    shares=np.array([v for part in parts for v in part])/norm2
    # Native embedding gradients are BF16 when the FP32 reference sum is assigned.
    assert abs(shares.sum()-1)<.002,shares.sum()
    assert len(shares)==len(norms)==512
    by_norm=np.argsort(norms)[::-1]
    by_share=np.argsort(shares)[::-1]
    return dict(reference_squared_norm=norm2,share_sum=float(shares.sum()),max_share=float(shares.max()),
                top5_by_share=float(shares[by_share[:5]].sum()),top26_by_share=float(shares[by_share[:26]].sum()),
                top5_by_norm=float(shares[by_norm[:5]].sum()),top26_by_norm=float(shares[by_norm[:26]].sum()),
                trigger_positions=float(shares[219:245].sum()),window_norms=norms,window_shares=shares.tolist())


def main():
    root,out=map(Path,sys.argv[1:3])
    lr=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr)
    dist.init_process_group("nccl",device_id=torch.device("cuda",lr))
    rank,world=dist.get_rank(),dist.get_world_size()
    assert world==2
    torch.set_num_threads(2)
    ck,=list((root/"replay-prefix").glob(f"*/2506-{rank}.pt"))
    model=GPT(50304,12,768).cuda()
    state=torch.load(ck,map_location="cpu",weights_only=True)
    model.load_state_dict(state["weights"]); del state
    model.compile(dynamic=False); model.train()
    batches=Batches(root/"fineweb")
    full=batches.local_validation(0,1)
    assert len(full[1])==10240 and BATCH//LENGTH==512
    assert hashlib.sha256(batches.global_batch(2506)[0].tobytes()).hexdigest()==PROVENANCE["trigger"]["raw_uint16_sha256"]
    outputs=[]
    for i in range(-2,20):
        if i<0:
            label="trigger" if i==-2 else "donor-control"
            batch=batches.local_batch(2506,rank,replaced=(i==-1),world_size=world)
        else:
            label=f"validation-{i:02d}"
            start=512*i+256*rank
            batch=tuple(v[start:start+256] for v in full)
        result=metric(model,batch)
        outputs.append(dict(group=label,**result))
        if rank==0:
            tmp=out/"survey.tmp"; tmp.write_text(json.dumps(outputs));tmp.replace(out/"survey.json")
            print("SURVEY",label,result["top26_by_norm"],result["top26_by_share"],result["max_share"],flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()

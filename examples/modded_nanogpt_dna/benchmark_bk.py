"""Benchmark and replay an exact per-sequence cap at the original FineWeb checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from clipping_replay import calibration_norms, restore, validation, window_sums
from data import BATCH, PROVENANCE, Batches
from native import GPT
from reproduce import gradients, initialize, set_learning_rate


def gradient_metrics(params, reference):
    stats = torch.zeros(4, device="cuda", dtype=torch.float64)
    for p, ref in zip(params, reference, strict=True):
        for a,b in zip(p.grad.detach().reshape(-1).split(1<<22), ref.reshape(-1).split(1<<22)):
            a,b = a.double(),b.double()
            stats += torch.stack((a.dot(a), b.dot(b), a.dot(b), (a-b).square().sum()))
    aa,bb,ab,dd = stats.tolist()
    return dict(cosine=ab/math.sqrt(aa*bb), relative_error=math.sqrt(dd/bb))


def compute(model,batch,mode,cap,collect=False):
    if mode=="ordinary":
        return gradients(model,batch,16), []
    if mode=="explicit":
        return window_sums(model,batch,cap,collect=collect)
    kind, micro = mode.split("-")
    if kind not in ("direct","ghost"):
        raise ValueError(mode)
    backend = "bk-ghost-head" if kind=="ghost" else "bk"
    return window_sums(model,batch,cap,micro=int(micro),backend=backend,collect=collect)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--modes",nargs="+", default=["ordinary","explicit","direct-8","ghost-8","direct-16"])
    parser.add_argument("--validation",action="store_true")
    parser.add_argument("--calibration",action="store_true")
    parser.add_argument("--repeats",type=int,default=4)
    args=parser.parse_args()
    root,out=args.root,args.out
    lr=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr)
    dist.init_process_group("nccl",device_id=torch.device("cuda",lr))
    rank,world=dist.get_rank(),dist.get_world_size()
    assert world==2
    torch.set_num_threads(2)
    torch._dynamo.config.recompile_limit=64
    torch.manual_seed(42)
    prefix=list((root/"replay-prefix").glob("*/2506.ready"))
    assert len(prefix)==1
    state=torch.load(prefix[0].parent/f"2506-{rank}.pt",map_location="cpu",weights_only=True)
    model=GPT(50304,12,768).cuda()
    model.compile(dynamic=False)
    opts=initialize(model)
    batches=Batches(root/"fineweb")
    tokens,_,_=batches.global_batch(2506)
    digest=hashlib.sha256(tokens.tobytes()).hexdigest()
    assert digest==PROVENANCE["trigger"]["raw_uint16_sha256"]
    cap=json.loads((root/"runs/replay-dense-01/replay/calibration.json").read_text())["sequence_p95"]
    def batch(i=0,clean=False):
        return batches.local_batch(2506+i,rank,replaced=clean and i==0,world_size=world)
    def save(name,document):
        if rank==0:
            tmp=out/(name+".tmp")
            tmp.write_text(json.dumps(document,indent=2))
            tmp.replace(out/name)
    def update(lag):
        set_learning_rate(opts,2506+lag)
        for opt in opts: opt.step()
        model.zero_grad(set_to_none=True)
    if args.calibration:
        prev=batches.local_batch(2505,rank,world_size=world)
        trials=[]
        for i in range(-1,args.repeats):
            for mode in (["explicit","bk"] if i%2==0 else ["bk","explicit"]):
                restore(model,opts,state)
                dist.barrier(); torch.cuda.synchronize()
                start=time.perf_counter()
                norms=calibration_norms(model,prev,mode,16)
                torch.cuda.synchronize()
                t=torch.tensor(time.perf_counter()-start,dtype=torch.float64,device="cuda")
                dist.all_reduce(t,op=dist.ReduceOp.MAX)
                assert len(norms)==512
                tau=torch.tensor(norms,dtype=torch.float64).quantile(.95).item()
                if i>=0:
                    trials.append(dict(mode=mode,seconds=t.item(),p95=tau))
            if rank==0: print("CALIBRATION",i, trials[-2:],flush=True)
        save("calibration-timing.json",trials)
        dist.destroy_process_group()
        return
    if args.validation:
        val=batches.local_validation(rank,world)
        records=[]
        for mode in args.modes:
            for clean in (True,False):
                restore(model,opts,state)
                for i in range(20):
                    loss,_=compute(model,batch(i,clean),mode if i==0 else "ordinary",cap)
                    dist.all_reduce(loss)
                    update(i)
                    full_loss=validation(model,val,16)
                    records.append(dict(mode=mode,clean=clean,lag=i,full_validation_loss=full_loss,
                                        training_loss=loss.item()/BATCH))
                save("trajectories.json",records)
                if rank==0: print("TRAJECTORY",mode,clean,records[-1],flush=True)
        dist.destroy_process_group()
        return

    trigger=batch()
    rows=[]; checks=[]
    for clean in (False,True):
        inputs=batch(clean=clean)
        restore(model,opts,state)
        loss,rnorms=compute(model,inputs,"explicit",cap,True)
        ref=[p.grad.detach().clone() for p in model.parameters()]
        for mode in args.modes:
            if mode in ("explicit","ordinary"): continue
            model.zero_grad(set_to_none=True)
            val,norms=compute(model,inputs,mode,cap,True)
            n=torch.tensor(norms,dtype=torch.float64); r=torch.tensor(rnorms,dtype=torch.float64)
            scale=lambda v:(cap/v).clamp_max(1)
            assert len(n)==len(r)==512
            stats=gradient_metrics(model.parameters(),ref)
            stats.update(mode=mode,clean=clean,cap=cap,
                         max_relative_norm_error=((n-r).abs()/r).max().item(),
                         mean_relative_norm_error=((n-r).abs()/r).mean().item(),
                         max_clip_weight_error=(scale(n)-scale(r)).abs().max().item(),
                         clip_decision_disagreements=((n>cap)!=(r>cap)).sum().item(),
                         explicit_clipped=int((r>cap).sum()),output_clipped=int((n>cap).sum()))
            if rank==0: print("CHECK",json.dumps(stats),flush=True)
            checks.append(stats)
            save("gradient-checks.json",checks)
        del ref
    def timed(mode):
        restore(model,opts,state)
        dist.barrier(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        loss,_=compute(model,trigger,mode,cap)
        dist.all_reduce(loss)
        update(0)
        torch.cuda.synchronize()
        t=torch.tensor([time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**30],
                       device="cuda",dtype=torch.float64)
        dist.all_reduce(t,op=dist.ReduceOp.MAX)
        seconds,peak=t.tolist()
        return dict(mode=mode,seconds=seconds,peak_allocated_gib=peak,training_loss=loss.item()/BATCH)
    for mode in args.modes:
        row=timed(mode)
        if rank==0: print("WARM",row,flush=True)
    for i in range(args.repeats):
        for mode in (args.modes if i%2==0 else reversed(args.modes)):
            row=timed(mode); rows.append(row)
            if rank==0: print("TIME",row,flush=True)
            save("trials.json",rows)
    medians={m:statistics.median(r["seconds"] for r in rows if r["mode"]==m) for m in args.modes}
    save("benchmark.json",dict(medians=medians,checks=checks,trials=rows,cap=cap,
            torch_version=torch.__version__,device=torch.cuda.get_device_name(),
            checkpoint=2506,global_tokens=BATCH,trigger_sha256=digest))
    dist.destroy_process_group()


if __name__=="__main__":
    main()

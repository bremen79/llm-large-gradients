"""Paired continuations from the original step-2506 state (native mixed Muon/AdamW)."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from data import BATCH, LENGTH, PROVENANCE, Batches, prefix_hash, validate
from native import GPT
from reproduce import cpu_copy, gradients, initialize, set_learning_rate


MODES = ("raw", "seq_once", "batch_once", "seq_p95_once", "seq_persistent",
         "seq_p95_persistent", "seq_inf_once", "raw_fixed", "seq_fixed")


def measure_full_validation(mode, lag, steps, dense=False):
    if dense or mode in ("raw", "seq_once"):
        return True
    return (mode in ("batch_once", "seq_p95_once", "seq_persistent", "seq_p95_persistent")
            and lag in (0, 1, 2, steps - 1))


def atomicsave(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def capture(model, opts):
    return cpu_copy(dict(weights=model.state_dict(), opts=[o.state_dict() for o in opts],
                         cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()))


def restore(model, opts, state):
    model.load_state_dict(state["weights"])
    for o, saved in zip(opts,state["opts"]):
        o.load_state_dict(cpu_copy(saved))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    model.zero_grad(set_to_none=True)


def gradient_norm(params):
    return torch.stack([p.grad.detach().float().square().sum(dtype=torch.float64) for p in params]).sum().sqrt()


def gather_window_norms(local):
    if not dist.is_initialized():
        return local
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, local)
    return [v for rank_norms in parts for v in rank_norms]


def window_sums(model, batch, cap=math.inf, group=1, collect=False, *, backend="explicit", micro=16):
    if backend in ("bk", "bk-ghost-head"):
        if group != 1:
            raise ValueError("Bookkeeping clips individual sequences")
        from bk_clip import bookkeeping_sums
        loss, norms = bookkeeping_sums(model, batch, cap, micro=micro,
                                      ghost_head=backend=="bk-ghost-head", collect=collect)
        return loss, gather_window_norms(norms) if collect else []
    if backend != "explicit":
        raise ValueError(f"Unknown sequence clipping backend: {backend}")
    x, y = batch
    params = list(model.parameters())
    sums = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    loss = torch.zeros((),device=x.device)
    magnitudes = []
    for i in range(0,len(x),group):
        model.zero_grad(set_to_none=True)
        xb, yb = x[i:i+group], y[i:i+group]
        value = model(xb, yb)  # native sum over scored tokens
        value.backward()
        magnitude = gradient_norm(params).item()/yb.numel()
        if not math.isfinite(magnitude):
            raise FloatingPointError(magnitude)
        weight = min(1.,cap/magnitude) if magnitude else 1.
        # Retain native optimizer units; clipping thresholds use mean-token units.
        for s,p in zip(sums,params):
            s.add_(p.grad,alpha=weight)
        loss += value.detach()
        magnitudes.append(magnitude)
    for p,s in zip(params,sums):
        dist.all_reduce(s)
        p.grad = s.to(p.dtype)
    return loss, gather_window_norms(magnitudes) if collect else magnitudes


def calibration_norms(model, batch, backend, micro):
    if backend == "explicit":
        return window_sums(model, batch, collect=True)[1]
    from bk_clip import bookkeeping_sums
    if backend not in ("bk", "bk-ghost-head"):
        raise ValueError(f"Unknown calibration backend: {backend}")
    _, norms = bookkeeping_sums(model, batch, math.inf, micro=micro,
                                ghost_head=backend=="bk-ghost-head", norms_only=True)
    return gather_window_norms(norms)


@torch.no_grad()
def validation(model, batch, micro):
    x,y=batch
    total=torch.zeros((),device=x.device)
    model.eval()
    for i in range(0,len(x),micro):
        total += model(x[i:i+micro],y[i:i+micro])
    dist.all_reduce(total)
    model.train()
    return total.item()/(y.numel()*dist.get_world_size())


def observations(model, opts, before, rank):
    # Adam and parameter updates are replicated. Muon momentum is rank-sharded.
    result = {"update":[], "adam_first":[], "adam_second":[], "muon_momentum":[]}
    if rank==0:
        result["update"] = [(p.detach().float()-v).cpu() for p,v in zip(model.parameters(),before)]
        for group in opts[0].param_groups:
            for p in group["params"]:
                s = opts[0].state[p]
                result["adam_first"].append(s["exp_avg"].detach().cpu())
                result["adam_second"].append(s["exp_avg_sq"].detach().cpu())
    for group in opts[1].param_groups:
        for p in group["params"]:
            if p in opts[1].state and "momentum" in opts[1].state[p]:
                result["muon_momentum"].append(opts[1].state[p]["momentum"].detach().cpu())
    return result


def compare(current, reference):
    fields={}
    for key in current:
        sums=torch.zeros(4,device="cuda",dtype=torch.float64)
        assert len(current[key])==len(reference[key])
        for a,b in zip(current[key],reference[key]):
            for ac,bc in zip(a.reshape(-1).split(1<<22),b.reshape(-1).split(1<<22)):
                ac,bc=ac.to("cuda",torch.float64),bc.to("cuda",torch.float64)
                diff=ac-bc
                sums+=torch.stack((ac.dot(ac),bc.dot(bc),ac.dot(bc),diff.dot(diff)))
        dist.all_reduce(sums)
        aa,bb,ab,dd=sums.tolist()
        fields.update({key+"_norm": math.sqrt(aa), key+"_reference_norm":math.sqrt(bb),
                       key+"_cos":ab/math.sqrt(aa*bb) if aa*bb else None,
                       key+"_diff":math.sqrt(dd),
                       key+"_relative_diff":math.sqrt(dd/bb) if bb else None})
    return fields


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--prefix",type=Path,required=True,help="Reusable same-config checkpoint directory")
    parser.add_argument("--micro",type=int,default=16)
    parser.add_argument("--clip-backend", choices=("explicit","bk","bk-ghost-head"), default="explicit",
                        help="Per-sequence gradient implementation for the clipped training steps")
    parser.add_argument("--clip-micro",type=int,default=16,
                        help="Sequences per physical microbatch for the bookkeeping backends")
    parser.add_argument("--fast-calibration",action="store_true",
                        help="Use the selected backend to estimate the cap from the preceding batch")
    parser.add_argument("--validation-windows",type=int,default=512)
    parser.add_argument("--steps",type=int,default=20)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    parser.add_argument("--require-branch-checkpoint",action="store_true")
    parser.add_argument("--full-validation-from-lag",type=int,default=0)
    parser.add_argument("--dense-validation",action="store_true",
                        help="Measure full validation at every included lag for all selected modes")
    args=parser.parse_args()
    if args.modes[0]!="raw" or len(set(args.modes))!=len(args.modes):
        parser.error("The raw reference must run first and each mode must appear once")
    if args.clip_micro < 1:
        parser.error("--clip-micro must be positive")
    if not 0 <= args.full_validation_from_lag < args.steps:
        parser.error("Invalid first full validation lag")
    full_lags={mode:[i for i in range(args.full_validation_from_lag,args.steps)
                     if measure_full_validation(mode,i,args.steps,args.dense_validation)] for mode in args.modes}
    rank=int(os.environ["RANK"])
    world=int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",device_id=torch.device("cuda",int(os.environ["LOCAL_RANK"])))
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert world in (1,2,4,8) and args.validation_windows%world==0 and args.steps>=20
    args.output.mkdir(parents=True,exist_ok=True)
    args.prefix.mkdir(parents=True,exist_ok=True)
    if rank==0:
        validate(args.data)
    dist.barrier()
    batches=Batches(args.data)
    extended_shard=None
    if args.steps>20 and rank==0:
        _,shard,_=batches.global_batch(2506+args.steps-1)
        record=PROVENANCE["files"][shard]
        if prefix_hash(args.data/shard,record["full_bytes"])!=record["full_sha256"]:
            raise ValueError("Extended training data do not match the complete published shard")
        extended_shard=dict(name=shard,sha256=record["full_sha256"],bytes=record["full_bytes"])
    full_val=batches.local_validation(rank,world)
    val=tuple(x[:args.validation_windows//world] for x in full_val)
    model=GPT(vocab_size=50304,num_layers=12,model_dim=768).cuda()
    model.compile(dynamic=False)
    opts=initialize(model)
    for p in model.parameters():
        dist.broadcast(p.detach(),0)
    protocol=dict(seed=42,world=world,micro=args.micro,torch=torch.__version__,
                  cuda=torch.version.cuda,hardware=torch.cuda.get_device_name(),
                  upstream="93d11fef6e1a2a2acc3c70a8b745e6e7b649ca14",
                  data_revision=PROVENANCE["revision"],trigger=PROVENANCE["trigger"]["raw_uint16_sha256"])
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    # A checkpoint is reusable only once every rank has finished writing it.
    directory=args.prefix/signature
    directory.mkdir(exist_ok=True)
    checkpoints=sorted(int(p.stem) for p in directory.glob("*.ready"))
    start=checkpoints[-1] if checkpoints else 0
    if args.require_branch_checkpoint and start!=2506:
        raise ValueError("The extension requires the completed common step-2506 checkpoint")
    if start:
        restore(model,opts,torch.load(directory/f"{start}-{rank}.pt",map_location="cpu",weights_only=True))
    if rank==0:
        (args.output/"config.json").write_text(json.dumps(dict(**protocol,start=start,
            clip_backend=args.clip_backend,clip_micro=args.clip_micro,fast_calibration=args.fast_calibration,
            steps=args.steps,validation_windows=args.validation_windows,modes=args.modes,
            full_validation_windows=full_val[1].shape[0]*world,
            full_validation_lags=full_lags,
            extended_shard=extended_shard,adam_betas=opts[0].param_groups[0]["betas"],
            muon_momentum=opts[1].param_groups[0]["mu"],
            cap="2x median or 95th percentile of window norms of previous batch at branch weights",
            metric_validation="first equally sized slice of each rank's native validation stream"),indent=2))
    for step in range(start,2506):
        batch=batches.local_batch(step,rank,world_size=world)
        loss=gradients(model,batch,args.micro)
        dist.all_reduce(loss)
        set_learning_rate(opts,step)
        for o in opts: o.step()
        model.zero_grad(set_to_none=True)
        if (step+1)%100==0 or step<2 or step==2505:
            if rank==0: print("PREFIX",step+1,loss.item()/BATCH,time.time(),flush=True)
        if (step+1)%250==0 or step==2505:
            atomicsave(capture(model,opts),directory/f"{step+1}-{rank}.pt")
            dist.barrier()
            if rank==0: (directory/f"{step+1}.ready").touch()
            dist.barrier()
    state=capture(model,opts)
    ids,_,_=batches.global_batch(2506)
    assert hashlib.sha256(ids.tobytes()).hexdigest()==protocol["trigger"]
    # Freeze the sequence and aggregate thresholds using the preceding clean batch.
    cal=batches.local_batch(2505,rank,world_size=world)
    magnitudes=calibration_norms(model,cal,args.clip_backend if args.fast_calibration else "explicit",args.clip_micro)
    tau=2*float(np.median(magnitudes))
    tau95=float(np.percentile(magnitudes,95))
    seq_caps={"seq_once":tau,"seq_persistent":tau,"seq_fixed":tau,"seq_inf_once":math.inf,
              "seq_p95_once":tau95,"seq_p95_persistent":tau95}
    model.zero_grad(set_to_none=True)
    gradients(model,cal,args.micro)
    batch_tau=gradient_norm(model.parameters()).item()/BATCH
    model.zero_grad(set_to_none=True)
    before_val=validation(model,val,args.micro)
    before_full_val=validation(model,full_val,args.micro)
    parameter_count=sum(p.numel() for p in model.parameters())
    if rank==0:
        (args.output/"calibration.json").write_text(json.dumps(dict(sequence_tau=tau,sequence_p95=tau95,
                batch_tau=batch_tau,calibration_norms=magnitudes,validation_before=before_val,
                full_validation_before=before_full_val),indent=2))
    refs=args.output/"references"
    refs.mkdir(exist_ok=True)
    for mode in args.modes:
        for clean in (True,False):
            restore(model,opts,state)
            case=mode+("_clean" if clean else "_dna")
            output=args.output/(case+".csv")
            if rank==0:
                handle=output.open("w",newline="")
                writer=None
            for i in range(args.steps):
                step=2506+i
                batch=batches.local_batch(step,rank,replaced=clean and i==0,world_size=world)
                fixed=i>0 and mode.endswith("_fixed")
                raw_grad_path=refs/f"raw-clean-input-gradient-{i}.pt"
                if fixed:
                    stored=torch.load(raw_grad_path,map_location="cpu",weights_only=True)
                    for p,g in zip(model.parameters(),stored): p.grad=g.to(p.device)
                    del stored
                    loss=None
                elif mode in seq_caps and (i==0 or mode.endswith("_persistent")):
                    loss,_=window_sums(model,batch,seq_caps[mode],backend=args.clip_backend,micro=args.clip_micro)
                else:
                    loss=gradients(model,batch,args.micro)
                    if mode=="batch_once" and i==0:
                        n=gradient_norm(model.parameters()).item()/BATCH
                        v=min(1.,batch_tau/n) if n else 1.
                        for p in model.parameters(): p.grad.mul_(v)
                if loss is not None: dist.all_reduce(loss)
                # Muon changes its input gradient in place during the optimizer step.
                grad_rms=gradient_norm(model.parameters()).item()/(BATCH*math.sqrt(parameter_count))
                if mode=="raw" and clean and rank==0 and i>0:
                    atomicsave([p.grad.detach().cpu() for p in model.parameters()],raw_grad_path)
                before=[p.detach().float().clone() for p in model.parameters()] if rank==0 else []
                set_learning_rate(opts,step)
                for o in opts: o.step()
                model.zero_grad(set_to_none=True)
                obs=observations(model,opts,before,rank)
                del before
                row=dict(mode=mode,case=case,update=step+1,input_gradient_rms=grad_rms,
                         training_loss=loss.item()/BATCH if loss is not None else None,
                         validation_loss=validation(model,val,args.micro),
                         full_validation_loss=validation(model,full_val,args.micro)
                         if i in full_lags[mode] else None)
                for label,refmode in (("matched",mode),("raw","raw")):
                    path=refs/f"{refmode}-{i}-{rank}.pt"
                    if clean and mode==refmode:
                        reference=obs
                    else:
                        reference=torch.load(path,map_location="cpu",weights_only=True)
                    row.update({f"{label}_{k}":v for k,v in compare(obs,reference).items()})
                    del reference
                if clean: atomicsave(obs,refs/f"{mode}-{i}-{rank}.pt")
                del obs
                if rank==0:
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    print("CONTINUATION",case,i+1,row["validation_loss"],row["matched_update_cos"],flush=True)
            if rank==0: handle.close()
            dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()

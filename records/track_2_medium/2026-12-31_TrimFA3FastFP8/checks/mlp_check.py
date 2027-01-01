"""Per-device #460 MLP forward and gradient comparison, no training involved.

    torchrun --standalone --nproc_per_node=8 mlp_check.py src v04 mlp-results
    python mlp_check.py src v04 mlp-results --summarize
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from statistics import median

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("base",type=Path)
p.add_argument("trial",type=Path)
p.add_argument("out",type=Path)
p.add_argument("--summarize",action="store_true")
args=p.parse_args()
cases=[32768,49152,65536]
if args.summarize:
    rows=[json.loads((args.out/f"rank{r}.json").read_text()) for r in range(8)]
    for t in cases:
        q=[x["tests"][str(t)] for x in rows]
        for k in ["y","dx","dw1","dw2"]:
            tests=[entry[k] for batch in q for entry in batch["checks"]]
            assert len(tests)==24 and all(x["finite"] for x in tests)
            errors=[x["relative_l2"] for x in tests]
            print(t,k,"byte-exact",sum(x["same"] for x in tests),"/24, rel L2 median/max",median(errors),max(errors))
        print(t,"median paired saving (ms)",median(median(x["savings_ms"]) for x in q))
    sys.exit()

import torch
rank=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
sys.path.insert(0,str(args.base.resolve()))
import shape_aware_fp8_mlp as orig

# Isolate registrations. Read the two committed modules, without importing either trainer.
args.out.mkdir(exist_ok=True,parents=True)
name="shape_aware_fp8_mlp.py"
base=(args.base/name).read_bytes()
trial=(args.trial/name).read_bytes()
tmp=args.out/f"trial{rank}.py"
tmp.write_text(trial.decode().replace("medium_jit_activation_fp8::","test_mlp::")
               .replace("medium_channel_projection_fp8::","test_qkv::"))
spec=importlib.util.spec_from_file_location(f"test{rank}",tmp)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)
out=args.out/f"rank{rank}.json"
assert not out.exists()
data=dict(rank=rank,base=hashlib.sha256(base).hexdigest(),trial=hashlib.sha256(trial).hexdigest(),tests={})

def diff(a,b):
    x,y=a.float(),b.float()
    finite=bool(torch.isfinite(y).all() and torch.isfinite(x).all())
    delta=(x-y).abs()
    return dict(same=torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)),
                relative_l2=float(delta.norm()/x.norm().clamp_min(1e-20)),
                peak=float(delta.max()),finite=finite)

def measure(t):
    def execute(f):
        z=f.fused_fp8_mlp(x,w1,w2)
        grads=torch.autograd.grad(z,(x,w1,w2),grad)
        return (z.detach(),*grads)

    checks=[]
    for variant in range(3):
        torch.manual_seed(78376+t+rank*3+variant)
        def draw(shape,scale):
            return torch.empty(shape,device="cuda",dtype=torch.bfloat16).normal_(0,scale)
        x=torch.nn.functional.rms_norm(draw((t,1024),1.),(1024,))
        w1=draw((4096,1024),1/64)
        w2=draw((4096,1024),.008)
        grad=draw((t,1024),.001)
        if variant==0:
            w2.zero_()
        if variant==2:
            x[::29,::17]*=4
            grad[::17]*=10
            w1[:,::29]*=3
        for a in [x,w1,w2]:
            a.requires_grad_(True)
        ref,test=execute(orig),execute(mod)
        ck={k:diff(u,v) for k,u,v in zip(["y","dx","dw1","dw2"],ref,test)}
        assert ck['y']['same'] and ck['dw2']['same'] and all(v['finite'] for v in ck.values())
        checks.append(ck)
        del ref,test
    for f in (orig,mod): execute(f)
    jobs=[]
    for i in range(8):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        for e in events:e.record()
        jobs.append(events)
    torch.cuda.synchronize()
    order=[orig,mod,mod,orig]
    for i,events in enumerate(jobs):
        events[0].record()
        for j,f in enumerate(order if i%2==0 else [mod,orig,orig,mod]):
            for _ in range(4): execute(f)
            events[j+1].record()
    torch.cuda.synchronize()
    vals=[[a.elapsed_time(b)/4 for a,b in zip(es,es[1:])] for es in jobs]
    delta=[(-1)**i*(v[0]+v[3]-v[1]-v[2])/2 for i,v in enumerate(vals)]
    return dict(checks=checks,times_ms=vals,savings_ms=delta)

for t in cases:
    data["tests"][str(t)]=measure(t)
    print(rank,t,median(data["tests"][str(t)]["savings_ms"]),flush=True)
    out.write_text(json.dumps(data))
    torch.cuda.empty_cache()

"""Four-way diagnostic of the transform and the FA3 singleton dimension. No dataset or optimizer. One H100.

Reads the exact attention classes from the parent and three training variants without
initializing a process group or importing the training loop.
"""
import argparse
import ast
import json
import math
import sys
import hashlib
import types
from dataclasses import dataclass
from pathlib import Path
import random
import statistics

def attention_definitions(folder):
    text=(folder/'train_gpt_medium.py').read_text()
    names={'norm','rotary','AttnArgs','CausalSelfAttention','Yarn'}
    nodes=[x for x in ast.parse(text).body if isinstance(x,(ast.ClassDef,ast.FunctionDef))and x.name in names]
    assert len(nodes)==len(names) and {x.name for x in nodes}==names
    return compile(ast.Module(nodes,type_ignores=[]),str(folder/'train_gpt_medium.py'),'exec')

def main(src,dest):
    from check_scope import main as check
    check(src)
    if dest.exists():raise FileExistsError(dest.name)
    sys.path.insert(0,str(src/'trial'))
    import torch
    from torch import nn,Tensor
    import torch.nn.functional as F
    from shifted_rope import HeadTransform
    from shape_aware_fp8_mlp import fp8_qkv_forward
    from kernels import get_kernel
    fa3=get_kernel('devenpzak/flash-attn3-12864',
                   revision='64c1e6d1f2780e7931839f41426ddcdb564a7cb9',trust_remote_code=True)
    lib,=Path(fa3.__file__).parent.glob('_flash_attn3_cuda_*.so')
    assert hashlib.sha256(lib.read_bytes()).hexdigest()=='9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b'
    assert 'H100' in torch.cuda.get_device_name(0)
    assert torch.__version__.startswith('2.10.0')
    torch.cuda.set_device(0)
    torch._dynamo.config.recompile_limit=64
    torch.manual_seed(174156)
    gen=random.Random(164891)
    ns=dict(grad_accum_steps=1,world_size=8,math=math,torch=torch,nn=nn,Tensor=Tensor,F=F,dataclass=dataclass,
            HeadTransform=HeadTransform,fp8_qkv_forward=fp8_qkv_forward,flash_attn_interface=fa3.flash_attn_interface,
            args=types.SimpleNamespace(block_size=128,train_max_seq_len=4096,val_batch_size=2097152),
            device=torch.device('cuda:0'),__name__=__name__)
    arms=('base','trial','squeeze','both')
    package={k:dict(ns) for k in arms}
    for k in arms:exec(attention_definitions((src if k in ('base','trial') else Path(__file__).resolve().parent)/k),package[k])
    dtype=torch.bfloat16
    def random_tensor(*size,scale=1.,grad=True):
        return (torch.randn(*size,device='cuda',dtype=dtype)*scale).requires_grad_(grad)
    def rel(v,w):
        with torch.no_grad():
            x,y=v.float(),w.float()
            assert x.shape==y.shape and v.dtype==w.dtype
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            return float(((x-y).norm()/y.norm().clamp_min(1e-10)).item())
    net={k:package[k]['CausalSelfAttention'](1024,128,8) for k in arms}
    models={k:torch.compile(net[k],dynamic=False,fullgraph=True) for k in arms}
    # n, partial offset, route, enabled VE, additional MUDD value, evaluation
    cases=[
        (16384,False,False,True,False,False),
        (16384,True,False,True,False,False),
        (49152,True,True,True,False,False),
        (65536,False,True,False,False,False),
        (65536,False,True,True,False,False),
        (65536,True,True,True,False,False),
        (65536,True,True,True,True,False),
        (65536,False,False,False,False,False),
        (65536,False,False,True,False,False),
        (65536,True,False,True,False,False),
        (65536,True,False,True,True,False),
        (16384,True,True,True,True,True)
    ]
    @torch.no_grad()
    def change_suffix(x,cut):
        z=x.detach().clone()
        z[:,cut:]=torch.randn_like(z[:,cut:])
        return z
    def step(case):
        n,shift,fp8,ve,mudd,evaluation=case
        yarn=package['base']['Yarn'](128,262144)
        old=3
        long=27 if (evaluation or (n==65536 and not fp8)) else (13 if n==65536 else 3)
        for window in (7,11,13):
            if window>long:break
            yarn.apply(old,window)
            old=window
        for k in arms:net[k].train(not evaluation)
        x=random_tensor(1,n,1024)
        w=random_tensor(4096,1024,scale=1/32)
        a=random_tensor(8,16,scale=.15)
        v=random_tensor(n,1024,scale=.25)if ve else None
        # The trainer supplies the gate weight even for the precomputed (MUDD)
        # branch. It is then a presence guard and has no gradient in this layer.
        g=random_tensor(8,16,scale=.15,grad=not mudd)if ve else None
        m=random_tensor(1,n,8,128,scale=.1)if mudd else None
        h=random_tensor(1,n,8,1,scale=.2)if mudd else None
        loc=[0,1397,4096]
        while loc[-1]<n:
            loc.append(min(n,loc[-1]+(2563 if len(loc)%2 else 1533)))
        seqlens=torch.tensor(loc+[n]*4,device='cuda',dtype=torch.int32)
        lambdas=torch.tensor([1.,.8],device='cuda',dtype=torch.float32,requires_grad=True)
        grad=random_tensor(1,n,1024,grad=False)
        features={'x':x,'w':w,'out_gate':a,'scalars':lambdas,'value':v,'value_gate':g,'mudd':m,'pre_gate':h}
        features={k:f for k,f in features.items()if f is not None and f.requires_grad}
        assert ('pre_gate' in features)==mudd and ('value' in features)==ve
        args={k:package[k]['AttnArgs'](v,lambdas,seqlens,128*(long if shift else min(11,long//2)),yarn.cos,yarn.sin,
                                yarn.attn_scale,shift,a,g,h,fp8)for k in arms}
        def run(k,X=x):
            y=models[k]((X,m)if mudd else X,args[k],w)
            if evaluation:return {'y':y}
            gs=torch.autograd.grad(y,list(features.values()),grad)
            return {'y':y.detach(),**dict(zip(features,gs))}
        if evaluation:
            with torch.no_grad():
                ev={k:run(k)['y'] for k in arms}
                assert all(torch.equal(y,ev['base']) for y in ev.values())
                print('PASS unchanged evaluation',case,flush=True)
                return dict(case=list(case),equal=True)
        b=run('base')
        diffs={}
        sensitivities={}
        t=run('trial')
        cut=2503
        z=change_suffix(x,cut).requires_grad_(True)
        for k in arms:
            r=run(k) if k!='trial' else t
            refs=b if k in ('base','squeeze') else t
            assert torch.equal(r['y'],refs['y'])
            diffs[k]={j:rel(r[j],b[j]) for j in b}
            sensitivities[k]={j:rel(r[j],refs[j]) for j in b}
            assert diffs[k]['y']<.018 and max(q for j,q in diffs[k].items() if j!='scalars')<.045
            changed=models[k]((z,m)if mudd else z,args[k],w).detach()
            assert torch.equal(changed[:,:cut],r['y'][:,:cut])
            assert not torch.equal(changed[:,cut:],r['y'][:,cut:])
            del changed,refs,r
        del b,t,z
        # This is a full attention block including projection, gates, FA3 and VJP.
        # Report stochastic timing as an integration diagnostic only.
        graphs={};times={k:[] for k in arms}
        for k in arms:
            for _ in range(2):run(k)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                result=run(k)
            graphs[k]=(graph,result)
            graph.replay()
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for j in range(18):
            for k in gen.sample(arms,len(arms)):
                graph=graphs[k][0]
                graph.replay()
                start.record()
                for _ in range(5):graph.replay()
                end.record()
                end.synchronize()
                if j>=3:times[k].append(round(start.elapsed_time(end)/5,6))
        assert all(len(times[k])==15 for k in arms)
        med={k:statistics.median(times[k])for k in arms}
        print('PASS block',case,med,flush=True)
        return dict(case=list(case),differences=diffs,repeat_or_squeeze=sensitivities,prefix=True,med_ms=med,times_ms=times)
    with dest.open('x') as fp,torch.cuda.stream(torch.cuda.Stream()):
        for case in cases:
            record=step(case)
            print(json.dumps(record),file=fp,flush=True)
    print('DONE',flush=True)

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    o=p.parse_args()
    main(o.source.resolve(),o.output)


"""Explore learned scale gradients and the document boundary on one H100. No training data."""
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
    # Synthetic controls. Each tuple is local tokens, shifted, long window,
    # value embeddings, MUDD, two learned scales, input mode.
    cases=[
        (16384, True,3,True,False,(.5,1.),'normal'),
        (32768,False,3,False,False,(.5,1.),'normal'),
        (49152,True,3,True,False,(.5,1.),'normal'),
        (65536,True,13,True,False,(1.,.8),'normal'),
        (65536,True,13,True,False,(.5,1.),'normal'),
        (65536,False,13,False,False,(.5,1.),'normal'),
        (65536,True,27,True,True,(.5,1.),'normal'),
        (65536,False,27,True,False,(1.,.8),'normal'),
        (16384,True,3,True,False,(.5,1.),'small'),
        (16384,True,3,True,False,(.5,1.),'zero_rows'),
    ]

    def measure(pair):
        left,right=pair
        u,v=left.detach().float(),right.detach().float()
        assert u.shape==v.shape and left.dtype==right.dtype
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        nr=v.norm()
        nu=u.norm()
        delta=(u-v).norm()
        result=dict(abs=float(delta),ref=float(nr),test=float(nu),rel=float(delta/nr.clamp_min(1e-15)))
        if min(float(nr),float(nu))>1e-10:
            result['cos']=float(torch.dot(u.flatten(),v.flatten())/(nr*nu))
        return result
    def step(case,seed):
        torch.manual_seed(seed)
        n,shift,long,ve,mudd,scales,mode=case
        fp8=long<=13 and n>=49152
        yarn=package['base']['Yarn'](128,262144)
        old=3
        for window in (7,11,13):
            if window>long:break
            yarn.apply(old,window)
            old=window
        for k in arms:net[k].train(True)
        x=random_tensor(1,n,1024,scale=.002 if mode=='small' else 1.)
        if mode=='zero_rows':
            with torch.no_grad():x[:,[0,1396,1397,1398,n-1],:]=0
        w=random_tensor(4096,1024,scale=1/32)
        a=random_tensor(8,16,scale=.15)
        v=random_tensor(n,1024,scale=.25)if ve else None
        g=random_tensor(8,16,scale=.15,grad=not mudd)if ve else None
        m=random_tensor(1,n,8,128,scale=.1)if mudd else None
        h=random_tensor(1,n,8,1,scale=.2)if mudd else None
        loc=[0,1397,4096]
        while loc[-1]<n:loc.append(min(n,loc[-1]+(2563 if len(loc)%2 else 1533)))
        seqlens=torch.tensor(loc+[n]*4,device='cuda',dtype=torch.int32)
        lambdas=torch.tensor(scales,device='cuda',dtype=torch.float32,requires_grad=True)
        grad=random_tensor(1,n,1024,grad=False)
        features={'x':x,'w':w,'out_gate':a,'scalars':lambdas,'value':v,'value_gate':g,'mudd':m,'pre_gate':h}
        features={k:f for k,f in features.items()if f is not None and f.requires_grad}
        args={k:package[k]['AttnArgs'](v,lambdas,seqlens,128*(long if shift else min(11,long//2)),yarn.cos,yarn.sin,
                                yarn.attn_scale,shift,a,g,h,fp8)for k in arms}
        def run(k,X=x):
            y=models[k]((X,m)if mudd else X,args[k],w)
            gs=torch.autograd.grad(y,list(features.values()),grad)
            return {'y':y.detach(),**dict(zip(features,gs))}
        cut=loc[1]
        with torch.no_grad():
            z=x.detach().clone()
            z[:,cut:]=torch.randn_like(z[:,cut:])
            if shift:
                weight=scales[0]*w[:3072]
                qkv=fp8_qkv_forward(x,weight)if fp8 else F.linear(x,weight)
                q,k,vk=HeadTransform.apply(qkv,yarn.cos,yarn.sin,True)
                q0,k0,unused=HeadTransform.apply(qkv,yarn.cos,yarn.sin,False)
                assert torch.equal(q,q0)
                for lo in (32,96):
                    assert torch.equal(k[:,cut,:,lo:lo+32],k0[:,cut-1,:,lo:lo+32])
                    assert torch.equal(k[:,cut,:,lo-32:lo],k0[:,cut,:,lo-32:lo])
                del qkv,weight,q,k,q0,k0,vk,unused
        z.requires_grad_(True)
        answers={}
        for k in arms:
            current=run(k)
            changed=models[k]((z,m)if mudd else z,args[k],w).detach()
            assert torch.equal(current['y'][:,:cut],changed[:,:cut])
            assert not torch.equal(current['y'][:,cut:],changed[:,cut:])
            answers[k]=current
            del changed
        assert torch.equal(answers['trial']['y'],answers['both']['y'])
        assert torch.equal(answers['base']['y'],answers['squeeze']['y'])
        stats={}
        for l,r in [('both','base'),('trial','base'),('squeeze','base'),('both','squeeze'),('both','trial')]:
            stats[l+'-'+r]={k:measure((answers[l][k],answers[r][k])) for k in ('y','x','w','scalars')}
        return dict(case=case,seed=seed,fp8=fp8,prefix_cut=cut,unmodified_view_output=True,
                    shift_boundary=bool(shift),scale_grad={k:y['scalars'].tolist() for k,y in answers.items()},comparisons=stats)
    with dest.open('x')as f:
        for case in cases:
            for seed in (28741,28742,28743):
                row=step(case,seed)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print('PASS',seed,case,flush=True)
    print('DONE',flush=True)

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    o=p.parse_args()
    main(o.source.resolve(),o.output)

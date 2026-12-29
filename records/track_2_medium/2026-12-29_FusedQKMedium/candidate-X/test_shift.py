"""Boundary and all-head adjoint tests for finite BF16 inputs, followed by full-shape timings."""
from pathlib import Path
import sys, json, random, statistics
import torch
import torch.nn.functional as F
from shifted_rope import HeadTransform
d='cuda'
torch.set_default_device('cuda:0')
torch.cuda.set_device(0)
torch.manual_seed(8207)
torch._dynamo.config.recompile_limit=64
rng=random.Random(1955)
def yarn(n):
    a=(1/1024)**torch.linspace(0,1,32,dtype=torch.float32)
    w=torch.outer(torch.arange(n,dtype=torch.float32),torch.cat((a,a*0)))
    return w.cos().bfloat16(),w.sin().bfloat16()
def ref(x,c,s,m,high=False):
    q,k,v=x.view(1,-1,24,128).chunk(3,dim=2)
    def rot(b):
        z=F.rms_norm(b.double(),(128,),eps=2**-23) if high else F.rms_norm(b,(128,))
        a,b=z.chunk(2,-1)
        f,g=c[None,:z.shape[1],None,:],s[None,:z.shape[1],None,:]
        return torch.cat((a*f+b*g,a*(-g)+b*f),3)
    q,k=rot(q),rot(k)
    if m:
        k[:,1:,:,32:64]=k[:,:-1,:,32:64].clone()
        k[:,1:,:,96:]=k[:,:-1,:,96:].clone()
    return q,k,v
def fast(x,c,s,m):return HeadTransform.apply(x,c,s,m)
def run(fn,x,c,s,m,g):
    q,k,v=fn(x,c,s,m)
    vjp=torch.autograd.grad((q,k,v),x,grad_outputs=g)[0]
    return q,k,v,vjp
def error(v,r):
    delta=(v.float()-r.float())
    return float((delta.norm()/r.float().norm().clamp_min(1e-20)).item())
def small():
    for n in [2,4,16,128,2048]:
        c,s=yarn(n)
        x=torch.randn(1,n,3072,dtype=torch.bfloat16,requires_grad=True)
        x.data[:,0].mul_(.03)
        for m in (True,False):
            for strided in (0,1,2):
                if strided==0:g=torch.randn(3,1,n,8,128,dtype=torch.bfloat16).unbind()
                elif strided==1:g=torch.randn(1,n,3,8,128,dtype=torch.bfloat16).unbind(2)
                else:g=torch.randn(1,n,3,8,256,dtype=torch.bfloat16).unbind(2);g=[u[...,::2] for u in g]
                a=run(fast,x,c,s,m,g)
                b=run(ref,x,c,s,m,g)
                z=run(lambda *k:ref(*k,high=True),x,c,s,m,g)
                for u,w,r in zip(a,b,z):
                    assert torch.isfinite(u).all() and u.shape==w.shape
                    assert error(u,w)<.013
                    assert error(u,r)<.009
                assert torch.equal(a[2],b[2])
                assert torch.equal(a[3].view(1,n,3,8,128)[:,:,2],g[2])
                if m:
                    q0,k0,v0=fast(x,c,s,False)
                    assert torch.equal(a[0],q0)
                    for lo in (32,96):
                        assert torch.equal(a[1][:,:1,:,lo:lo+32],k0[:,:1,:,lo:lo+32])
                        assert torch.equal(a[1][:,1:,:,lo:lo+32],k0[:,:-1,:,lo:lo+32])
                        assert torch.equal(a[1][...,lo-32:lo],k0[...,lo-32:lo])
        # A copied K has two uses in the adjoint and the discarded last stationary slot has none.
        x=torch.zeros((1,n,3072),device=d,dtype=torch.bfloat16,requires_grad=True)
        q,k,v=fast(x,c,s,True)
        g=torch.zeros_like(k)
        g[...,32:64]=1.
        g[...,96:]=1.
        dx=torch.autograd.grad(k,x,grad_outputs=g)[0].view(1,n,3,8,128)
        assert torch.count_nonzero(dx[:,:,0])==0 and torch.count_nonzero(dx[:,:,2])==0
        for begin in (32,96):
            assert torch.count_nonzero(dx[:,:,1,:,begin-32:begin])==0
            u=dx[:,:,1,:,begin:begin+32]
            assert torch.count_nonzero(u[:,-1])==0
            assert (u[:,0]==torch.tensor(2*(2**11.5),dtype=torch.bfloat16)).all()
            if n>2:assert (u[:,1:-1]==torch.tensor(2**11.5,dtype=torch.bfloat16)).all()
    print('PASS boundaries, 8 heads, strided gradients, FP64 reference')
def complete():
    base=torch.compile(ref,dynamic=False,fullgraph=True)
    trial=torch.compile(fast,dynamic=False,fullgraph=True)
    for n in (65536,16384,32768,49152):
        for shift in [True,False]:
            c,s=yarn(n)
            x=torch.randn(1,n,3072,dtype=torch.bfloat16,requires_grad=True)
            g=torch.randn(1,n,3,8,128,dtype=torch.bfloat16).unbind(2)
            b=run(base,x,c,s,shift,g)
            z=run(trial,x,c,s,shift,g)
            diffs=[error(u,w) for u,w in zip(z,b)]
            print('relative error',n,shift,diffs)
            assert max(diffs)<.003
            timing={'base':[],'trial':[]};graphs={}
            for name,f in [('base',base),('trial',trial)]:
                for _ in range(2):run(f,x,c,s,shift,g)
                gr=torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr,stream=torch.cuda.current_stream()):ans=run(f,x,c,s,shift,g)
                graphs[name]=(gr,ans)
                gr.replay()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for i in range(24):
                for name in rng.sample(list(graphs),2):
                    gr=graphs[name][0];gr.replay();a.record()
                    for _ in range(10):gr.replay()
                    b.record();b.synchronize()
                    if i>=4:timing[name].append(round(a.elapsed_time(b)*100,3))
            med={k:round(statistics.median(v),2)for k,v in timing.items()}
            print('timing',n,shift,med)
            with open(sys.argv[1],'a')as f:print(json.dumps(dict(n=n,shift=shift,rel=diffs,med=med,timings=timing)),file=f)
with torch.cuda.stream(torch.cuda.Stream()):
    small()
    complete()
print('DONE')

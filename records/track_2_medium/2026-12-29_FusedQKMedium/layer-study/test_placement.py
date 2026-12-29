"""Is the store-side rule itself useful? Forward-only, no dataset or optimizer.
The alternative rereads an entire previous K head and normalizes it for the
stationary positions, as done for other layouts in Track 1. The only use is
an attribution experiment. No alternative kernel is imported by the trainer.
"""
import torch
import triton
import triton.language as tl
import json,sys,statistics,random
from pathlib import Path

@triton.jit
def _read_previous(X, Cos, Sin, Q, K, T: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    is_k = tl.program_id(1)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    t, h = r // 8, r % 8
    col = tl.arange(0, 64)
    off = t[:, None] * 3072 + is_k * 1024 + h[:, None] * 128 + col[None, :]
    x = tl.load(X + off).to(tl.float32)
    y = tl.load(X + off + 64).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x + y*y, 1) * (1.0/128) + 1.1920928955078125e-7)
    trig = t[:, None] * 64 + col[None, :]
    a = tl.load(Cos + trig).to(tl.float32)
    b = tl.load(Sin + trig).to(tl.float32)
    u, v = x * inv[:, None], y * inv[:, None]
    q, k = u*a + v*b, v*a - u*b
    # The producer variant assigns these lanes directly when processing
    # the previous token. This alternative assigns output token t itself.
    if is_k == 1:
        prev = off - 3072
        px = tl.load(X + prev, t[:, None] > 0, 0).to(tl.float32)
        py = tl.load(X + prev + 64, t[:, None] > 0, 0).to(tl.float32)
        pinv = tl.rsqrt(tl.sum(px*px + py*py, 1) * (1.0/128) + 1.1920928955078125e-7)
        sh = (t[:, None] > 0) & (col[None, :] >= 32)
        q = tl.where(sh, px * pinv[:, None], q)
        k = tl.where(sh, py * pinv[:, None], k)
    ptr = tl.where(is_k == 0, Q, K)
    here = t[:, None]*1024 + h[:, None]*128 + col[None, :]
    tl.store(ptr + here, q)
    tl.store(ptr + here + 64, k)

def run(n,rng):
    from shifted_rope import _norm_rotate
    shape=(1,n,8,128)
    dtype=torch.bfloat16
    t=torch.arange(n,dtype=torch.float32,device='cuda')
    f=(1/1024)**torch.linspace(0,1,32,dtype=torch.float32,device='cuda')
    angles=torch.outer(t,torch.cat((f,f*0)))
    c,s=[fn(angles).to(dtype)for fn in (torch.cos,torch.sin)]
    assert torch.all(c[:,32:]==1)and torch.all(s[:,32:]==0)
    z=torch.randn((1,n,3072),device='cuda',dtype=dtype)
    def buffers():return tuple(torch.full(shape,float('nan'),dtype=dtype,device='cuda') for _ in range(2))
    def produce(q,k,shift=True):_norm_rotate[(n//2,2)](z,c,s,q,k,None,None,n,shift,False,1024,1024,0,16,num_warps=8)
    def read(q,k):_read_previous[(n//2,2)](z,c,s,q,k,n,16,num_warps=8)
    variants={'read':read,'produce':produce}
    out={key:buffers()for key in variants}
    q0,k0=buffers()
    produce(q0,k0,False)
    assert torch.isfinite(q0).all() and torch.isfinite(k0).all()
    graphs={}
    for key,fn in variants.items():
        q,k=out[key]
        fn(q,k)
        assert torch.equal(q,q0)
        for j in (0,64):
            assert torch.equal(k[...,j:j+32],k0[...,j:j+32])
            assert torch.equal(k[:,:1,:,j+32:j+64],k0[:,:1,:,j+32:j+64])
            assert torch.equal(k[:,1:,:,j+32:j+64],k0[:,:-1,:,j+32:j+64])
        gr=torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr,stream=torch.cuda.current_stream()):
            fn(q,k)
        graphs[key]=gr
        gr.replay()
    assert all(torch.equal(a,b)for a,b in zip(out['read'],out['produce']))
    # Keep the input, outputs, launch geometry and graph machinery fixed.
    # Each sample uses ten replays. The first four pairs are excluded.
    times={key:[] for key in variants}; order=[]
    a,b=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
    for j in range(28):
        keys=['read','produce']
        if j%2==0:
            swap=rng.random()<.5
        if swap==(j%2==0):keys.reverse()
        if j>=4:order.append(keys[0])
        for key in keys:
            g=graphs[key]
            g.replay();a.record()
            for _ in range(10):g.replay()
            b.record();b.synchronize()
            if j>=4:times[key].append(round(a.elapsed_time(b)*100,5))
    assert order.count('read')==order.count('produce')==12
    med={k:statistics.median(seq)for k,seq in times.items()}
    print('PASS',n,'all output elements, median us',med,flush=True)
    return dict(n=n,first=order,median_us=med,timing_us=times,equal=True)
def main(path,src):
    assert __debug__ and not path.exists()
    sys.path.insert(0,str(src/'trial'))
    assert 'H100' in torch.cuda.get_device_name(0) and torch.__version__.startswith('2.10.0')
    torch.cuda.set_device(0)
    torch.manual_seed(11998)
    rng=random.Random(4391)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with path.open('x')as f,torch.cuda.stream(stream):
        for n in (16384,32768,49152,65536):print(json.dumps(run(n,rng)),file=f,flush=True)
    stream.synchronize()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    a=p.parse_args()
    main(a.output,a.source.resolve())

"""Single H100, backward-only control. No model training, data or communication.

The alternative keeps the same RMS/rotation adjoint and either 1) writes
dQ,dK at the final stride with a second launch for dV or 2) writes a dense
dQK and packs it with dV in another launch. Compare to the real trainer.
"""
from pathlib import Path
import json, random, statistics, sys
import torch
import triton
import triton.language as tl


@triton.jit
def _d_qk(X, Cos, Sin, Q, K, DX, T: tl.constexpr, SHIFT: tl.constexpr,
          SQ: tl.constexpr, SK: tl.constexpr, OUT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    is_k = tl.program_id(1)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    t, h = r // 8, r % 8
    col = tl.arange(0, 64)
    off = t[:, None] * 3072 + is_k * 1024 + h[:, None] * 128 + col[None, :]
    x = tl.load(X + off).to(tl.float32)
    y = tl.load(X + off + 64).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, 1) * (1.0 / 128) + 1.1920928955078125e-7)
    trig = t[:, None] * 64 + col[None, :]
    a = tl.load(Cos + trig).to(tl.float32)
    b = tl.load(Sin + trig).to(tl.float32)
    ptr = tl.where(is_k == 0, Q, K)
    stride = tl.where(is_k == 0, SQ, SK)
    here = t[:, None] * stride + h[:, None] * 128 + col[None, :]
    shift = (is_k == 1) & (col[None, :] >= 32)
    dst = here + tl.where(shift, stride, 0) if SHIFT else here
    valid = ((t[:, None] < T - 1) | (~shift)) if SHIFT else True
    q = tl.load(ptr + dst, valid, 0).to(tl.float32)
    k = tl.load(ptr + dst + 64, valid, 0).to(tl.float32)
    if SHIFT:
        if (pid == 0) & (is_k == 1):
            first = (t[:, None] == 0) & (col[None, :] >= 32)
            q += tl.load(ptr + here, first, 0).to(tl.float32)
            k += tl.load(ptr + here + 64, first, 0).to(tl.float32)
    du, dv = q * a - k * b, q * b + k * a
    dot = tl.sum(x * du + y * dv, 1) * (1.0 / 128)
    coeff = dot * inv * inv * inv
    out = t[:, None] * OUT + is_k * 1024 + h[:, None] * 128 + col[None, :]
    tl.store(DX + out, du * inv[:, None] - x * coeff[:, None])
    tl.store(DX + out + 64, dv * inv[:, None] - y * coeff[:, None])


@triton.jit
def _join(DQK, DV, DX, SV: tl.constexpr, DENSE: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, 1024)
    if DENSE:
        j = tl.program_id(1)
        if j < 2:
            tl.store(DX + t*3072 + j*1024 + c, tl.load(DQK + t*2048 + j*1024 + c))
        else:
            tl.store(DX + t*3072 + 2048 + c, tl.load(DV + t*SV + c))
    else:
        tl.store(DX + t*3072 + 2048 + c, tl.load(DV + t*SV + c))


def run(n, shift, packed_input, rng):
    from shifted_rope import _norm_rotate
    def normal(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    x = normal(1,n,3072)
    if packed_input:
        q,k,v = normal(1,n,3,8,128).unbind(2)
    else:
        q,k,v = normal(3,1,n,8,128).unbind(0)
    sq, sk, sv = (w.stride(1) for w in (q,k,v))
    assert sq == sk == sv == (3072 if packed_input else 1024)
    freq = (1/1024)**torch.linspace(0,1,32,device='cuda')
    theta = torch.outer(torch.arange(n,device='cuda',dtype=torch.float32), torch.cat([freq, freq*0]))
    c, s = theta.cos().bfloat16(), theta.sin().bfloat16()
    names = ['fused','split','dense']
    buf = {k:torch.full_like(x, float("nan")) for k in names}
    tmp = torch.full((n,2048),float("nan"),device='cuda',dtype=torch.bfloat16)

    def launch(key):
        grid=(n//2,2)
        out=buf[key]
        if key=='fused':
            _norm_rotate[grid](x,c,s,q,k,out,v,n,shift,True,sq,sk,sv,16,num_warps=8)
        else:
            dense=key=='dense'
            _d_qk[grid](x,c,s,q,k,tmp if dense else out,n,shift,sq,sk,2048 if dense else 3072,16,num_warps=8)
            _join[(n,3 if dense else 1)](tmp,v,out,sv,dense,num_warps=4)

    graphs = {}
    def check():
        for key in names:
            assert torch.isfinite(buf[key]).all()
            assert torch.equal(buf[key][...,2048:],v.reshape(1,n,1024))
        errors={}
        for key in names[1:]:
            a,b = buf[key][...,:2048],buf['fused'][...,:2048]
            errors[key] = {'equal':torch.equal(a,b), 'rel':float((a.float()-b.float()).norm()/b.float().norm())}
            assert errors[key]['rel'] < 0.001
        return errors
    for key in names:
        launch(key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            launch(key)
        graphs[key]=graph
    before = check()
    for t in [q,k,v]:
        t.copy_(normal(*t.shape))
    # Update buffers to detect stale results and missing lanes during replay.
    for key in names:
        buf[key].fill_(float('nan'))
        tmp.fill_(float('nan'))
        graphs[key].replay()
    after = check()
    a,b=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
    times={k:[]for k in names}
    sequences=[]
    for block in range(9):
        p=rng.sample(names,3)
        for i in range(3):
            order=p[i:]+p[:i]
            if block:sequences.append(order)
            for key in order:
                g=graphs[key]
                g.replay()
                a.record()
                for _ in range(5):g.replay()
                b.record()
                b.synchronize()
                if block:times[key].append(round(a.elapsed_time(b)*200,5))
    med={k:statistics.median(v)for k,v in times.items()}
    print('PASS backward',n,shift,sv,med,flush=True)
    return dict(tokens=n,shift=shift,stride=sv,timing_us=times,median_us=med,
                order=sequences,before=before,after=after,finite=True,dv_exact=True)


def main(out,src):
    sys.path.insert(0,str(src/'trial'))
    assert __debug__ and torch.__version__.startswith('2.10.0')
    assert 'H100' in torch.cuda.get_device_name(0)
    torch.cuda.set_device(0)
    torch.manual_seed(3415)
    rng=random.Random(817)
    st=torch.cuda.Stream()
    st.wait_stream(torch.cuda.default_stream())
    with out.open('x') as fp,torch.cuda.stream(st):
        for n in (16384,32768,49152,65536):
            for shift in (False,True):
                for packed in (False,True):
                    print(json.dumps(run(n,shift,packed,rng),allow_nan=False),file=fp,flush=True)
    st.synchronize()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    a=p.parse_args()
    main(a.out,a.source.resolve())

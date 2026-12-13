"""Run from the repository root with PYTHONPATH=. on one H100, outside timed runs."""
import torch
from track_1_short.model import flat_vjp as attn
from track_1_short.perf.kernels import cplm, ngram_embed as ng
from track_1_short.signscatter import signed
from track_1_short.ngram_table import GRAD_ACCUM_DTYPE

torch.manual_seed(422)
dev = 'cuda'


def rand(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device=dev)


def ids(n):
    return torch.randint(32, (n,), device=dev, dtype=torch.int32)


def perturb(x, start, end):
    y = x.clone()
    y[start:end] = -y[start:end] + 1
    return y


def equal(x, y):
    assert torch.equal(x, y) and torch.isfinite(x).all()


def attention():
    windows = {16384: (128, 128), 32768: (384, 256), 40960: (640, 640), 49152: (640, 384)}
    for tokens, dv in attn.fw_cfg:
        fw, bw = windows[tokens]
        heads = 6 if dv == 64 else 3
        n = tokens * 6 // heads
        edges = [0, 1, 97, 521, *range(1403, n, 1024), n]
        cu = torch.tensor(edges, device=dev, dtype=torch.int32)
        q, k, v = rand(n, heads, 64), rand(n, heads, 64), rand(n, heads, dv)

        def run(key, val):
            return attn.online_attention(q, key, val, cu, 1024, 0.125, fw, bw)

        y, lse, bounds = run(k, v)
        attn.flat_backward(rand(*v.shape), q, k, v, y, lse, cu, 1024, 0.125, bw, bounds)
        for start, end, keep in [(837, n, slice(837)), (0, 521, slice(521, None))]:
            z, l, _ = run(perturb(k, start, end), perturb(v, start, end))
            equal(y[keep], z[keep])
            equal(lse[:, keep], l[:, keep])
            assert not torch.equal(y, z)
        print('attention PASS', tokens, dv)


def copy_pointer():
    n = 8192
    q, k, sink = rand(n, 128), rand(n, 128), rand(128)
    tok, tgt = ids(n), ids(n)
    cu = torch.tensor([0, 97, 521, n], device=dev, dtype=torch.int32)
    for band in [2048, 8192]:
        def run(key, x):
            return cplm.copy_sink_probs(q, key, sink, x, tgt, cu, band)

        p, a = run(k, tok)
        for start, end, keep in [(837, n, slice(838)), (0, 521, slice(521, None))]:
            z, b = run(perturb(k, start, end), perturb(tok, start, end))
            equal(p[keep], z[keep])
            equal(a[keep], b[keep])
            assert not torch.equal(a, b)
        for i in [0, 97, 521, 837, 2048, 4096, 6145, 8191]:
            left = max(0 if i < 97 else 97 if i < 521 else 521, (i // band - 1) * band)
            keys = torch.cat([k[left:i], sink[None]])
            w = ((keys.float() @ q[i].float()) / 128**0.5).softmax(0)
            ref = torch.stack([(w[:-1] * (tok[left:i] == tgt[i])).sum(), w[-1]])
            torch.testing.assert_close(torch.stack([p[i], a[i]]), ref, atol=2e-6, rtol=1e-4)
        print('copy PASS', band)


def ngram():
    n = 4096
    pool = rand(8192, 768).ge(0).to(torch.bfloat16) * 2 - 1
    cache, x = rand(2*n, 768), ids(n)
    slots = torch.randperm(2*n, device=dev, dtype=torch.int32)
    out = ng.sign_read(cache, slots, pool, x)
    equal(out, ng.ngram_embed_fwd(cache, slots, pool, x))
    changed = ng.sign_read(cache, slots, pool, perturb(x, 837, n))
    equal(out[:837], changed[:837])
    assert not torch.equal(out, changed)
    g = rand(n, 768)
    dst = torch.zeros_like(cache, dtype=GRAD_ACCUM_DTYPE)
    signed(g, slots, pool, x, dst, (1, 256, 3, 1, 2))
    equal(dst[slots.long()], ng.ngram_embed_bwd(g, pool, x).to(dst.dtype))
    print('ngram PASS')


if __name__ == '__main__':
    attention()
    copy_pointer()
    ngram()
    print('all checks PASS')

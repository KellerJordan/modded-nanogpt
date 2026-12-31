# Read the active head widths directly from the padded bank. This avoids
# materializing compact QK and V buffers before the FP8 refresh.
import torch, triton
import triton.language as tl


@triton.jit
def _amax(Q, V, P, QA: tl.constexpr, VA: tl.constexpr, H: tl.constexpr, DIM: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    layer = tl.program_id(1)
    part = tl.program_id(0)
    qsize = (2 * H) * QA * DIM
    total = qsize + H * VA * DIM
    acc = tl.full((B,), 0.0, tl.float32)
    for i in tl.range(part * B, total, K * B):
        off = i + tl.arange(0, B)
        q = off + (off // (QA * DIM)) * ((128 - QA) * DIM)
        v = off - qsize + ((off - qsize) // (VA * DIM)) * ((128 - VA) * DIM)
        ptr = tl.where(off < qsize, Q + q, V + v)
        x = tl.load(ptr + layer * (2 * H * 128) * DIM, off < total, 0.0).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(x))
    tl.store(P + layer * K + part, tl.max(acc, 0))


@triton.jit
def _pack(
    Q, V, P, S, X, Y,
    QA: tl.constexpr, VA: tl.constexpr, H: tl.constexpr, DIM: tl.constexpr,
    K: tl.constexpr, A: tl.constexpr, B: tl.constexpr, SWAP: tl.constexpr,
):
    layer = tl.program_id(2)
    rows = (2 * H) * QA + H * VA
    m = tl.program_id(1 if SWAP else 0) * A + tl.arange(0, A)
    n = tl.program_id(0 if SWAP else 1) * B + tl.arange(0, B)
    q = m + (m // QA) * (128 - QA)
    v = m - (2 * H) * QA + ((m - (2 * H) * QA) // VA) * (128 - VA)
    ptr = tl.where(m < (2 * H) * QA, Q + q * DIM, V + v * DIM)
    x = tl.load(ptr[:, None] + layer * (2 * H * 128) * DIM + n[None, :]).to(tl.float32)
    s = tl.maximum(tl.max(tl.load(P + layer * K + tl.arange(0, K)), 0), 1.0e-12) * (1.0 / 448.0)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(S + layer, s)
    u = tl.maximum(tl.minimum(x / s, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(X + layer * rows * DIM + m[:, None] * DIM + n[None, :], u)
    tl.store(Y + layer * rows * DIM + n[:, None] * rows + m[None, :], tl.trans(u))


def refresh(cache, q, v, qa, va, cfg):
    k, b, w, a, d, wp, swap = cfg
    n = q.size(0)
    h = v.size(1)
    dim = q.size(-1)
    rows = (2 * h) * qa + h * va
    assert q.shape == (n, 2 * h, 128, dim) and v.shape == (n, h, 128, dim)
    assert q.stride() == v.stride() == (2 * h * 128 * dim, 128 * dim, dim, 1)
    assert rows % a == dim % d == 0 and cache.row.shape == (n, rows, dim)
    p = cache.partial_amax if cache.partial_amax.numel() >= n * k else q.new_empty((n, k), dtype=torch.float32)
    _amax[(k, n)](q, v, p, qa, va, h, dim, k, b, num_warps=w, num_stages=1)
    grid = (dim // d, rows // a, n) if swap else (rows // a, dim // d, n)
    _pack[grid](q, v, p, cache.scales, cache.row, cache.col, qa, va, h, dim, k, a, d, swap, num_warps=wp)

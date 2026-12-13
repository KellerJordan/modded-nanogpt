# Read the active head widths directly from the padded bank. This avoids
# materializing compact QK and V buffers before the FP8 refresh.
import torch, triton
import triton.language as tl


@triton.jit
def _amax(Q, V, P, QA: tl.constexpr, VA: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    layer = tl.program_id(1)
    part = tl.program_id(0)
    qsize = 12 * QA * 768
    total = qsize + 6 * VA * 768
    acc = tl.full((B,), 0.0, tl.float32)
    for i in tl.range(part * B, total, K * B):
        off = i + tl.arange(0, B)
        q = off + (off // (QA * 768)) * ((128 - QA) * 768)
        v = off - qsize + ((off - qsize) // (VA * 768)) * ((128 - VA) * 768)
        ptr = tl.where(off < qsize, Q + q, V + v)
        x = tl.load(ptr + layer * 1536 * 768, off < total, 0.0).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(x))
    tl.store(P + layer * K + part, tl.max(acc, 0))


@triton.jit
def _pack(
    Q,
    V,
    P,
    S,
    X,
    Y,
    QA: tl.constexpr,
    VA: tl.constexpr,
    K: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    SWAP: tl.constexpr,
):
    layer = tl.program_id(2)
    rows = 12 * QA + 6 * VA
    m = tl.program_id(1 if SWAP else 0) * A + tl.arange(0, A)
    n = tl.program_id(0 if SWAP else 1) * B + tl.arange(0, B)
    q = m + (m // QA) * (128 - QA)
    v = m - 12 * QA + ((m - 12 * QA) // VA) * (128 - VA)
    ptr = tl.where(m < 12 * QA, Q + q * 768, V + v * 768)
    x = tl.load(ptr[:, None] + layer * 1536 * 768 + n[None, :]).to(tl.float32)
    s = tl.maximum(tl.max(tl.load(P + layer * K + tl.arange(0, K)), 0), 1.0e-12) * (1.0 / 448.0)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(S + layer, s)
    u = tl.maximum(tl.minimum(x / s, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(X + layer * rows * 768 + m[:, None] * 768 + n[None, :], u)
    tl.store(Y + layer * rows * 768 + n[:, None] * rows + m[None, :], tl.trans(u))


def refresh(cache, q, v, qa, va, cfg):
    k, b, w, a, d, wp, swap = cfg
    n = q.size(0)
    rows = 12 * qa + 6 * va
    assert q.shape == (n, 12, 128, 768) and v.shape == (n, 6, 128, 768)
    assert q.stride() == v.stride() == (1536 * 768, 128 * 768, 768, 1)
    assert rows % a == 768 % d == 0 and cache.row.shape == (n, rows, 768)
    p = cache.partial_amax if cache.partial_amax.numel() >= n * k else q.new_empty((n, k), dtype=torch.float32)
    _amax[(k, n)](q, v, p, qa, va, k, b, num_warps=w, num_stages=1)
    grid = (768 // d, rows // a, n) if swap else (rows // a, 768 // d, n)
    _pack[grid](q, v, p, cache.scales, cache.row, cache.col, qa, va, k, a, d, swap, num_warps=wp)

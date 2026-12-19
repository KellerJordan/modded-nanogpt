import torch, triton
import triton.language as tl
from track_1_short.perf.kernels.ngram_embed import _HASH_CONSTS, _sign_rows


@triton.jit
def _signed(
    G,
    I,
    P,
    T,
    Y,
    N: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    E: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    a = tl.load(I + row)
    b = tl.load(I + N + row)
    ra, rb = _sign_rows(T, row, row < N, 8191, B0, B1, T0, T1, T2)
    for j in tl.static_range(768 // (S * B)):
        col = (tl.program_id(1) + j * S) * B + tl.arange(0, B)
        x = tl.load(G + row[:, None] * 768 + col[None, :], eviction_policy="evict_first" if E else "").to(tl.float32)
        sa = tl.load(P + ra[:, None] * 768 + col[None, :], eviction_policy="evict_last").to(tl.float32)
        sb = tl.load(P + rb[:, None] * 768 + col[None, :], eviction_policy="evict_last").to(tl.float32)
        tl.atomic_add(Y + a[:, None] * 768 + col[None, :], x * sa, sem="relaxed")
        tl.atomic_add(Y + b[:, None] * 768 + col[None, :], x * sb, sem="relaxed")


def signed(g, slots, pool, normed, dst, cfg):
    r, b, s, e, w = cfg
    n = normed.numel()
    assert g.shape == (n, 768) and pool.shape == (8192, 768) and slots.numel() == 2 * n
    assert n % r == 0 and dst.size(1) == 768 and dst.numel() < 2**31
    assert pool.is_contiguous() and slots.is_contiguous() and normed.is_contiguous() and dst.is_contiguous()
    _signed[(n // r, s)](
        g.contiguous(), slots, pool, normed, dst, n, r, b, s, e, num_warps=w, num_stages=1, **_HASH_CONSTS
    )

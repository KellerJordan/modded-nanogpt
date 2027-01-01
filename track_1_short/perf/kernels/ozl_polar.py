"""Single-pass Polar-Ozaki-Lite (S = 2^16 = 65536) and PS3-55 on native CuTeDSL QuACK.

Implements:
- Asymmetric two-limb splitting: only G0 = X X^T (wide) or X^T X (tall) gets a low FP16 limb G0_l,
  prescaled by S = 65536 before FP16 storage and unscaled with alpha = 1/65536 in gemm_add (0 extra FLOPs/bytes).
- Exact FP32 row/col-norm diagonal overwrite on G0 (eliminates 25-bit RTZ Tensor Core diagonal bias).
- Daleckii-Krein Theorem 1 aligned composition:
    wide: M = B2 @ B1, X_out = M @ X
    tall: M = B1 @ B2, X_out = X @ M
  Both full non-symmetric (never sym_baddbmm).
"""
from __future__ import annotations

import sys
import torch
import triton
import triton.language as tl

_QUACK_READY = False
_PS3_55 = None
_PS3_64 = None
_gemm_symmetric = None
_gemm_symmetric_fused_out = None
_gemm = None
_gemm_add = None


def _ensure_quack():
    global _QUACK_READY, _PS3_55, _PS3_64, _gemm_symmetric, _gemm_symmetric_fused_out, _gemm, _gemm_add
    if _QUACK_READY:
        return
    if "/opt/polar-switch" not in sys.path:
        sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55, PS3_64
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm, gemm_add, gemm_symmetric
    _PS3_55 = PS3_55
    _PS3_64 = PS3_64
    _gemm_symmetric = gemm_symmetric
    _gemm_symmetric_fused_out = gemm_symmetric_fused_out
    _gemm = gemm
    _gemm_add = gemm_add
    _QUACK_READY = True


@triton.jit
def _row_sq_sum_k(X, Out, N, M, BK: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1)
    acc = tl.zeros((BK,), dtype=tl.float32)
    base = (b * N + row) * M
    for k in range(0, M, BK):
        ok = k + tl.arange(0, BK)
        v = tl.load(X + base + ok, mask=ok < M, other=0.0).to(tl.float32)
        acc += v * v
    tl.store(Out + b * N + row, tl.sum(acc, axis=0))


@triton.jit
def _scale_cast_diag_wide_k(X, RowSq, Out, Diag, N, M, eps, margin, BK: tl.constexpr, NTILE: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1)
    rn = tl.zeros((1,), dtype=tl.float32)
    s_acc = 0.0
    for r0 in range(0, N, NTILE):
        ro = r0 + tl.arange(0, NTILE)
        s_acc += tl.sum(tl.load(RowSq + b * N + ro, mask=ro < N, other=0.0), axis=0)
    inv = 1.0 / (tl.sqrt(s_acc) * margin + eps)
    tl.store(Diag + b * N + row, tl.load(RowSq + b * N + row) * inv * inv)
    base = (b * N + row) * M
    for k in range(0, M, BK):
        ok = k + tl.arange(0, BK)
        mk = ok < M
        v = tl.load(X + base + ok, mask=mk, other=0.0).to(tl.float32) * inv
        tl.store(Out + base + ok, v.to(tl.float16), mask=mk)


@triton.jit
def _col_sq_sum_k(X, Out, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X is [B, M, N] contiguous; accumulate per-column sq norm into [B, N]
    cn = tl.program_id(0) * BN + tl.arange(0, BN)
    b = tl.program_id(1)
    mc = cn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    base = X + b * M * N
    for r in range(0, M, BM):
        rm = r + tl.arange(0, BM)
        v = tl.load(base + rm[:, None] * N + cn[None, :], mask=(rm[:, None] < M) & mc[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    tl.store(Out + b * N + cn, acc, mask=mc)


@triton.jit
def _scale_cast_diag_tall_k(X, ColSq, Out, Diag, M, N, eps, margin, BM: tl.constexpr, BN: tl.constexpr, NTILE: tl.constexpr):
    # Normalize [B, M, N] -> fp16 [B, M, N] and write normalized column sq-norms to Diag [B, N]
    rb = tl.program_id(0) * BM + tl.arange(0, BM)
    cb = tl.program_id(1) * BN + tl.arange(0, BN)
    b = tl.program_id(2)
    s_acc = 0.0
    for c0 in range(0, N, NTILE):
        co = c0 + tl.arange(0, NTILE)
        s_acc += tl.sum(tl.load(ColSq + b * N + co, mask=co < N, other=0.0), axis=0)
    inv = 1.0 / (tl.sqrt(s_acc) * margin + eps)
    if tl.program_id(0) == 0:
        tl.store(Diag + b * N + cb, tl.load(ColSq + b * N + cb, mask=cb < N, other=0.0) * inv * inv, mask=cb < N)
    mk = (rb[:, None] < M) & (cb[None, :] < N)
    off = b * M * N + rb[:, None] * N + cb[None, :]
    v = tl.load(X + off, mask=mk, other=0.0).to(tl.float32) * inv
    tl.store(Out + off, v.to(tl.float16), mask=mk)


@triton.jit
def _split_diag_scale_k(G, Diag, Oh, Ol, B, N, S: tl.constexpr, BK: tl.constexpr):
    idx = tl.program_id(0) * BK + tl.arange(0, BK)
    tot = B * N * N
    mk = idx < tot
    v = tl.load(G + idx, mask=mk, other=0.0)
    nn = N * N
    rem = idx % nn
    row = rem // N
    col = rem % N
    bi = idx // nn
    d = tl.load(Diag + bi * N + row, mask=mk, other=0.0)
    v = tl.where(row == col, d, v)
    vh = v.to(tl.float16)
    vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
    tl.store(Oh + idx, vh, mask=mk)
    tl.store(Ol + idx, vl, mask=mk)


@triton.jit
def _split_diag_bf16l_k(G, Diag, Oh, Ol_bf, B, N, BK: tl.constexpr):
    idx = tl.program_id(0) * BK + tl.arange(0, BK)
    tot = B * N * N
    mk = idx < tot
    v = tl.load(G + idx, mask=mk, other=0.0)
    nn = N * N
    rem = idx % nn
    row = rem // N
    col = rem % N
    bi = idx // nn
    d = tl.load(Diag + bi * N + row, mask=mk, other=0.0)
    v = tl.where(row == col, d, v)
    vh = v.to(tl.float16)
    vl = (v - vh.to(tl.float32)).to(tl.bfloat16)
    tl.store(Oh + idx, vh, mask=mk)
    tl.store(Ol_bf + idx, vl, mask=mk)


@triton.jit
def _oz2_s65536_bk(Ah, Al, Bmat, Out, N, INV_S, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    """Single-launch fused Y = (G0_h + G0_l * INV_S) @ B1 with separate FP32 accumulators (M15)."""
    pid = tl.program_id(0)
    np_m = tl.cdiv(N, BM)
    np_n = tl.cdiv(N, BN)
    tiles = np_m * np_n
    bi = pid // tiles
    t = pid % tiles
    np_g = GM * np_n
    gid = t // np_g
    first_m = gid * GM
    gm_sz = min(np_m - first_m, GM)
    pm = first_m + ((t % np_g) % gm_sz)
    pn = (t % np_g) // gm_sz
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    sb = bi * N * N
    ah_acc = tl.zeros((BM, BN), dtype=tl.float32)
    al_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        ok = k + tl.arange(0, BK)
        mk_a = (om[:, None] < N) & (ok[None, :] < N)
        mk_b = (ok[:, None] < N) & (on[None, :] < N)
        ah = tl.load(Ah + sb + om[:, None] * N + ok[None, :], mask=mk_a, other=0.0)
        al = tl.load(Al + sb + om[:, None] * N + ok[None, :], mask=mk_a, other=0.0)
        bv = tl.load(Bmat + sb + ok[:, None] * N + on[None, :], mask=mk_b, other=0.0)
        ah_acc = tl.dot(ah, bv, ah_acc)
        al_acc = tl.dot(al, bv, al_acc)
    tl.store(Out + sb + om[:, None] * N + on[None, :], (ah_acc + al_acc * INV_S).to(tl.float16),
             mask=(om[:, None] < N) & (on[None, :] < N))


@triton.jit
def _oz2_bf16l_bk(Ah, Al_bf, Bmat, Out, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    """Single-launch fused Y = (G0_h + G0_l_bf16) @ B1 (M15: 0/576 overshoot, zero subnormal underflow)."""
    pid = tl.program_id(0)
    np_m = tl.cdiv(N, BM)
    np_n = tl.cdiv(N, BN)
    tiles = np_m * np_n
    bi = pid // tiles
    t = pid % tiles
    np_g = GM * np_n
    gid = t // np_g
    first_m = gid * GM
    gm_sz = min(np_m - first_m, GM)
    pm = first_m + ((t % np_g) % gm_sz)
    pn = (t % np_g) // gm_sz
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    sb = bi * N * N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        ok = k + tl.arange(0, BK)
        mk_a = (om[:, None] < N) & (ok[None, :] < N)
        mk_b = (ok[:, None] < N) & (on[None, :] < N)
        ah = tl.load(Ah + sb + om[:, None] * N + ok[None, :], mask=mk_a, other=0.0)
        al = tl.load(Al_bf + sb + om[:, None] * N + ok[None, :], mask=mk_a, other=0.0)
        bv = tl.load(Bmat + sb + ok[:, None] * N + on[None, :], mask=mk_b, other=0.0)
        acc = tl.dot(ah, bv, acc)
        acc = tl.dot(al, bv.to(tl.bfloat16), acc)
    tl.store(Out + sb + om[:, None] * N + on[None, :], acc.to(tl.float16),
             mask=(om[:, None] < N) & (on[None, :] < N))


_BUFS: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_bufs(key: tuple, B: int, M: int, N: int, device: torch.device, need_ozl: bool):
    b = _BUFS.get(key)
    if b is not None:
        return b
    tall = M > N
    n = N if tall else M
    d = {
        "rs": torch.empty((B, n), device=device, dtype=torch.float32),
        "sd": torch.empty((B, n), device=device, dtype=torch.float32),
        "xn": torch.empty((B, M, N), device=device, dtype=torch.float16),
        "ox": torch.empty((B, M, N), device=device, dtype=torch.bfloat16),
        "w1": [torch.empty((B, n, n), device=device, dtype=torch.float16) for _ in range(3)],
    }
    if need_ozl:
        d.update({
            "G32": torch.empty((B, n, n), device=device, dtype=torch.float32),
            "G0h": torch.empty((B, n, n), device=device, dtype=torch.float16),
            "G0l": torch.empty((B, n, n), device=device, dtype=torch.float16),
            "w2": [torch.empty((B, n, n), device=device, dtype=torch.float16) for _ in range(3)],
        })
    else:
        d["X1"] = torch.empty((B, M, N), device=device, dtype=torch.float16)
    _BUFS[key] = d
    return d


def polar_ozl_s65536(X: torch.Tensor, margin: float = 1.05, eps: float = 1e-6, tag: str = "", S: float = 65536.0) -> torch.Tensor:
    """Single-pass Polar-Ozaki-Lite (BF16-IO, FP16 internal, S=65536 zero-FLOP prescaled low limb)."""
    _ensure_quack()
    B, M, N = X.shape
    tall = M > N
    n = N if tall else M
    buf = _get_bufs(("ozl", tag, B, M, N, X.device.index), B, M, N, X.device, need_ozl=True)
    xn, ox, rs, sd = buf["xn"], buf["ox"], buf["rs"], buf["sd"]
    G32, G0h, G0l, w1, w2 = buf["G32"], buf["G0h"], buf["G0l"], buf["w1"], buf["w2"]
    ntile = min(1024, triton.next_power_of_2(n))
    if tall:
        _col_sq_sum_k[(triton.cdiv(N, 64), B)](X, rs, M, N, BM=32, BN=64)
        _scale_cast_diag_tall_k[(triton.cdiv(M, 32), triton.cdiv(N, 64), B)](X, rs, xn, sd, M, N, eps, margin, BM=32, BN=64, NTILE=ntile)
        _gemm_symmetric(xn.mT, xn, out=G32)
    else:
        bk = 512 if N <= 1024 else 1024
        _row_sq_sum_k[(M, B)](X, rs, M, N, BK=bk)
        _scale_cast_diag_wide_k[(M, B)](X, rs, xn, sd, M, N, eps, margin, BK=bk, NTILE=ntile)
        _gemm_symmetric(xn, xn.mT, out=G32)

    _split_diag_scale_k[(triton.cdiv(B * n * n, 1024),)](G32, sd, G0h, G0l, B, n, S=S, BK=1024)
    w0_w = False
    for dst, src, add, a, b, c in _PS3_55[0][1]:
        st = G0h if (src == 0 and not w0_w) else w1[src]
        at = G0h if (add == 0 and not w0_w) else w1[add]
        _gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
        if dst == 0:
            w0_w = True
    B1 = w1[_PS3_55[0][1][-1][0]]
    _gemm(G0h, B1, out=G32, tuned=False)
    _gemm_add(G0l, B1, C=G32, alpha=1.0 / S, beta=1.0, out=G0h, tuned=False)
    _gemm_symmetric(B1, G0h, out=w2[0])
    for dst, src, add, a, b, c in _PS3_55[1][1]:
        _gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
    B2 = w2[_PS3_55[1][1][-1][0]]
    # Theorem 1 exact aligned order (full non-symmetric)
    if tall:
        _gemm(B1, B2, out=G0h, tuned=False)
        _gemm(xn, G0h, out=ox, tuned=False)
    else:
        _gemm(B2, B1, out=G0h, tuned=False)
        _gemm(G0h, xn, out=ox, tuned=False)
    return ox


def polar_ozl_bf16l(X: torch.Tensor, margin: float = 1.05, eps: float = 1e-6, tag: str = "") -> torch.Tensor:
    """Single-pass Polar-Ozaki-Lite with BF16 G0_l and single-launch fused Triton Y (M15: 0/576, best val 5.4477)."""
    _ensure_quack()
    B, M, N = X.shape
    tall = M > N
    n = N if tall else M
    buf = _get_bufs(("ozl_bf16l", tag, B, M, N, X.device.index), B, M, N, X.device, need_ozl=True)
    if "G0l_bf" not in buf:
        buf["G0l_bf"] = torch.empty((B, n, n), device=X.device, dtype=torch.bfloat16)
    xn, ox, rs, sd = buf["xn"], buf["ox"], buf["rs"], buf["sd"]
    G32, G0h, G0l_bf, w1, w2 = buf["G32"], buf["G0h"], buf["G0l_bf"], buf["w1"], buf["w2"]
    ntile = min(1024, triton.next_power_of_2(n))
    if tall:
        _col_sq_sum_k[(triton.cdiv(N, 64), B)](X, rs, M, N, BM=32, BN=64)
        _scale_cast_diag_tall_k[(triton.cdiv(M, 32), triton.cdiv(N, 64), B)](X, rs, xn, sd, M, N, eps, margin, BM=32, BN=64, NTILE=ntile)
        _gemm_symmetric(xn.mT, xn, out=G32)
    else:
        bk = 512 if N <= 1024 else 1024
        _row_sq_sum_k[(M, B)](X, rs, M, N, BK=bk)
        _scale_cast_diag_wide_k[(M, B)](X, rs, xn, sd, M, N, eps, margin, BK=bk, NTILE=ntile)
        _gemm_symmetric(xn, xn.mT, out=G32)
    _split_diag_bf16l_k[(triton.cdiv(B * n * n, 1024),)](G32, sd, G0h, G0l_bf, B, n, BK=1024)
    w0_w = False
    for dst, src, add, a, b, c in _PS3_55[0][1]:
        st = G0h if (src == 0 and not w0_w) else w1[src]
        at = G0h if (add == 0 and not w0_w) else w1[add]
        _gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
        if dst == 0:
            w0_w = True
    B1 = w1[_PS3_55[0][1][-1][0]]
    if "Y" not in buf:
        buf["Y"] = torch.empty((B, n, n), device=X.device, dtype=torch.float16)
    bm = 64 if n <= 512 else 128
    bn = 64 if n <= 512 else 128
    grid_y = (B * triton.cdiv(n, bm) * triton.cdiv(n, bn),)
    _oz2_bf16l_bk[grid_y](G0h, G0l_bf, B1, buf["Y"], n, BM=bm, BN=bn, BK=64, GM=8, num_warps=4 if n <= 512 else 8, num_stages=3)
    _gemm_symmetric(B1, buf["Y"], out=w2[0])
    for dst, src, add, a, b, c in _PS3_55[1][1]:
        _gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
    B2 = w2[_PS3_55[1][1][-1][0]]
    if tall:
        _gemm(B1, B2, out=G0h, tuned=False)
        _gemm(xn, G0h, out=ox, tuned=False)
    else:
        _gemm(B2, B1, out=G0h, tuned=False)
        _gemm(G0h, xn, out=ox, tuned=False)
    return ox


def polar_ozl_s65536_fusedy(X: torch.Tensor, margin: float = 1.05, eps: float = 1e-6, tag: str = "", S: float = 65536.0) -> torch.Tensor:
    """Single-pass Polar-Ozaki-Lite (S=65536) with single-launch fused Triton Y (saves 1 launch & Y32 DRAM round-trip)."""
    _ensure_quack()
    B, M, N = X.shape
    tall = M > N
    n = N if tall else M
    buf = _get_bufs(("ozl_fy", tag, B, M, N, X.device.index), B, M, N, X.device, need_ozl=True)
    xn, ox, rs, sd = buf["xn"], buf["ox"], buf["rs"], buf["sd"]
    G32, G0h, G0l, w1, w2 = buf["G32"], buf["G0h"], buf["G0l"], buf["w1"], buf["w2"]
    ntile = min(1024, triton.next_power_of_2(n))
    if tall:
        _col_sq_sum_k[(triton.cdiv(N, 64), B)](X, rs, M, N, BM=32, BN=64)
        _scale_cast_diag_tall_k[(triton.cdiv(M, 32), triton.cdiv(N, 64), B)](X, rs, xn, sd, M, N, eps, margin, BM=32, BN=64, NTILE=ntile)
        _gemm_symmetric(xn.mT, xn, out=G32)
    else:
        bk = 512 if N <= 1024 else 1024
        _row_sq_sum_k[(M, B)](X, rs, M, N, BK=bk)
        _scale_cast_diag_wide_k[(M, B)](X, rs, xn, sd, M, N, eps, margin, BK=bk, NTILE=ntile)
        _gemm_symmetric(xn, xn.mT, out=G32)
    _split_diag_scale_k[(triton.cdiv(B * n * n, 1024),)](G32, sd, G0h, G0l, B, n, S=S, BK=1024)
    w0_w = False
    for dst, src, add, a, b, c in _PS3_55[0][1]:
        st = G0h if (src == 0 and not w0_w) else w1[src]
        at = G0h if (add == 0 and not w0_w) else w1[add]
        _gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
        if dst == 0:
            w0_w = True
    B1 = w1[_PS3_55[0][1][-1][0]]
    if "Y" not in buf:
        buf["Y"] = torch.empty((B, n, n), device=X.device, dtype=torch.float16)
    bm = 64 if n <= 512 else 128
    bn = 64 if n <= 512 else 128
    grid_y = (B * triton.cdiv(n, bm) * triton.cdiv(n, bn),)
    _oz2_s65536_bk[grid_y](G0h, G0l, B1, buf["Y"], n, 1.0 / S, BM=bm, BN=bn, BK=64, GM=8, num_warps=4 if n <= 512 else 8, num_stages=3)
    _gemm_symmetric(B1, buf["Y"], out=w2[0])
    for dst, src, add, a, b, c in _PS3_55[1][1]:
        _gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
    B2 = w2[_PS3_55[1][1][-1][0]]
    if tall:
        _gemm(B1, B2, out=G0h, tuned=False)
        _gemm(xn, G0h, out=ox, tuned=False)
    else:
        _gemm(B2, B1, out=G0h, tuned=False)
        _gemm(G0h, xn, out=ox, tuned=False)
    return ox


def polar_ps3(X: torch.Tensor, margin: float = 1.05, eps: float = 1e-6, tag: str = "", use_64: bool = False) -> torch.Tensor:
    """Two-pass native CuTeDSL PS3-55 / PS3-64 (BF16-IO, FP16 internal)."""
    _ensure_quack()
    circ = _PS3_64 if use_64 else _PS3_55
    B, M, N = X.shape
    tall = M > N
    n = N if tall else M
    buf = _get_bufs(("ps3_64" if use_64 else "ps3", tag, B, M, N, X.device.index), B, M, N, X.device, need_ozl=False)
    xn, X1, ox, rs, sd, w1 = buf["xn"], buf["X1"], buf["ox"], buf["rs"], buf["sd"], buf["w1"]
    ntile = min(1024, triton.next_power_of_2(n))
    if tall:
        _col_sq_sum_k[(triton.cdiv(N, 64), B)](X, rs, M, N, BM=32, BN=64)
        _scale_cast_diag_tall_k[(triton.cdiv(M, 32), triton.cdiv(N, 64), B)](X, rs, xn, sd, M, N, eps, margin, BM=32, BN=64, NTILE=ntile)
        _gemm_symmetric(xn.mT, xn, out=w1[0])
    else:
        bk = 512 if N <= 1024 else 1024
        _row_sq_sum_k[(M, B)](X, rs, M, N, BK=bk)
        _scale_cast_diag_wide_k[(M, B)](X, rs, xn, sd, M, N, eps, margin, BK=bk, NTILE=ntile)
        _gemm_symmetric(xn, xn.mT, out=w1[0])
    for dst, src, add, a, b, c in circ[0][1]:
        _gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
    B1 = w1[circ[0][1][-1][0]]
    if tall:
        _gemm(xn, B1, out=X1, tuned=False)
        _gemm_symmetric(X1.mT, X1, out=w1[0])
    else:
        _gemm(B1, xn, out=X1, tuned=False)
        _gemm_symmetric(X1, X1.mT, out=w1[0])
    for dst, src, add, a, b, c in circ[1][1]:
        _gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
    B2 = w1[circ[1][1][-1][0]]
    if tall:
        _gemm(X1, B2, out=ox, tuned=False)
    else:
        _gemm(B2, X1, out=ox, tuned=False)
    return ox

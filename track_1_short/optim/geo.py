"""Interpolate the master radius in log space and the rotation in the W, P plane.

W is the FP32 master and P includes ANVIL's equalizer and cautious decay.
The first pass reduces per-tile projections. The second reconstructs the
matrix-wide tangent norm and writes the new master as two 16-bit halves.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

BLOCK = 4096


@triton.jit
def _values(PROPOSAL, HI, LO, i):
    bits = (tl.load(HI + i).to(tl.uint32) << 16) | tl.load(LO + i).to(tl.uint32)
    return bits.to(tl.float32, bitcast=True), tl.load(PROPOSAL + i)


@triton.jit
def _partials(PROPOSAL, HI, LO, S, N: tl.constexpr, B: tl.constexpr):
    m = tl.program_id(1)
    tile = tl.program_id(0)
    local = tile * B + tl.arange(0, B)
    w, p = _values(PROPOSAL, HI, LO, m * N * B + local)
    d = p - w
    ww = tl.sum(w * w, 0)
    pp = tl.sum(p * p, 0)
    slope = tl.div_rn(tl.sum(w * d, 0), tl.where(ww > 0, ww, 1.0))
    residual = d - slope * w
    tt = tl.sum(residual * residual, 0)
    off = m * (4 * N) + tile
    tl.store(S + off, ww)
    tl.store(S + off + N, pp)
    tl.store(S + off + 2 * N, slope)
    tl.store(S + off + 3 * N, tt)


@triton.jit
def _finish(
    PROPOSAL,
    HI,
    LO,
    S,
    GAINS,
    COUNT: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    m = tl.program_id(1)
    j = m * (4 * N) + tl.arange(0, N)
    ww = tl.load(S + j)
    pp = tl.load(S + j + N)
    slopes = tl.load(S + j + 2 * N)
    tt = tl.load(S + j + 3 * N)
    r2 = tl.sum(ww, 0)
    r = tl.sqrt(r2)
    z = tl.sqrt(tl.sum(pp, 0))
    slope = tl.div_rn(tl.sum(ww * slopes, 0), tl.where(r2 > 0, r2, 1.0))
    # Within-tile and between-tile residual energies are orthogonal.
    diff = slopes - slope
    b = tl.sqrt(tl.sum(tt + ww * diff * diff, 0))
    # Dense up/down pairs alternate. MoE stores [layer, projection, expert].
    writer = ((RANK * COUNT + m) // EXPERTS) % 2
    slot = 2 * writer
    g = tl.load(GAINS + slot)
    a = tl.load(GAINS + slot + 1)
    angle = a * libdevice.atan2(b, r + slope * r)
    radius = z * libdevice.pow(tl.maximum(r / tl.maximum(z, 1.0e-30), 1.0e-30), 1.0 - g)
    rc = radius * libdevice.cos(angle)
    rs = radius * libdevice.sin(angle) / tl.maximum(b, 1.0e-30)
    local = tl.program_id(0) * B + tl.arange(0, B)
    i = m * N * B + local
    w, p = _values(PROPOSAL, HI, LO, i)
    tangent = (p - w) - w * slope
    endpoint = (w / tl.maximum(r, 1.0e-30)) * rc + tangent * rs
    result = tl.where(b > 1.0e-12, endpoint, p * (radius / tl.maximum(z, 1.0e-30)))
    active = (r > 0) & (z > 0) & ((g != 1.0) | (a != 1.0))
    bits = tl.where(active, result, p).to(tl.uint32, bitcast=True)
    tl.store(HI + i, (bits >> 16).to(tl.uint16))
    tl.store(LO + i, bits.to(tl.uint16))


def finish(bank, proposal):
    count, rows, dim = proposal.shape
    experts = 8 if bank.label == "moe_bank" else 1
    assert (count, rows, dim) == ((10, 1024, 512) if experts == 8 else (1, 2048, 512))
    n = rows * dim // BLOCK
    args = (proposal, bank.p_slice.view(torch.uint16), bank.mantissa, bank.scratch)
    assert all(t.is_contiguous() for t in (*args, bank.geo))
    assert proposal.shape == bank.p_slice.shape == bank.mantissa.shape
    assert proposal.dtype == bank.geo.dtype == torch.float32 and bank.geo.shape == (4,)
    assert bank.scratch.numel() == count * n * 4
    _partials[(n, count)](*args, n, BLOCK, num_warps=4, enable_fp_fusion=False)
    _finish[(n, count)](
        *args,
        bank.geo,
        count,
        experts,
        bank.rank,
        n,
        BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )

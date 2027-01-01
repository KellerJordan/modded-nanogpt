"""Track 2 training only. Preserve the flattened shift semantics of PR #335.

Related work: half-truncated RoPE, @Grad62304977's QK norm and the packed
short-track QK kernels (#344 and successors). In Medium each original K
is normalized once and writes directly to its destination (two for K0).
The adjoint gathers those same destinations. No aliased slice assignment.

Extended cleanly for:
  - Per-head partial key shift (`k_shift_heads` in {0, 2, 8}, shifting K NoPE
    dims forward by 1 on heads 0..k_shift_heads-1).
  - Native `head_dim` in {64, 128} (`BLOCK=32` for 64d narrow middle layers,
    `BLOCK=16` for 128d full layers).
"""
import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _norm_rotate(X, Cos, Sin, Q, K, DX, DV,
                 T: tl.constexpr, K_SHIFT_HEADS: tl.constexpr, BWD: tl.constexpr,
                 SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr,
                 HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr):
    # Each program handles BLOCK complete heads. The layout is (1, T, 3, 8, HEAD_DIM).
    HALF: tl.constexpr = HEAD_DIM // 2
    QTR: tl.constexpr = HEAD_DIM // 4
    ROW_STRIDE: tl.constexpr = 8 * HEAD_DIM
    QKV_STRIDE: tl.constexpr = 3 * ROW_STRIDE
    HAS_SHIFT: tl.constexpr = K_SHIFT_HEADS > 0

    pid = tl.program_id(0)
    is_k = tl.program_id(1)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    t, h = r // 8, r % 8
    col = tl.arange(0, HALF)
    off = t[:, None] * QKV_STRIDE + is_k * ROW_STRIDE + h[:, None] * HEAD_DIM + col[None, :]
    x = tl.load(X + off).to(tl.float32)
    y = tl.load(X + off + HALF).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, 1) * (1.0 / HEAD_DIM) + 1.1920928955078125e-7)
    trig = t[:, None] * HALF + col[None, :]
    a = tl.load(Cos + trig).to(tl.float32)
    b = tl.load(Sin + trig).to(tl.float32)

    # In forward Q and K are distinct contiguous outputs, in backward they
    # are distinct incoming gradients with potentially different token strides.
    ptr = tl.where(is_k == 0, Q, K)
    stride = tl.where(is_k == 0, SQ, SK)
    here = t[:, None] * stride + h[:, None] * HEAD_DIM + col[None, :]
    shift = (is_k == 1) & (h[:, None] < K_SHIFT_HEADS) & (col[None, :] >= QTR)
    dst = here + tl.where(shift, stride, 0) if HAS_SHIFT else here
    valid = ((t[:, None] < T - 1) | (~shift)) if HAS_SHIFT else True

    if not BWD:
        u, v = x * inv[:, None], y * inv[:, None]
        q, k = u * a + v * b, v * a - u * b
        tl.store(ptr + dst, q, valid)
        tl.store(ptr + dst + HALF, k, valid)
        # K0 supplies both slots zero and one. The last key does not wrap.
        if HAS_SHIFT:
            if (pid == 0) & (is_k == 1):
                first = (t[:, None] == 0) & (h[:, None] < K_SHIFT_HEADS) & (col[None, :] >= QTR)
                tl.store(ptr + here, q, first)
                tl.store(ptr + here + HALF, k, first)
    else:
        q = tl.load(ptr + dst, valid, 0).to(tl.float32)
        k = tl.load(ptr + dst + HALF, valid, 0).to(tl.float32)
        if HAS_SHIFT:
            if (pid == 0) & (is_k == 1):
                first = (t[:, None] == 0) & (h[:, None] < K_SHIFT_HEADS) & (col[None, :] >= QTR)
                q += tl.load(ptr + here, first, 0).to(tl.float32)
                k += tl.load(ptr + here + HALF, first, 0).to(tl.float32)
        du, dv = q * a - k * b, q * b + k * a
        dot = tl.sum(x * du + y * dv, 1) * (1.0 / HEAD_DIM)
        coeff = dot * inv * inv * inv
        tl.store(DX + off, du * inv[:, None] - x * coeff[:, None])
        tl.store(DX + off + HALF, dv * inv[:, None] - y * coeff[:, None])
        # Pack dV along with dQ, dK directly into the projection's input gradient.
        if is_k == 0:
            voff = t[:, None] * SV + h[:, None] * HEAD_DIM + col[None, :]
            tl.store(DX + off + 2 * ROW_STRIDE, tl.load(DV + voff))
            tl.store(DX + off + 2 * ROW_STRIDE + HALF, tl.load(DV + voff + HALF))


def _launch_cfg(t: int, head_dim: int) -> tuple[int, int]:
    block = 32 if head_dim == 64 else 16
    toks_per_blk = block // 8
    assert t > 0 and t % toks_per_blk == 0, f"t={t} must be divisible by {toks_per_blk}"
    return t // toks_per_blk, block


@torch.library.custom_op("medium_rope::forward", mutates_args=())
def _forward(x: Tensor, cos: Tensor, sin: Tensor, k_shift_heads: int, head_dim: int) -> tuple[Tensor, Tensor]:
    t = x.shape[1]
    assert head_dim in (64, 128) and 0 <= k_shift_heads <= 8
    assert x.shape == (1, t, 3 * 8 * head_dim) and x.is_contiguous()
    assert x.dtype == cos.dtype == sin.dtype == torch.bfloat16
    assert cos.shape == sin.shape and cos.ndim == 2 and cos.size(0) >= t and cos.size(1) == head_dim // 2
    assert cos.is_contiguous() and sin.is_contiguous()
    grid_t, block = _launch_cfg(t, head_dim)
    q, k = _meta(x, cos, sin, k_shift_heads, head_dim)
    _norm_rotate[(grid_t, 2)](x, cos, sin, q, k, None, None, t, k_shift_heads, False,
                              8 * head_dim, 8 * head_dim, 0, head_dim, block, num_warps=8)
    return q, k


@_forward.register_fake
def _meta(x, cos, sin, k_shift_heads, head_dim):
    shape = (1, x.shape[1], 8, head_dim)
    return x.new_empty(shape), x.new_empty(shape)


@torch.library.custom_op("medium_rope::backward", mutates_args=())
def _backward(x: Tensor, cos: Tensor, sin: Tensor, k_shift_heads: int, head_dim: int,
              dq: Tensor, dk: Tensor, dv: Tensor) -> Tensor:
    t = x.shape[1]
    dx = torch.empty_like(x)
    dq, dk, dv = (g if g.stride()[-2:] == (head_dim, 1) else g.contiguous() for g in (dq, dk, dv))
    grid_t, block = _launch_cfg(t, head_dim)
    _norm_rotate[(grid_t, 2)](x, cos, sin, dq, dk, dx, dv, t, k_shift_heads, True,
                              dq.stride(1), dk.stride(1), dv.stride(1), head_dim, block, num_warps=8)
    return dx


@_backward.register_fake
def _backward_meta(x, cos, sin, k_shift_heads, head_dim, dq, dk, dv):
    return torch.empty_like(x)


class HeadTransform(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, k_shift_heads, head_dim=128):
        ctx.save_for_backward(x, cos, sin)
        ctx.k_shift_heads = k_shift_heads
        ctx.head_dim = head_dim
        q, k = _forward(x, cos, sin, k_shift_heads, head_dim)
        return q, k, x.view(1, -1, 3, 8, head_dim)[:, :, 2]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        dx = _backward(*ctx.saved_tensors, ctx.k_shift_heads, ctx.head_dim, dq, dk, dv)
        return dx, None, None, None, None

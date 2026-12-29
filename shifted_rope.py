"""Track 2 training only. Preserve the flattened shift semantics of PR #335.

Related work: half-truncated RoPE, @Grad62304977's QK norm and the packed
short-track QK kernels (#344 and successors). In Medium each original K
is normalized once and writes directly to its destination (two for K0).
The adjoint gathers those same destinations. No aliased slice assignment.
"""
import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _norm_rotate(X, Cos, Sin, Q, K, DX, DV,
                 T: tl.constexpr, SHIFT: tl.constexpr, BWD: tl.constexpr,
                 SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr,
                 BLOCK: tl.constexpr):
    # Each program handles BLOCK complete heads. The layout is (1, T, 3, 8, 128).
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

    # In forward Q and K are distinct contiguous outputs, in backward they
    # are distinct incoming gradients with potentially different token strides.
    ptr = tl.where(is_k == 0, Q, K)
    stride = tl.where(is_k == 0, SQ, SK)
    here = t[:, None] * stride + h[:, None] * 128 + col[None, :]
    shift = (is_k == 1) & (col[None, :] >= 32)
    dst = here + tl.where(shift, stride, 0) if SHIFT else here
    valid = ((t[:, None] < T - 1) | (~shift)) if SHIFT else True

    if not BWD:
        u, v = x * inv[:, None], y * inv[:, None]
        q, k = u * a + v * b, v * a - u * b
        tl.store(ptr + dst, q, valid)
        tl.store(ptr + dst + 64, k, valid)
        # K0 supplies both slots zero and one. The last key does not wrap.
        if SHIFT:
            if (pid == 0) & (is_k == 1):
                first = (t[:, None] == 0) & (col[None, :] >= 32)
                tl.store(ptr + here, q, first)
                tl.store(ptr + here + 64, k, first)
    else:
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
        tl.store(DX + off, du * inv[:, None] - x * coeff[:, None])
        tl.store(DX + off + 64, dv * inv[:, None] - y * coeff[:, None])
        # Pack dV along with dQ, dK directly into the projection's input gradient.
        if is_k == 0:
            voff = t[:, None] * SV + h[:, None] * 128 + col[None, :]
            tl.store(DX + off + 2048, tl.load(DV + voff))
            tl.store(DX + off + 2112, tl.load(DV + voff + 64))


@torch.library.custom_op("medium_rope::forward", mutates_args=())
def _forward(x: Tensor, cos: Tensor, sin: Tensor, shift: bool) -> tuple[Tensor, Tensor]:
    t = x.shape[1]
    assert x.shape == (1, t, 3072) and x.is_contiguous() and t > 0 and t % 2 == 0
    assert x.dtype == cos.dtype == sin.dtype == torch.bfloat16
    assert cos.shape == sin.shape and cos.ndim == 2 and cos.size(0) >= t and cos.size(1) == 64
    assert cos.is_contiguous() and sin.is_contiguous()
    q, k = _meta(x, cos, sin, shift)
    _norm_rotate[(t // 2, 2)](x, cos, sin, q, k, None, None, t, shift, False,
                              1024, 1024, 0, 16, num_warps=8)
    return q, k


@_forward.register_fake
def _meta(x, cos, sin, shift):
    shape = (1, x.shape[1], 8, 128)
    return x.new_empty(shape), x.new_empty(shape)


@torch.library.custom_op("medium_rope::backward", mutates_args=())
def _backward(x: Tensor, cos: Tensor, sin: Tensor, shift: bool,
              dq: Tensor, dk: Tensor, dv: Tensor) -> Tensor:
    t = x.shape[1]
    dx = torch.empty_like(x)
    dq, dk, dv = (g if g.stride()[-2:] == (128, 1) else g.contiguous() for g in (dq, dk, dv))
    _norm_rotate[(t // 2, 2)](x, cos, sin, dq, dk, dx, dv, t, shift, True,
                              dq.stride(1), dk.stride(1), dv.stride(1), 16, num_warps=8)
    return dx


@_backward.register_fake
def _backward_meta(x, cos, sin, shift, dq, dk, dv):
    return torch.empty_like(x)


class HeadTransform(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, shift):
        ctx.save_for_backward(x, cos, sin)
        ctx.shift = shift
        q, k = _forward(x, cos, sin, shift)
        return q, k, x.view(1, -1, 3, 8, 128)[:, :, 2]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        dx = _backward(*ctx.saved_tensors, ctx.shift, dq, dk, dv)
        return dx, None, None, None

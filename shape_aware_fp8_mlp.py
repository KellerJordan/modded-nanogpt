"""Rebuild BF16 activations in the existing backward kernel, retaining cuBLAS dW.

Both weight-gradient contractions use original BF16 operands. This is an
engineering extension of PR449/440 and prior FP8 work (PR306/342/344).
Shanghai Innovation Institute (SII, 上海创智学院).
"""
import torch
from torch import Tensor
import triton
import triton.language as tl
from selective_fp8_mlp import _column_scale, _row_quantize, _weight_scale
from selective_fp8_mlp import _dual_weight_quantize


@triton.jit
def _relu_backward_quantize(DH, Z, H, DZ, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    dh = tl.load(DH + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    z = tl.load(Z + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    # Quantize the BF16-rounded derivative, matching the separate two kernels.
    dz = (dh * (2.0 * tl.maximum(z, 0))).to(DZ.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(dz), 0) / 448.0, 1.0e-12)
    positive = tl.maximum(z, 0)
    tl.store(H + row * WIDTH + col, positive * positive, col < WIDTH)
    tl.store(DZ + row * WIDTH + col, dz, col < WIDTH)
    tl.store(Q + row * WIDTH + col, dz / scale, col < WIDTH)
    tl.store(S + row, scale)


@triton.jit
def _activation_quantize_only(Z, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    z = tl.load(Z + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    positive = tl.maximum(z, 0)
    h = (positive * positive).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(h), 0) / 448.0, 1.0e-12)
    tl.store(Q + row * WIDTH + col, h / scale, col < WIDTH)
    tl.store(S + row, scale)


@torch.library.custom_op("medium_jit_activation_fp8::forward", mutates_args=())
def _forward(x: Tensor, w1: Tensor, w2: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    assert x.ndim == w1.ndim == w2.ndim == 2
    assert x.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()
    assert x.dtype == w1.dtype == w2.dtype == torch.bfloat16
    rows, dim = x.shape
    hidden = w1.shape[0]
    assert w1.shape[1] == dim and w2.shape == (hidden, dim)
    xq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    xs = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    w1q = torch.empty_like(w1, dtype=torch.float8_e4m3fn)
    w1qt = torch.empty((dim, hidden), device=w1.device, dtype=torch.float8_e4m3fn)
    s1 = _weight_scale(w1)
    _row_quantize[(rows,)](x, xq, xs, dim, triton.next_power_of_2(dim), num_warps=4)
    _dual_weight_quantize[(triton.cdiv(hidden, 64), triton.cdiv(dim, 64))](
        w1, w1q, w1qt, s1, hidden, dim, 64, num_warps=4)
    z = torch._scaled_mm(xq, w1q.T, scale_a=xs, scale_b=_column_scale(s1, hidden),
                         out_dtype=torch.bfloat16, use_fast_accum=True)
    hq = torch.empty_like(z, dtype=torch.float8_e4m3fn)
    hs = torch.empty((rows, 1), device=z.device, dtype=torch.float32)
    w2q = torch.empty_like(w2, dtype=torch.float8_e4m3fn)
    w2qt = torch.empty((dim, hidden), device=w2.device, dtype=torch.float8_e4m3fn)
    s2 = _weight_scale(w2)
    _activation_quantize_only[(rows,)](z, hq, hs, hidden, triton.next_power_of_2(hidden), num_warps=4)
    _dual_weight_quantize[(triton.cdiv(hidden, 64), triton.cdiv(dim, 64))](
        w2, w2q, w2qt, s2, hidden, dim, 64, num_warps=4)
    y = torch._scaled_mm(hq, w2qt.T, scale_a=hs, scale_b=_column_scale(s2, dim),
                         out_dtype=torch.bfloat16, use_fast_accum=True)
    return y, z, w1qt, s1, w2q, s2


@_forward.register_fake
def _(x, w1, w2):
    return (x.new_empty((x.shape[0], w2.shape[1])),
            x.new_empty((x.shape[0], w1.shape[0])),
            w1.new_empty((w1.shape[1], w1.shape[0]), dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32),
            torch.empty_like(w2, dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32))


@torch.library.custom_op("medium_jit_activation_fp8::backward", mutates_args=())
def _backward_op(dy: Tensor, x: Tensor, z: Tensor,
                 w1qt: Tensor, s1: Tensor, w2q: Tensor,
                 s2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    dy = dy.contiguous()
    rows, dim = dy.shape
    hidden = z.shape[1]
    gq = torch.empty_like(dy, dtype=torch.float8_e4m3fn)
    gs = torch.empty((rows, 1), device=dy.device, dtype=torch.float32)
    _row_quantize[(rows,)](dy, gq, gs, dim, triton.next_power_of_2(dim), num_warps=4)
    # Use fast FP8 accumulation for both MLP activation gradients. Weight gradients stay BF16.
    dh = torch._scaled_mm(gq, w2q.T, scale_a=gs, scale_b=_column_scale(s2, hidden),
                          out_dtype=torch.bfloat16, use_fast_accum=True)
    h = torch.empty_like(z)
    dz = torch.empty_like(z)
    dzq = torch.empty_like(z, dtype=torch.float8_e4m3fn)
    dzs = torch.empty((rows, 1), device=z.device, dtype=torch.float32)
    _relu_backward_quantize[(rows,)](dh, z, h, dz, dzq, dzs, hidden,
                                      triton.next_power_of_2(hidden), num_warps=4)
    dx = torch._scaled_mm(dzq, w1qt.T, scale_a=dzs, scale_b=_column_scale(s1, dim),
                          out_dtype=torch.bfloat16, use_fast_accum=True)
    dw1 = dz.T @ x
    dw2 = h.T @ dy
    return dx, dw1, dw2


@_backward_op.register_fake
def _(dy, x, z, w1qt, s1, w2q, s2):
    return (torch.empty_like(x), x.new_empty((w1qt.shape[1], w1qt.shape[0])),
            torch.empty_like(w2q, dtype=x.dtype))


def _setup_context(ctx, inputs, output):
    x, _, _ = inputs
    _, z, w1qt, s1, w2q, s2 = output
    ctx.save_for_backward(x, z, w1qt, s1, w2q, s2)
    ctx.mark_non_differentiable(z, w1qt, s1, w2q, s2)
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, *_):
    return _backward_op(dy, *ctx.saved_tensors)


_forward.register_autograd(_backward, setup_context=_setup_context)


def fused_fp8_mlp(x: Tensor, w1: Tensor, w2: Tensor) -> Tensor:
    """FP8 MLP with BF16 weight gradients and no saved squared activation."""
    shape = x.shape
    y, *_ = _forward(x.reshape(-1, shape[-1]), w1, w2)
    return y.reshape(*shape[:-1], w2.shape[1])


@torch.library.custom_op("medium_channel_projection_fp8::forward", mutates_args=())
def _projection_forward(x: Tensor, w: Tensor) -> Tensor:
    assert x.is_contiguous() and w.is_contiguous()
    assert x.dtype == w.dtype == torch.bfloat16 and x.shape[1] == w.shape[1]
    rows, dim = x.shape
    hidden = w.shape[0]
    xq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    xs = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    wq = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    ws = torch.empty((hidden, 1), device=w.device, dtype=torch.float32)
    _row_quantize[(rows,)](x, xq, xs, dim, triton.next_power_of_2(dim), num_warps=4)
    _row_quantize[(hidden,)](w, wq, ws, dim, triton.next_power_of_2(dim), num_warps=4)
    return torch._scaled_mm(xq, wq.T, scale_a=xs, scale_b=ws.T,
                             out_dtype=torch.bfloat16, use_fast_accum=True)


@_projection_forward.register_fake
def _(x, w):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op("medium_channel_projection_fp8::backward", mutates_args=())
def _projection_backward(dy: Tensor, x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    dy = dy.contiguous()
    return dy @ w, dy.T @ x


@_projection_backward.register_fake
def _(dy, x, w):
    return torch.empty_like(x), torch.empty_like(w)


def _projection_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _projection_autograd(ctx, dy):
    return _projection_backward(dy, *ctx.saved_tensors)


_projection_forward.register_autograd(_projection_autograd, setup_context=_projection_setup)


def fp8_qkv_forward(x: Tensor, w: Tensor) -> Tensor:
    """Current per-token/per-output-channel scales; both backward GEMMs BF16."""
    shape = x.shape
    y = _projection_forward(x.reshape(-1, shape[-1]), w)
    return y.reshape(*shape[:-1], w.shape[0])

"""Fuse the Medium FP8 MLP boundary; optionally approximate weight gradients.

The BF16-DW variant aims to preserve the separate expanded path exactly.
The FP8-DW variants need independent full-training quality verification.
FP8 projection/backward ideas predate this work (PR306/342/344/449).
Shanghai Innovation Institute (SII, 上海创智学院).
"""
import torch
from torch import Tensor
import triton
import triton.language as tl
from selective_fp8_mlp import _column_scale, _down_forward, _row_quantize, _weight_scale
from expanded_fp8_mlp import _up_forward


@triton.jit
def _relu_backward_quantize(DH, Z, DZ, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    dh = tl.load(DH + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    z = tl.load(Z + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    # Quantize the BF16-rounded derivative, matching the separate two kernels.
    dz = (dh * (2.0 * tl.maximum(z, 0))).to(DZ.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(dz), 0) / 448.0, 1.0e-12)
    tl.store(DZ + row * WIDTH + col, dz, col < WIDTH)
    tl.store(Q + row * WIDTH + col, dz / scale, col < WIDTH)
    tl.store(S + row, scale)


@triton.jit
def _quantize_transpose(X, QT, S, ROWS: tl.constexpr, COLS: tl.constexpr,
                         B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    mask = (rows[:, None] < ROWS) & (cols[None, :] < COLS)
    x = tl.load(X + rows[:, None] * COLS + cols[None, :], mask, other=0).to(tl.float32)
    q = (x / tl.load(S)).to(QT.dtype.element_ty)
    tl.store(QT + cols[None, :] * ROWS + rows[:, None], q, mask)


def _quantized_transpose(x):
    assert x.is_contiguous() and x.ndim == 2
    rows, cols = x.shape
    scale = _weight_scale(x)
    qt = torch.empty((cols, rows), device=x.device, dtype=torch.float8_e4m3fn)
    _quantize_transpose[(triton.cdiv(rows, 64), triton.cdiv(cols, 64))](
        x, qt, scale, rows, cols, 64, num_warps=4)
    return qt, scale


def _fp8_weight_gradient(left, right):
    """left.T @ right using current per-tensor scales and FP32 accumulation."""
    lqt, ls = _quantized_transpose(left)
    rqt, rs = _quantized_transpose(right)
    return torch._scaled_mm(lqt, rqt.T, scale_a=ls, scale_b=rs,
                            out_dtype=torch.bfloat16, use_fast_accum=False)


@torch.library.custom_op("medium_fused_fp8::forward", mutates_args=())
def _forward(x: Tensor, w1: Tensor, w2: Tensor,
             mode: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    assert mode in (0, 1, 2)
    z, w1qt, s1 = _up_forward(x, w1)
    y, h, w2q, s2 = _down_forward(z, w2)
    return y, z, h, w1qt, s1, w2q, s2


@_forward.register_fake
def _(x, w1, w2, mode):
    return (x.new_empty((x.shape[0], w2.shape[1])),
            x.new_empty((x.shape[0], w1.shape[0])),
            x.new_empty((x.shape[0], w1.shape[0])),
            w1.new_empty((w1.shape[1], w1.shape[0]), dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32),
            torch.empty_like(w2, dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32))


@torch.library.custom_op("medium_fused_fp8::backward", mutates_args=())
def _backward_op(dy: Tensor, x: Tensor, z: Tensor, h: Tensor,
                 w1qt: Tensor, s1: Tensor, w2q: Tensor,
                 s2: Tensor, mode: int) -> tuple[Tensor, Tensor, Tensor]:
    dy = dy.contiguous()
    rows, dim = dy.shape
    hidden = z.shape[1]
    gq = torch.empty_like(dy, dtype=torch.float8_e4m3fn)
    gs = torch.empty((rows, 1), device=dy.device, dtype=torch.float32)
    _row_quantize[(rows,)](dy, gq, gs, dim, triton.next_power_of_2(dim), num_warps=4)
    dh = torch._scaled_mm(gq, w2q.T, scale_a=gs, scale_b=_column_scale(s2, hidden),
                          out_dtype=torch.bfloat16, use_fast_accum=False)
    dz = torch.empty_like(z)
    dzq = torch.empty_like(z, dtype=torch.float8_e4m3fn)
    dzs = torch.empty((rows, 1), device=z.device, dtype=torch.float32)
    _relu_backward_quantize[(rows,)](dh, z, dz, dzq, dzs, hidden,
                                      triton.next_power_of_2(hidden), num_warps=4)
    dx = torch._scaled_mm(dzq, w1qt.T, scale_a=dzs, scale_b=_column_scale(s1, dim),
                          out_dtype=torch.bfloat16, use_fast_accum=False)
    dw1 = _fp8_weight_gradient(dz, x) if mode >= 1 else dz.T @ x
    dw2 = _fp8_weight_gradient(h, dy) if mode >= 2 else h.T @ dy
    return dx, dw1, dw2


@_backward_op.register_fake
def _(dy, x, z, h, w1qt, s1, w2q, s2, mode):
    return (torch.empty_like(x), x.new_empty((w1qt.shape[1], w1qt.shape[0])),
            torch.empty_like(w2q, dtype=x.dtype))


def _setup_context(ctx, inputs, output):
    x, _, _, mode = inputs
    _, z, h, w1qt, s1, w2q, s2 = output
    ctx.save_for_backward(x, z, h, w1qt, s1, w2q, s2)
    ctx.mode = mode
    ctx.mark_non_differentiable(z, h, w1qt, s1, w2q, s2)
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, *_):
    return (*_backward_op(dy, *ctx.saved_tensors, ctx.mode), None)


_forward.register_autograd(_backward, setup_context=_setup_context)


def fused_fp8_mlp(x: Tensor, w1: Tensor, w2: Tensor, mode: int = 0) -> Tensor:
    """mode=0 BF16 dW; mode=1 FP8 up dW; mode=2 FP8 both dW."""
    shape = x.shape
    y, *_ = _forward(x.reshape(-1, shape[-1]), w1, w2, mode)
    return y.reshape(*shape[:-1], w2.shape[1])

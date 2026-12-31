"""Experimental FP8 up projection, on top of the published PR449 down path.

Both weight-gradient contractions keep their original BF16 inputs. Forward
and input gradients are approximate. Synthetic checks do not prove convergence.
Shanghai Innovation Institute (SII, 上海创智学院).
"""
import torch
from torch import Tensor
import triton

from selective_fp8_mlp import (
    _column_scale, _dual_weight_quantize, _row_quantize, _weight_scale,
    selective_fp8_down,
)


@torch.library.custom_op("medium_expanded_fp8::up_forward", mutates_args=())
def _up_forward(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    assert x.ndim == w.ndim == 2 and x.shape[1] == w.shape[1]
    assert x.is_contiguous() and w.is_contiguous()
    assert x.dtype == w.dtype == torch.bfloat16
    rows, dim = x.shape
    hidden = w.shape[0]
    xq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    xs = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    wq = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    wqt = torch.empty((dim, hidden), device=w.device, dtype=torch.float8_e4m3fn)
    ws = _weight_scale(w)
    _row_quantize[(rows,)](x, xq, xs, dim, triton.next_power_of_2(dim), num_warps=4)
    _dual_weight_quantize[(triton.cdiv(hidden, 64), triton.cdiv(dim, 64))](
        w, wq, wqt, ws, hidden, dim, 64, num_warps=4)
    y = torch._scaled_mm(xq, wq.T, scale_a=xs,
                         scale_b=_column_scale(ws, hidden),
                         out_dtype=torch.bfloat16, use_fast_accum=True)
    return y, wqt, ws


@_up_forward.register_fake
def _(x, w):
    return (x.new_empty((x.shape[0], w.shape[0])),
            w.new_empty((w.shape[1], w.shape[0]), dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32))


@torch.library.custom_op("medium_expanded_fp8::up_backward", mutates_args=())
def _up_backward(dy: Tensor, x: Tensor, wqt: Tensor,
                 ws: Tensor) -> tuple[Tensor, Tensor]:
    dy = dy.contiguous()
    rows, hidden = dy.shape
    dim = x.shape[1]
    gq = torch.empty_like(dy, dtype=torch.float8_e4m3fn)
    gs = torch.empty((rows, 1), device=dy.device, dtype=torch.float32)
    _row_quantize[(rows,)](dy, gq, gs, hidden,
                           triton.next_power_of_2(hidden), num_warps=4)
    dx = torch._scaled_mm(gq, wqt.T, scale_a=gs,
                          scale_b=_column_scale(ws, dim),
                          out_dtype=torch.bfloat16, use_fast_accum=False)
    dw = dy.T @ x
    return dx, dw


@_up_backward.register_fake
def _(dy, x, wqt, ws):
    return torch.empty_like(x), x.new_empty((wqt.shape[1], wqt.shape[0]))


def _setup_context(ctx, inputs, output):
    x, _ = inputs
    _, wqt, ws = output
    ctx.save_for_backward(x, wqt, ws)
    ctx.mark_non_differentiable(wqt, ws)
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, _dwqt, _dws):
    return _up_backward(dy, *ctx.saved_tensors)


_up_forward.register_autograd(_backward, setup_context=_setup_context)


def selective_fp8_up(x: Tensor, w: Tensor) -> Tensor:
    """Apply x @ w.T; w keeps the Medium up bank's (hidden, dim) layout."""
    shape = x.shape
    y, _, _ = _up_forward(x.reshape(-1, shape[-1]), w)
    return y.reshape(*shape[:-1], w.shape[0])


def expanded_fp8_mlp(x: Tensor, w1: Tensor, w2: Tensor) -> Tensor:
    return selective_fp8_down(selective_fp8_up(x, w1), w2)

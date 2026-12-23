"""Medium MLP down projection with FP8 activations and BF16 weight gradients.

This experimental module adapts the repository's existing FP8 GEMM idea to the
Medium MLP. Scales are recomputed from this operation's inputs, with no delayed
statistics or learned state. It is not a validated training-speed result.
"""
import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit
def _relu_square_quantize(Z, H, Q, S, ROWS: tl.constexpr, WIDTH: tl.constexpr,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    z = tl.load(Z + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    positive = tl.maximum(z, 0)
    # Match the BF16 reference's rounding before quantizing the activation.
    h = (positive * positive).to(H.dtype.element_ty).to(tl.float32)
    amax = tl.max(tl.abs(h), 0)
    scale = tl.maximum(amax / 448.0, 1.0e-12)
    tl.store(H + row * WIDTH + col, h, col < WIDTH)
    tl.store(Q + row * WIDTH + col, h / scale, col < WIDTH)
    tl.store(S + row, scale)


@triton.jit
def _row_quantize(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1.0e-12)
    tl.store(Q + row * WIDTH + col, x / scale, col < WIDTH)
    tl.store(S + row, scale)


@triton.jit
def _dual_weight_quantize(W, QR, QT, S, H: tl.constexpr, D: tl.constexpr,
                          B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    mask = (rows[:, None] < H) & (cols[None, :] < D)
    w = tl.load(W + rows[:, None] * D + cols[None, :], mask, other=0).to(tl.float32)
    q = (w / tl.load(S)).to(QR.dtype.element_ty)
    tl.store(QR + rows[:, None] * D + cols[None, :], q, mask)
    tl.store(QT + cols[None, :] * H + rows[:, None], q, mask)


@torch.compile(fullgraph=True)
def _weight_scale(w):
    return (w.float().abs().amax() / 448.0).clamp_min(1.0e-12)


@torch.compile(fullgraph=True)
def _column_scale(s, width: int):
    return s.expand(1, width).contiguous()


@torch.compile(fullgraph=True)
def _relu_square_backward(dh, z):
    return (dh.float() * (2.0 * z.float().clamp_min(0))).to(z.dtype)


@torch.library.custom_op("medium_selective_fp8::down_forward", mutates_args=())
def _down_forward(z: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    assert z.ndim == w.ndim == 2 and z.shape[1] == w.shape[0]
    assert z.is_contiguous() and w.is_contiguous()
    assert z.dtype == w.dtype == torch.bfloat16
    rows, hidden = z.shape
    dim = w.shape[1]
    h = torch.empty_like(z)
    hq = torch.empty_like(z, dtype=torch.float8_e4m3fn)
    hs = torch.empty((rows, 1), device=z.device, dtype=torch.float32)
    wq = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    wqt = torch.empty((dim, hidden), device=w.device, dtype=torch.float8_e4m3fn)
    ws = _weight_scale(w)
    _relu_square_quantize[(rows,)](z, h, hq, hs, rows, hidden,
                                  triton.next_power_of_2(hidden), num_warps=4)
    _dual_weight_quantize[(triton.cdiv(hidden, 64), triton.cdiv(dim, 64))](
        w, wq, wqt, ws, hidden, dim, 64, num_warps=4)
    y = torch._scaled_mm(hq, wqt.T, scale_a=hs, scale_b=_column_scale(ws, dim),
                         out_dtype=torch.bfloat16, use_fast_accum=True)
    return y, h, wq, ws


@_down_forward.register_fake
def _(z, w):
    return (z.new_empty((z.shape[0], w.shape[1])), torch.empty_like(z),
            torch.empty_like(w, dtype=torch.float8_e4m3fn),
            z.new_empty((), dtype=torch.float32))


@torch.library.custom_op("medium_selective_fp8::down_backward", mutates_args=())
def _down_backward(dy: Tensor, z: Tensor, h: Tensor, wq: Tensor,
                   ws: Tensor) -> tuple[Tensor, Tensor]:
    dy = dy.contiguous()
    rows, dim = dy.shape
    hidden = z.shape[1]
    gq = torch.empty_like(dy, dtype=torch.float8_e4m3fn)
    gs = torch.empty((rows, 1), device=dy.device, dtype=torch.float32)
    _row_quantize[(rows,)](dy, gq, gs, dim, triton.next_power_of_2(dim), num_warps=4)
    dh = torch._scaled_mm(gq, wq.T, scale_a=gs, scale_b=_column_scale(ws, hidden),
                          out_dtype=torch.bfloat16, use_fast_accum=False)
    dz = _relu_square_backward(dh, z)
    # The contraction over tokens remains BF16; it uses the original h and dy.
    dw = h.T @ dy
    return dz, dw


@_down_backward.register_fake
def _(dy, z, h, wq, ws):
    return torch.empty_like(z), torch.empty_like(wq, dtype=z.dtype)


def _setup_context(ctx, inputs, output):
    z, _ = inputs
    _, h, wq, ws = output
    ctx.save_for_backward(z, h, wq, ws)
    ctx.mark_non_differentiable(h, wq, ws)
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, _dh, _dwq, _dws):
    dz, dw = _down_backward(dy, *ctx.saved_tensors)
    return dz, dw


_down_forward.register_autograd(_backward, setup_context=_setup_context)


def selective_fp8_down(z: Tensor, w: Tensor) -> Tensor:
    """Apply relu(z)^2 @ w; w has the Medium bank's (hidden, dim) layout."""
    original_shape = z.shape
    y, _, _, _ = _down_forward(z.reshape(-1, original_shape[-1]), w)
    return y.reshape(*original_shape[:-1], w.shape[1])

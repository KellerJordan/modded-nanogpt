"""Sampled LM-head weight gradient (the idea of PR #371 / #382), in the backward of the sampled CPLM cross-entropy.

What it replaces: the dense dW = x^T @ g GEMM of the lm_head (n_rows x 768 x P) on the sampled-softmax steps with at
least MIN_ROWS rows. Why it is faster: the GEMM runs over n_rows / GROUP rows instead of n_rows.

The logit gradient splits as g = max(g, 0) + min(g, 0). The positive part (the softmax mass, dense over all P candidate
columns) is sampled: one row out of every GROUP, picked by a hash of a device-side counter, with weight GROUP. The
negative part lives only on the target columns (the MTP targets and the prefix target) and is added exactly. The <copy>
column of the CPLM mixture can carry either sign on any row, so it is left out of the sample and added exactly. The
resulting dW is unbiased; dX stays exact (dense GEMM).

Both SampledCPLMCrossEntropy.backward and FusedCPLMCrossEntropy.backward call this whenever n_rows >= MIN_ROWS
(including Stage 3 Taper full-vocab steps; smaller stages such as Stage 4 extension stay dense). COUNTER is a device
tensor the captured graphs bake: main() creates it once (init), and the address census
(perf/cuda_graphs/baked_addresses.py) checks that it survives the post-warmup reset.
"""
import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels.sampled_cross_entropy import sampled_densify_t
from track_1_short.perf.kernels.transpose import transpose_copy

GROUP = 4             # one sampled row per GROUP rows, weight GROUP
MIN_ROWS = 32768      # smaller backwards stay dense
SAMPLE_STRIDE = 8     # the counter advances by this per call; ranks start at rank % SAMPLE_STRIDE
SAMPLE_RANK = 0
COUNTER = None
assert GROUP >= 1 and GROUP & (GROUP - 1) == 0, "GROUP must be a power of two"


def init(device, rank=0):
    """One counter per rank (different samples on different ranks); it advances by SAMPLE_STRIDE on every call,
    graph replays included."""
    global COUNTER, SAMPLE_RANK
    assert COUNTER is None
    SAMPLE_RANK = rank % SAMPLE_STRIDE
    COUNTER = torch.full((), SAMPLE_RANK, device=device, dtype=torch.int64)


@triton.jit
def _selected_row(group, counter, K: tl.constexpr):
    z = group.to(tl.uint32) ^ ((counter.to(tl.uint32) + 72821) * 0x9e3779b9)
    z = (z ^ (z >> 16)) * 0x85ebca6b
    z = (z ^ (z >> 13)) * 0xc2b2ae35
    z = z ^ (z >> 16)
    return group * K + (z & (K - 1)).to(tl.int32)


@triton.jit
def _sample_transpose(A, O, COUNTER, CC, T, D, K: tl.constexpr, POSITIVE: tl.constexpr,
                      BG: tl.constexpr = 64, BD: tl.constexpr = 128):
    """O[d, j] = A[row_j, d] for group j; with POSITIVE, max(., 0) and the CC (<copy>) column set to zero."""
    group = tl.program_id(0) * BG + tl.arange(0, BG)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    row = _selected_row(group, tl.load(COUNTER), K).to(tl.int64)
    a = tl.load(A + row[:, None] * D + d[None, :], (row[:, None] < T) & (d[None, :] < D), 0.0).to(tl.float32)
    if POSITIVE:
        a = tl.maximum(a, 0.)
        a = tl.where(d[None, :] == tl.load(CC), 0., a)
    tl.store(O + d[None, :].to(tl.int64) * (T // K) + group[:, None], a,
             (group[:, None] < T // K) & (d[None, :] < D))


@triton.jit
def _negative_add(X, G, TPOS, PPOS, CC, O, XS, GS, T, V, D, N: tl.constexpr,
                  BT: tl.constexpr = 32, BD: tl.constexpr = 128):
    """O[idx, d] += x[row, d] * min(g[row, idx], 0) over the target columns (MTP + prefix), each once, CC excluded."""
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    cc = tl.load(CC)
    x = tl.load(X + row[:, None].to(tl.int64) * D + d[None, :], (row[:, None] < T) & (d[None, :] < D),
                0.0).to(tl.float32) * (tl.load(XS) * tl.load(GS))
    for q in tl.static_range(N + 1):
        if q < N:
            idx = tl.load(TPOS + row + q, row + q < T, -1)
        else:
            idx = tl.load(PPOS + row, row < T, -1)
        valid = (row < T) & (idx >= 0) & (idx < V) & (idx != cc)
        for earlier in tl.static_range(q):
            previous = tl.load(TPOS + row + earlier, row + earlier < T, -1)
            valid = valid & (idx != previous)
        val = tl.minimum(tl.load(G + row.to(tl.int64) * V + idx, valid, 0.0).to(tl.float32), 0.)
        tl.atomic_add(O + idx[:, None] * D + d[None, :], x * val[:, None],
                      valid[:, None] & (d[None, :] < D) & (val[:, None] != 0), sem='relaxed')


@triton.jit
def _negative_copy_add(X, G, TPOS, PPOS, PW, CC, O, XS, GS, COUNTER, T, V, D,
                       N: tl.constexpr, STRIDE: tl.constexpr,
                       BT: tl.constexpr = 64, BD: tl.constexpr = 128):
    """Fused exact negative target pass + exact <copy> column reduction + counter advance.
    Reads X once instead of twice, skips dead PPOS/G random reads whenever PW[0] == 0 (Stage 2/3),
    and folds the standalone _advance launch."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row = pid0 * BT + tl.arange(0, BT)
    d = pid1 * BD + tl.arange(0, BD)
    row64 = row.to(tl.int64)
    rmask = row < T
    dmask = d < D
    cc = tl.load(CC).to(tl.int64)
    xs_gs = tl.load(XS) * tl.load(GS)
    x = tl.load(X + row64[:, None] * D + d[None, :], rmask[:, None] & dmask[None, :], 0.0).to(tl.float32) * xs_gs

    g_cc = tl.load(G + row64 * V + cc, rmask, 0.0).to(tl.float32)
    part_cc = tl.sum(x * g_cc[:, None], axis=0)
    tl.atomic_add(O + cc * D + d, part_cc, dmask, sem='relaxed')

    t0 = tl.load(TPOS + row, rmask, -1)
    v0 = rmask & (t0 >= 0) & (t0 < V) & (t0 != cc)
    g0 = tl.minimum(tl.load(G + row64 * V + t0, v0, 0.0).to(tl.float32), 0.0)
    tl.atomic_add(O + t0[:, None] * D + d[None, :], x * g0[:, None],
                  v0[:, None] & dmask[None, :] & (g0[:, None] != 0.0), sem='relaxed')

    if N >= 2:
        t1 = tl.load(TPOS + row + 1, row + 1 < T, -1)
        v1 = rmask & (t1 >= 0) & (t1 < V) & (t1 != cc) & (t1 != t0)
        g1 = tl.minimum(tl.load(G + row64 * V + t1, v1, 0.0).to(tl.float32), 0.0)
        tl.atomic_add(O + t1[:, None] * D + d[None, :], x * g1[:, None],
                      v1[:, None] & dmask[None, :] & (g1[:, None] != 0.0), sem='relaxed')

    if N >= 3:
        t2 = tl.load(TPOS + row + 2, row + 2 < T, -1)
        v2 = rmask & (t2 >= 0) & (t2 < V) & (t2 != cc) & (t2 != t0) & (t2 != t1)
        g2 = tl.minimum(tl.load(G + row64 * V + t2, v2, 0.0).to(tl.float32), 0.0)
        tl.atomic_add(O + t2[:, None] * D + d[None, :], x * g2[:, None],
                      v2[:, None] & dmask[None, :] & (g2[:, None] != 0.0), sem='relaxed')

    if tl.load(PW) > 0.0:
        tp = tl.load(PPOS + row, rmask, -1)
        vp = rmask & (tp >= 0) & (tp < V) & (tp != cc) & (tp != t0)
        if N >= 2:
            vp = vp & (tp != t1)
        if N >= 3:
            vp = vp & (tp != t2)
        gp = tl.minimum(tl.load(G + row64 * V + tp, vp, 0.0).to(tl.float32), 0.0)
        tl.atomic_add(O + tp[:, None] * D + d[None, :], x * gp[:, None],
                      vp[:, None] & dmask[None, :] & (gp[:, None] != 0.0), sem='relaxed')

    if pid0 == 0 and pid1 == 0:
        tl.store(COUNTER, tl.load(COUNTER) + STRIDE)


@triton.jit
def _copy_add_advance(X, G, CC, O, XS, GS, COUNTER, T, V, D, STRIDE: tl.constexpr,
                      BT: tl.constexpr = 128, BD: tl.constexpr = 128):
    """_copy_add with fused counter advance (eliminates separate _advance[(1,)] launch)."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row = pid0 * BT + tl.arange(0, BT)
    d = pid1 * BD + tl.arange(0, BD)
    cc = tl.load(CC).to(tl.int64)
    x = tl.load(X + row[:, None].to(tl.int64) * D + d[None, :], (row[:, None] < T) & (d[None, :] < D),
                0.0).to(tl.float32)
    g = tl.load(G + row.to(tl.int64) * V + cc, row < T, 0.0).to(tl.float32)
    part = tl.sum(x * g[:, None], axis=0) * (tl.load(XS) * tl.load(GS))
    tl.atomic_add(O + cc * D + d, part, d < D, sem='relaxed')
    if pid0 == 0 and pid1 == 0:
        tl.store(COUNTER, tl.load(COUNTER) + STRIDE)


def _sampled_head_wg_core(g: torch.Tensor, x: torch.Tensor, tpos: torch.Tensor, ppos: torch.Tensor,
                          pw: torch.Tensor, copy_col: torch.Tensor, xs: torch.Tensor, gs: torch.Tensor,
                          counter: torch.Tensor, n_predict: int, group: int) -> torch.Tensor:
    """Compute [V, D] fp32 dW^T with sampled positive part + exact negative/copy parts and advance counter."""
    t, v = g.shape
    d = x.shape[1]
    assert t % group == 0 and (t // group) % 16 == 0 and 1 <= n_predict <= 3
    gp = torch.empty((v, t // group), device=g.device, dtype=g.dtype)
    xp = torch.empty((d, t // group), device=x.device, dtype=x.dtype)
    _sample_transpose[(triton.cdiv(t // group, 64), triton.cdiv(v, 128))](g, gp, counter, copy_col, t, v, group, True)
    _sample_transpose[(triton.cdiv(t // group, 64), triton.cdiv(d, 128))](x, xp, counter, copy_col, t, d, group, False)
    out_t = torch._scaled_mm(gp, xp.T, scale_a=gs * group, scale_b=xs, out_dtype=torch.float32, use_fast_accum=False)
    if n_predict == 1:
        _negative_copy_add[(triton.cdiv(t, 32), triton.cdiv(d, 128))](
            x, g, tpos, ppos, pw, copy_col, out_t, xs, gs, counter, t, v, d,
            N=1, STRIDE=SAMPLE_STRIDE, BT=32, BD=128, num_warps=2)
    else:
        _negative_add[(triton.cdiv(t, 32), triton.cdiv(d, 128))](x, g, tpos, ppos, copy_col, out_t, xs, gs, t, v, d,
                                                                 n_predict)
        _copy_add_advance[(triton.cdiv(t, 128), triton.cdiv(d, 128))](
            x, g, copy_col, out_t, xs, gs, counter, t, v, d, STRIDE=SAMPLE_STRIDE)
    return out_t


@torch.library.custom_op("nanogpt::sampled_head_wg", mutates_args=("counter",))
def sampled_head_wg(g: torch.Tensor, x: torch.Tensor, tpos: torch.Tensor, ppos: torch.Tensor, pw: torch.Tensor,
                    copy_col: torch.Tensor, xs: torch.Tensor, gs: torch.Tensor, counter: torch.Tensor,
                    n_predict: int, group: int) -> torch.Tensor:
    """dW [D, V] bf16 of x^T @ g: positive part sampled (weight group), negative part and <copy> exact."""
    out_t = _sampled_head_wg_core(g, x, tpos, ppos, pw, copy_col, xs, gs, counter, n_predict, group)
    out = torch.empty((x.shape[1], g.shape[1]), device=x.device, dtype=torch.bfloat16)
    transpose_copy(out_t, out)
    return out


@sampled_head_wg.register_fake
def _(g, x, tpos, ppos, pw, copy_col, xs, gs, counter, n_predict, group):
    return x.new_empty((x.shape[1], g.shape[1]), dtype=torch.bfloat16)


@torch.library.custom_op("nanogpt::sampled_head_wg_densify", mutates_args=("counter",))
def sampled_head_wg_densify(g: torch.Tensor, x: torch.Tensor, tpos: torch.Tensor, ppos: torch.Tensor, pw: torch.Tensor,
                            copy_col: torch.Tensor, vocab_pos: torch.Tensor, xs: torch.Tensor, gs: torch.Tensor,
                            counter: torch.Tensor, n_predict: int, group: int) -> torch.Tensor:
    """Fused sampled dW + transpose + densify straight into [D, V_full] bf16 (no [D, P] buffer or transpose_copy)."""
    out_t = _sampled_head_wg_core(g, x, tpos, ppos, pw, copy_col, xs, gs, counter, n_predict, group)
    grad_w = torch.empty((x.shape[1], vocab_pos.numel()), device=x.device, dtype=torch.bfloat16)
    sampled_densify_t(out_t, vocab_pos, grad_w)
    return grad_w


@sampled_head_wg_densify.register_fake
def _(g, x, tpos, ppos, pw, copy_col, vocab_pos, xs, gs, counter, n_predict, group):
    return x.new_empty((x.shape[1], vocab_pos.numel()), dtype=torch.bfloat16)


def ce_backward(grad_input, w_t, x_f8, x_s, w_s, grad_s, n_predict, copy_col, target_pos, prefix_pos,
                prefix_weight=None, vocab_pos=None):
    """_ce_backward_gemms with the sampled dW: dX exact, dW from sampled_head_wg (layout [D, P]) or,
    when vocab_pos is provided, directly densified into [D, V_full] bf16."""
    x_scale = grad_input.new_tensor(x_s, dtype=torch.float32)
    w_scale = grad_input.new_tensor(w_s, dtype=torch.float32)
    grad_scale = grad_input.new_tensor(grad_s, dtype=torch.float32)
    pw = (grad_input.new_ones((1,), dtype=torch.float32) if prefix_weight is None
          else prefix_weight.reshape(1).to(torch.float32).contiguous())
    grad_x = torch._scaled_mm(grad_input, w_t.T, out_dtype=torch.bfloat16, scale_a=grad_scale, scale_b=w_scale,
                              use_fast_accum=False)
    if vocab_pos is not None:
        grad_w = torch.ops.nanogpt.sampled_head_wg_densify(
            grad_input, x_f8, target_pos, prefix_pos, pw, copy_col, vocab_pos, x_scale, grad_scale, COUNTER,
            n_predict, GROUP)
    else:
        grad_w = torch.ops.nanogpt.sampled_head_wg(
            grad_input, x_f8, target_pos, prefix_pos, pw, copy_col, x_scale, grad_scale, COUNTER, n_predict, GROUP)
    return grad_x, grad_w

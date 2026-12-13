"""Fused QK-norm + RoPE + optional centered Bias-Aware SSMax for attention, and packed FP8 QKV projection.

What it replaces: the aten chain  qkv = x @ W.T -> split -> rms_norm(q), rms_norm(k) -> rotary -> FA3.
Why it is faster: Q, K and V come from ONE fp8 GEMM against a packed [Q; K; V] weight cache
(perf/kernels/fp8_attention_quant.py), and the QK rms-norm (@Grad62304977), rotary, and optional
query-side window/doc-aware Bias-Aware SSMax scaling tau = max(0.25, 1 + s_h * (log N_vis - 5.5)) run
as one Triton pass that writes the separate Q and K tensors FA3 reads. In the backward, the
norm/rotary/SSMax gradient, the V gradient and their dual-layout e4m3 quantize are one kernel.
Invariants: the norm/rotary/SSMax math runs in fp32 with eps 1.1920928955078125e-7 (F.rms_norm's fp32 eps),
and the QK gradient is rounded to bf16 before the fp8 cast, matching the aten chain these replace.
When log_n / ssmax_s are None, USE_SSMAX=False compiles out SSMax completely (bit-identical to #406).
Q and K keep the layer's own head width (64 or 128): FA3 reads them unpadded.

Provenance: record #344 (packed fp8 QKV, fused norm/rotary); record #360 (mixed head widths without
padding; the activation quantize hoisted out of the op so layers reading the same input share it);
PR #406 (hoisted backward loads + contiguous factor2 flip); PR #409 (centered Bias-Aware SSMax).
"""
import torch
import triton
import triton.language as tl

SSMAX_LOG_CENTER = 5.5


@triton.jit
def _ssmax_log_n_kernel(
    seqlens_ptr,
    cap_ptr,
    out_short_ptr, out_paired_ptr, out_long_ptr,
    tokens: tl.constexpr,
    num_seqlens: tl.constexpr,
    N_ITERS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    LOG_CENTER: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = token < tokens

    # Exact upper-bound binary search: largest seqlens[i] <= token.
    lo = tl.zeros((BLOCK_T,), dtype=tl.int32)
    hi = tl.full((BLOCK_T,), num_seqlens - 1, dtype=tl.int32)
    for _ in tl.static_range(N_ITERS):
        mid = (lo + hi) >> 1
        val = tl.load(seqlens_ptr + mid, mask=mask, other=0)
        go_right = val <= token
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    seg_id = tl.maximum(lo - 1, 0)
    doc_start = tl.load(seqlens_ptr + seg_id, mask=mask, other=0)

    cap_s = tl.load(cap_ptr + 0).to(tl.float32)
    cap_p = tl.load(cap_ptr + 1).to(tl.float32)
    cap_l = tl.load(cap_ptr + 2).to(tl.float32)

    pos = tl.maximum(1.0, token.to(tl.float32) - doc_start.to(tl.float32) + 1.0)
    tl.store(out_short_ptr + token, tl.log(tl.minimum(pos, cap_s)) - LOG_CENTER, mask=mask)
    tl.store(out_paired_ptr + token, tl.log(tl.minimum(pos * 2.0, cap_p)) - LOG_CENTER, mask=mask)
    tl.store(out_long_ptr + token, tl.log(tl.minimum(pos, cap_l)) - LOG_CENTER, mask=mask)


def compute_ssmax_log_n(seqlens, tokens: int, cap):
    """Fused 1-launch doc/window-aware centered log N_vis for short, paired-short, and long layers."""
    num_seqlens = seqlens.shape[0]
    out_short = torch.empty((tokens,), device=seqlens.device, dtype=torch.float32)
    out_paired = torch.empty((tokens,), device=seqlens.device, dtype=torch.float32)
    out_long = torch.empty((tokens,), device=seqlens.device, dtype=torch.float32)
    block_t = 256
    n_iters = max(1, (num_seqlens - 1).bit_length() + 1)
    _ssmax_log_n_kernel[(triton.cdiv(tokens, block_t),)](
        seqlens, cap, out_short, out_paired, out_long,
        tokens=tokens, num_seqlens=num_seqlens, N_ITERS=n_iters, BLOCK_T=block_t,
        LOG_CENTER=SSMAX_LOG_CENTER,
    )
    return out_short, out_paired, out_long


@triton.jit
def _qk_norm_rope_forward_kernel(
    qk, factor1, factor2, out_q, out_k,
    log_n_ptr, ssmax_s_ptr,
    rows: tl.constexpr,
    num_heads: tl.constexpr,
    heads2: tl.constexpr,
    qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    stride_qkt: tl.constexpr,
    stride_qkh: tl.constexpr,
    factor_stride_t: tl.constexpr,
    stride_out_t: tl.constexpr,
    PAIRED: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    USE_SSMAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < rows) & (offs_d[None, :] < qk_dim)

    token = offs_m // heads2
    input_head = offs_m % heads2
    x = tl.load(
        qk + token[:, None] * stride_qkt + input_head[:, None] * stride_qkh + offs_d[None, :],
        mask=mask, other=0.0,
    )
    # RoPE swaps adjacent lanes. The full Q/K tile is already resident, so form the swapped view
    # in registers instead of reading it from HBM again.
    x_flip = tl.reshape(
        tl.flip(tl.reshape(x, (BLOCK_M, BLOCK_D // 2, 2)), dim=2),
        (BLOCK_M, BLOCK_D),
    )
    x = x.to(tl.float32)
    x_flip = x_flip.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / qk_dim + 1.1920928955078125e-7)
    logical_head = input_head % num_heads
    if PAIRED:
        # Paired heads: head h of token t lands at token 2t + h // (num_heads/2), so adjacent heads
        # attend to each other's keys; odd heads read the second half of the paired rotary row.
        output_token = 2 * token + logical_head // (num_heads // 2)
        output_head = logical_head % (num_heads // 2)
        factor_offset = ((logical_head % 2) * qk_dim)[:, None]
    else:
        output_token = token
        output_head = logical_head
        factor_offset = 0
    factor_ptrs = token[:, None] * factor_stride_t + factor_offset + offs_d[None, :]
    f1 = tl.load(factor1 + factor_ptrs, mask=mask, other=0.0).to(tl.float32)
    f2 = tl.load(factor2 + factor_ptrs, mask=mask, other=0.0).to(tl.float32)
    y = f1 * (x * rstd[:, None]) + f2 * (x_flip * rstd[:, None])

    if KEY_OFFSET:
        # Partial key offset: a key's stationary (non-rotating) dims come from the previous token.
        shift_row = (input_head >= num_heads) & (token > 0)
        previous_token = tl.maximum(token - 1, 0)
        x_previous = tl.load(
            qk + previous_token[:, None] * stride_qkt + input_head[:, None] * stride_qkh + offs_d[None, :],
            mask=mask & shift_row[:, None], other=0.0,
        ).to(tl.float32)
        previous_rstd = tl.rsqrt(tl.sum(x_previous * x_previous, axis=1) / qk_dim + 1.1920928955078125e-7)
        shift = shift_row[:, None] & (offs_d[None, :] >= rotary_dim)
        y = tl.where(shift, x_previous * previous_rstd[:, None], y)

    output_ptrs = output_token[:, None] * stride_out_t + output_head[:, None] * qk_dim + offs_d[None, :]
    if USE_SSMAX:
        is_q = input_head < num_heads
        row_q_mask = (offs_m < rows) & is_q
        log_n = tl.load(log_n_ptr + token, mask=row_q_mask, other=0.0).to(tl.float32)
        s_h = tl.load(ssmax_s_ptr + logical_head, mask=row_q_mask, other=0.0).to(tl.float32)
        tau = tl.maximum(0.25, 1.0 + s_h * log_n)
        tl.store(out_q + output_ptrs, y * tau[:, None], mask=mask & is_q[:, None])
        tl.store(out_k + output_ptrs, y, mask=mask & (~is_q[:, None]))
    else:
        tl.store(out_q + output_ptrs, y, mask=mask & (input_head[:, None] < num_heads))
        tl.store(out_k + output_ptrs, y, mask=mask & (input_head[:, None] >= num_heads))


def qk_norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset,
                         log_n=None, ssmax_s=None, num_warps=2):
    """(q, k), each [tokens, heads, qk_dim] ([2 * tokens, heads / 2, qk_dim] when paired), from the
    packed [tokens, 2 * heads, qk_dim] QK projection. Dims from `rotary_dim` on are stationary (they are
    what the key offset shifts). Forward only: validation calls it directly, and the fp8 training path
    (PackedFP8QKVFunction) has its own fused backward."""
    tokens, heads2, qk_dim = qk.shape
    assert heads2 == 2 * num_heads
    assert factor1.shape == factor2.shape == (tokens, qk_dim * (2 if paired else 1))
    assert not (paired and key_offset)
    assert (log_n is None) == (ssmax_s is None), "log_n and ssmax_s must be passed together"
    use_ssmax = log_n is not None
    # Shifted keys require an extra token-row load and favor smaller row tiles.
    block_m = 4 if key_offset else 8
    output_shape = (tokens * 2, num_heads // 2, qk_dim) if paired else (tokens, num_heads, qk_dim)
    # Keep Q and K in independent allocations. Returning views into one shared allocation makes
    # functionalization clone both views before this mutating Triton call and copy them back after.
    out_q = torch.empty(output_shape, device=qk.device, dtype=qk.dtype)
    out_k = torch.empty(output_shape, device=qk.device, dtype=qk.dtype)
    rows = tokens * heads2
    _qk_norm_rope_forward_kernel[(triton.cdiv(rows, block_m),)](
        qk, factor1, factor2, out_q, out_k,
        log_n if use_ssmax else qk, ssmax_s if use_ssmax else qk,
        rows=rows, num_heads=num_heads, heads2=heads2,
        qk_dim=qk_dim, rotary_dim=rotary_dim,
        stride_qkt=qk.stride(0), stride_qkh=qk.stride(1),
        factor_stride_t=factor1.stride(0), stride_out_t=out_q.stride(0),
        PAIRED=paired, KEY_OFFSET=key_offset, USE_SSMAX=use_ssmax,
        BLOCK_M=block_m, BLOCK_D=triton.next_power_of_2(qk_dim), num_warps=num_warps,
    )
    return out_q, out_k


@triton.jit
def _flip_adjacent_pairs(t, BLOCK_T: tl.constexpr, BLOCK_QK: tl.constexpr):
    """t[:, d ^ 1] as a register permutation (bit-exact: tl.flip swaps the 16-bit patterns)."""
    return tl.reshape(tl.flip(tl.reshape(t, (BLOCK_T, BLOCK_QK // 2, 2)), dim=2), (BLOCK_T, BLOCK_QK))


# The QK-norm/rotary/SSMax backward, the V gradient and the dual-layout e4m3 quantize of both, in one kernel
# per attention layer. The grid is head-fastest so factor1/factor2 are read about once instead of once
# per head. The axis=1 reductions are bit-identical under any BLOCK_T: BLOCK_T only grows dim 0.
# Two memory-system choices took the kernel from 1.8 to 2.9 TB/s on the wide layers, against an earlier
# spelling of the same arithmetic (expression for expression):
#  * factor2 is loaded CONTIGUOUSLY and swapped in registers. Gathering it at `offs_d ^ 1` gave Triton a
#    layout whose 32 lanes sit on 32 different token rows (one 2-byte load from 32 distinct 128 B lines per
#    instruction) plus a smem layout conversion; swapping after a vector load is a pure permutation.
#  * every load (x, grad, grad_next, grad_v, f1, f2, and optional log_n/s_h) is issued up front, before the
#    first dependent op and store, so a CTA keeps all of its ~56 KB in flight. The reduction layouts (and so
#    the fp32 summation order of both axis=1 sums) are unchanged: identical output bytes when USE_SSMAX=False.
@triton.jit
def _qkv_norm_rope_pack_fp8_backward_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2,
    grad_row, grad_transposed, grad_scale_ptr,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr,
    num_blocks: tl.constexpr,
    num_heads: tl.constexpr,
    qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    v_dim: tl.constexpr,
    qkv_dim: tl.constexpr,
    stride_qkt: tl.constexpr,
    stride_qkh: tl.constexpr,
    factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr,
    stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr,
    stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr,
    stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    USE_SSMAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    logical_head = tl.program_id(0)
    pid_t = tl.program_id(1)
    token = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_QK)
    token_mask = token < tokens
    qk_mask = token_mask[:, None] & (offs_d[None, :] < qk_dim)

    if PAIRED:
        output_token = 2 * token + logical_head // (num_heads // 2)
        output_head = logical_head % (num_heads // 2)
        factor_offset = (logical_head % 2) * qk_dim
    else:
        output_token = token
        output_head = logical_head
        factor_offset = 0

    factor_ptrs = token[:, None] * factor_stride_t + factor_offset + offs_d[None, :]

    # ---- every load, issued before any math or store ----
    f1 = tl.load(factor1 + factor_ptrs, mask=qk_mask, other=0.0).to(tl.float32)
    f2 = tl.load(factor2 + factor_ptrs, mask=qk_mask, other=0.0)
    scale = tl.load(grad_scale_ptr)
    if USE_SSMAX:
        log_n = tl.load(log_n_ptr + token, mask=token_mask, other=0.0).to(tl.float32)
        s_h = tl.load(ssmax_s_ptr + logical_head).to(tl.float32)
    x0 = tl.load(qk + token[:, None] * stride_qkt + logical_head * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    grad0 = tl.load(grad_q + output_token[:, None] * stride_grad_q_t + output_head * stride_grad_q_h + offs_d[None, :],
                    mask=qk_mask, other=0.0)
    x1 = tl.load(qk + token[:, None] * stride_qkt + (logical_head + num_heads) * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    grad1 = tl.load(grad_k + output_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
                    mask=qk_mask, other=0.0)
    if KEY_OFFSET:
        next_token = tl.minimum(token + 1, tokens - 1)
        grad_next_raw = tl.load(
            grad_k + next_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
            mask=qk_mask & (token[:, None] < tokens - 1), other=0.0,
        )
    offs_v = tl.arange(0, BLOCK_V)
    v_mask = token_mask[:, None] & (offs_v[None, :] < v_dim)
    grad_v_raw = tl.load(grad_v + token[:, None] * stride_grad_v_t + logical_head * stride_grad_v_h + offs_v[None, :],
                         mask=v_mask, other=0.0)

    f2_flip = _flip_adjacent_pairs(f2, BLOCK_T, BLOCK_QK).to(tl.float32)

    for qk_kind in tl.static_range(2):
        input_head = logical_head + qk_kind * num_heads
        if qk_kind == 0:
            x = x0.to(tl.float32)
            grad = grad0
        else:
            x = x1.to(tl.float32)
            grad = grad1
        grad_flip = _flip_adjacent_pairs(grad, BLOCK_T, BLOCK_QK)
        grad = grad.to(tl.float32)
        grad_flip = grad_flip.to(tl.float32)

        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / qk_dim + 1.1920928955078125e-7)
        normalized = x * rstd[:, None]
        grad_normalized = f1 * grad + f2_flip * grad_flip
        if KEY_OFFSET and qk_kind == 1:
            grad_next = grad_next_raw.to(tl.float32)
            stationary_grad = tl.where(token[:, None] == 0, grad + grad_next, grad_next)
            grad_normalized = tl.where(offs_d[None, :] >= rotary_dim, stationary_grad, grad_normalized)
        if USE_SSMAX and qk_kind == 0:
            # Exact algebraic identity: sum_d(grad * y_unscaled) == sum_d(grad_normalized * normalized).
            dot_unscaled = tl.sum(grad_normalized * normalized, axis=1)
            correction = dot_unscaled / qk_dim
            raw_tau = 1.0 + s_h * log_n
            tau = tl.maximum(0.25, raw_tau)
            d_tau = tl.where(token_mask & (raw_tau > 0.25), dot_unscaled, 0.0)
            tl.store(grad_ssmax_s_ptr + logical_head * num_blocks + pid_t, tl.sum(d_tau * log_n, axis=0))
            dx = (rstd * tau)[:, None] * (grad_normalized - normalized * correction[:, None])
        else:
            correction = tl.sum(grad_normalized * normalized, axis=1) / qk_dim
            dx = rstd[:, None] * (grad_normalized - normalized * correction[:, None])
        # Round to bf16 first: the aten chain materialized the QK gradient in bf16 before the fp8 cast.
        q = (dx.to(tl.bfloat16).to(tl.float32) / scale).to(tl.float8e4nv)
        feature = input_head * qk_dim + offs_d
        tl.store(grad_row + token[:, None] * qkv_dim + feature[None, :], q, mask=qk_mask)
        tl.store(grad_transposed + feature[:, None] * tokens + token[None, :], tl.trans(q),
                 mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])

    grad_v_value = grad_v_raw.to(tl.float32)
    qv = (grad_v_value / scale).to(tl.float8e4nv)
    v_feature = 2 * num_heads * qk_dim + logical_head * v_dim + offs_v
    tl.store(grad_row + token[:, None] * qkv_dim + v_feature[None, :], qv, mask=v_mask)
    tl.store(grad_transposed + v_feature[:, None] * tokens + token[None, :], tl.trans(qv),
             mask=(offs_v[:, None] < v_dim) & token_mask[None, :])


@triton.jit
def _qkv_norm_rope_pack_fp8_backward_wide_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2,
    grad_row, grad_transposed, grad_scale_ptr,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr,
    num_blocks: tl.constexpr,
    num_heads: tl.constexpr,
    qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    v_dim: tl.constexpr,
    qkv_dim: tl.constexpr,
    stride_qkt: tl.constexpr,
    stride_qkh: tl.constexpr,
    factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr,
    stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr,
    stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr,
    stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    USE_SSMAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Sequential Q -> K -> V backward for wide (qk_dim=128) heads: cuts live registers in half so
    4 warps hit higher occupancy without local-memory spills (bit-identical fp8 outputs)."""
    logical_head = tl.program_id(0)
    pid_t = tl.program_id(1)
    token = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_QK)
    token_mask = token < tokens
    qk_mask = token_mask[:, None] & (offs_d[None, :] < qk_dim)

    if PAIRED:
        output_token = 2 * token + logical_head // (num_heads // 2)
        output_head = logical_head % (num_heads // 2)
        factor_offset = (logical_head % 2) * qk_dim
    else:
        output_token = token
        output_head = logical_head
        factor_offset = 0

    factor_ptrs = token[:, None] * factor_stride_t + factor_offset + offs_d[None, :]
    f1 = tl.load(factor1 + factor_ptrs, mask=qk_mask, other=0.0).to(tl.float32)
    f2_flip = _flip_adjacent_pairs(
        tl.load(factor2 + factor_ptrs, mask=qk_mask, other=0.0), BLOCK_T, BLOCK_QK
    ).to(tl.float32)
    scale = tl.load(grad_scale_ptr)

    # --- Q ---
    x0 = tl.load(qk + token[:, None] * stride_qkt + logical_head * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0).to(tl.float32)
    g0 = tl.load(grad_q + output_token[:, None] * stride_grad_q_t + output_head * stride_grad_q_h + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    g0_flip = _flip_adjacent_pairs(g0, BLOCK_T, BLOCK_QK).to(tl.float32)
    g0_f = g0.to(tl.float32)
    rstd0 = tl.rsqrt(tl.sum(x0 * x0, axis=1) / qk_dim + 1.1920928955078125e-7)
    norm0 = x0 * rstd0[:, None]
    gn0 = f1 * g0_f + f2_flip * g0_flip
    if USE_SSMAX:
        log_n = tl.load(log_n_ptr + token, mask=token_mask, other=0.0).to(tl.float32)
        s_h = tl.load(ssmax_s_ptr + logical_head).to(tl.float32)
        dot_unscaled = tl.sum(gn0 * norm0, axis=1)
        corr0 = dot_unscaled / qk_dim
        raw_tau = 1.0 + s_h * log_n
        tau = tl.maximum(0.25, raw_tau)
        d_tau = tl.where(token_mask & (raw_tau > 0.25), dot_unscaled, 0.0)
        tl.store(grad_ssmax_s_ptr + logical_head * num_blocks + pid_t, tl.sum(d_tau * log_n, axis=0))
        dx0 = (rstd0 * tau)[:, None] * (gn0 - norm0 * corr0[:, None])
    else:
        corr0 = tl.sum(gn0 * norm0, axis=1) / qk_dim
        dx0 = rstd0[:, None] * (gn0 - norm0 * corr0[:, None])
    q0 = (dx0.to(tl.bfloat16).to(tl.float32) / scale).to(tl.float8e4nv)
    feat0 = logical_head * qk_dim + offs_d
    tl.store(grad_row + token[:, None] * qkv_dim + feat0[None, :], q0, mask=qk_mask)
    tl.store(grad_transposed + feat0[:, None] * tokens + token[None, :], tl.trans(q0),
             mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])

    # --- K ---
    x1 = tl.load(qk + token[:, None] * stride_qkt + (logical_head + num_heads) * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0).to(tl.float32)
    g1 = tl.load(grad_k + output_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    g1_flip = _flip_adjacent_pairs(g1, BLOCK_T, BLOCK_QK).to(tl.float32)
    g1_f = g1.to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(x1 * x1, axis=1) / qk_dim + 1.1920928955078125e-7)
    norm1 = x1 * rstd1[:, None]
    gn1 = f1 * g1_f + f2_flip * g1_flip
    if KEY_OFFSET:
        next_tok = tl.minimum(token + 1, tokens - 1)
        g_next = tl.load(
            grad_k + next_tok[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
            mask=qk_mask & (token[:, None] < tokens - 1), other=0.0,
        ).to(tl.float32)
        stat_g = tl.where(token[:, None] == 0, g1_f + g_next, g_next)
        gn1 = tl.where(offs_d[None, :] >= rotary_dim, stat_g, gn1)
    corr1 = tl.sum(gn1 * norm1, axis=1) / qk_dim
    dx1 = rstd1[:, None] * (gn1 - norm1 * corr1[:, None])
    q1 = (dx1.to(tl.bfloat16).to(tl.float32) / scale).to(tl.float8e4nv)
    feat1 = (logical_head + num_heads) * qk_dim + offs_d
    tl.store(grad_row + token[:, None] * qkv_dim + feat1[None, :], q1, mask=qk_mask)
    tl.store(grad_transposed + feat1[:, None] * tokens + token[None, :], tl.trans(q1),
             mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])

    # --- V ---
    offs_v = tl.arange(0, BLOCK_V)
    v_mask = token_mask[:, None] & (offs_v[None, :] < v_dim)
    gv = tl.load(grad_v + token[:, None] * stride_grad_v_t + logical_head * stride_grad_v_h + offs_v[None, :],
                 mask=v_mask, other=0.0).to(tl.float32)
    qv = (gv / scale).to(tl.float8e4nv)
    v_feat = 2 * num_heads * qk_dim + logical_head * v_dim + offs_v
    tl.store(grad_row + token[:, None] * qkv_dim + v_feat[None, :], qv, mask=v_mask)
    tl.store(grad_transposed + v_feat[:, None] * tokens + token[None, :], tl.trans(qv),
             mask=(offs_v[:, None] < v_dim) & token_mask[None, :])


def _check_bwd_factors(factor1, factor2):
    """What the backward kernel covers: the pair swap is a 16-bit permutation of a contiguous-in-d factor row."""
    ok = (factor1.stride(1) == 1 and factor2.stride(1) == 1
          and factor1.dtype == factor2.dtype and factor2.element_size() == 2)
    assert ok, "the QKV backward kernel needs 16-bit factor tables that are contiguous along the head dim"


from track_1_short.perf.kernels.selected_lt import selected_mm

def _scaled_mm_bf16(a, b, scale_a, scale_b, fast_accum):
    """The one per-tensor-scaled fp8 GEMM spelling PackedFP8QKV uses, forward and backward."""
    return selected_mm(a, b, out_dtype=torch.bfloat16, scale_a=scale_a, scale_b=scale_b, use_fast_accum=fast_accum)


class PackedFP8QKVFunction(torch.autograd.Function):
    """q, k, v = norm + rotary + optional SSMax of x @ (sa_lambda * [Wq; Wk; Wv]).T, as one fp8 GEMM off the cached packed weight.

    The activation arrives already quantized (`x_f8`, `x_f8_t`): layers that read the same attention
    input quantize it once and share it (see GPT.forward). `x` itself only receives the gradient.
    """
    @staticmethod
    def forward(ctx, x, qk_weight, v_weight, weight_f8, weight_f8_t, weight_scale, qkv_scale,
                x_scale, grad_scale, factor1, factor2, num_heads, paired, key_offset, rotary_dim, x_f8, x_f8_t,
                log_n=None, ssmax_s=None):
        assert (log_n is None) == (ssmax_s is None), "log_n and ssmax_s must be passed together"
        qk_dim = qk_weight.shape[0] // (2 * num_heads)
        v_dim = v_weight.shape[0] // num_heads
        qk_features = 2 * num_heads * qk_dim
        scaled_weight_scale = weight_scale * qkv_scale
        if paired:
            # A packed QKV result leaves V a strided suffix of every token row, which paired attention
            # would have to materialize to merge the token and head axes. Two column-sliced GEMMs read
            # x once more but make V dense at birth.
            qk_flat = _scaled_mm_bf16(x_f8, weight_f8[:qk_features].T, x_scale, scaled_weight_scale, True)
            v_flat = _scaled_mm_bf16(x_f8, weight_f8[qk_features:].T, x_scale, scaled_weight_scale, True)
        else:
            qkv = _scaled_mm_bf16(x_f8, weight_f8.T, x_scale, scaled_weight_scale, True)
            qk_flat, v_flat = qkv[:, :qk_features], qkv[:, qk_features:]
        qk = qk_flat.view(-1, 2 * num_heads, qk_dim)
        v = v_flat.view(-1, num_heads, v_dim)
        q, k = qk_norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, log_n, ssmax_s)
        ctx.save_for_backward(qk_weight, v_weight, x_f8_t, weight_f8_t, scaled_weight_scale,
                              qkv_scale, x_scale, grad_scale, qk, factor1, factor2, log_n, ssmax_s)
        ctx.input_shape = x.shape
        ctx.num_heads, ctx.v_dim = num_heads, v_dim
        ctx.paired, ctx.key_offset, ctx.rotary_dim = paired, key_offset, rotary_dim
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        (qk_weight, v_weight, x_f8_t, weight_f8_t, scaled_weight_scale, qkv_scale,
         x_scale, grad_scale, qk, factor1, factor2, log_n, ssmax_s) = ctx.saved_tensors
        num_heads, v_dim = ctx.num_heads, ctx.v_dim
        grad_v = grad_v.reshape(-1, num_heads, v_dim)
        tokens, heads2, qk_dim = qk.shape
        qkv_dim = 2 * num_heads * qk_dim + num_heads * v_dim
        assert heads2 == 2 * num_heads and grad_v.shape == (tokens, num_heads, v_dim)
        assert not (ctx.paired and ctx.key_offset)
        grad_f8 = torch.empty((tokens, qkv_dim), device=qk.device, dtype=torch.float8_e4m3fn)
        grad_f8_t = torch.empty((qkv_dim, tokens), device=qk.device, dtype=torch.float8_e4m3fn)
        # Feature rows run BLOCK_T bytes; 32 keeps every transposed store on a full 32 B sector.
        block_t = 32
        use_ssmax = log_n is not None and ssmax_s is not None
        num_blocks = triton.cdiv(tokens, block_t)
        grad_ssmax_s_buf = (
            torch.empty((num_heads, num_blocks), device=qk.device, dtype=torch.float32)
            if use_ssmax else torch.empty((1,), device=qk.device, dtype=torch.float32)
        )
        _check_bwd_factors(factor1, factor2)
        bwd_kernel = (_qkv_norm_rope_pack_fp8_backward_wide_kernel if qk_dim > 64
                      else _qkv_norm_rope_pack_fp8_backward_kernel)
        bwd_kernel[(num_heads, num_blocks)](
            grad_q, grad_k, grad_v, qk, factor1, factor2, grad_f8, grad_f8_t, grad_scale,
            log_n if use_ssmax else qk, ssmax_s if use_ssmax else qk, grad_ssmax_s_buf,
            tokens=tokens, num_blocks=num_blocks, num_heads=num_heads, qk_dim=qk_dim, rotary_dim=ctx.rotary_dim,
            v_dim=v_dim, qkv_dim=qkv_dim,
            stride_qkt=qk.stride(0), stride_qkh=qk.stride(1), factor_stride_t=factor1.stride(0),
            stride_grad_q_t=grad_q.stride(0), stride_grad_q_h=grad_q.stride(1),
            stride_grad_k_t=grad_k.stride(0), stride_grad_k_h=grad_k.stride(1),
            stride_grad_v_t=grad_v.stride(0), stride_grad_v_h=grad_v.stride(1),
            PAIRED=ctx.paired, KEY_OFFSET=ctx.key_offset, USE_SSMAX=use_ssmax, BLOCK_T=block_t,
            BLOCK_QK=triton.next_power_of_2(qk_dim), BLOCK_V=triton.next_power_of_2(v_dim),
            num_warps=4,
        )
        grad_ssmax_s = grad_ssmax_s_buf.sum(dim=1).to(ssmax_s.dtype) if use_ssmax else None
        grad_weight = _scaled_mm_bf16(grad_f8_t, x_f8_t.T, grad_scale, x_scale, False)
        grad_input = _scaled_mm_bf16(grad_f8, weight_f8_t.T, grad_scale, scaled_weight_scale, False)
        # .to(qkv_scale.dtype): qkv_scale is an fp32 scalar while the weights are bf16, and autograd
        # checks the outgoing gradient's dtype.
        grad_qkv_scale = (grad_weight * torch.cat((qk_weight, v_weight))).sum().to(qkv_scale.dtype)
        grad_qk_weight, grad_v_weight = grad_weight.split((2 * num_heads * qk_dim, num_heads * v_dim))
        # One slot per forward argument; only x, the two weights, qkv_scale, and optional ssmax_s carry gradients.
        return (grad_input.view(ctx.input_shape), grad_qk_weight * qkv_scale, grad_v_weight * qkv_scale,
                None, None, None, grad_qkv_scale, None, None, None, None, None, None, None, None, None, None,
                None, grad_ssmax_s)


PackedFP8QKV = PackedFP8QKVFunction.apply

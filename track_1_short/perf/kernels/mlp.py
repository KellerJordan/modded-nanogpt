"""The fused MLP, relu(x @ W1.T)^2 @ W2.T, with every GEMM in FP8 during training.

What it replaces: a bf16 up-projection kernel, a bf16 `post @ W2`, and four bf16 backward GEMMs.
Why it is faster: each GEMM runs on fp8 operands, and every fp8 operand a later GEMM needs -- in
both the row-major and the transposed layout `torch._scaled_mm` wants -- is written by the kernel
epilogue that already holds the tile in registers, never by a separate quantize/transpose pass
(a standalone transpose pass, even a bandwidth-optimal one, measured +10.7 s per run).
Invariants: `use_fast_accum=False` on every gradient GEMM (NaN otherwise), and an explicit clamp
before every fp8 cast (e4m3fn overflow is NaN, not inf).

Scales, all per-tensor fp32 (the caller in model/gpt.py owns and refreshes them):
  x      static 2^-4 (post-RMS-norm rows have max|x| <= sqrt(768) < 448 * 2^-4)
  W1, W2 per bank slot, from the weights (exact for the first calls, then one step delayed)
  post   delayed: the forward epilogue atomic-maxes this step's amax, read next step
  grad   static 2^-6 (e5m2) for the incoming gradient
  dpre   delayed, like post, from the backward epilogue

The two fp8 training rows (forward with the relu^2 / e4m3 epilogue, backward emitting dpre) run on the Gluon
G3 kernels of mlp_g3.py once prime_stage_cache() has verified, bit for bit, that they reproduce this Triton
kernel; the Triton kernel below stays the reference, the bf16 (validation) path and the fallback.

Provenance: bf16 kernel by @andrewbriand, @jrauvola; full-fp8 MLP from record #360 (ANVIL2).
"""
import os

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources
from triton.tools.tensor_descriptor import TensorDescriptor

from track_1_short.exact_levers import B3_OPT
from track_1_short.perf.kernels import mlp_g3 as _g3
from track_1_short.perf.kernels.transpose import transpose_copy

# Weight scales lag a step (see quantize_mlp_weights_dual), so they keep 12% headroom.
WEIGHT_SCALE_HEADROOM = 1.12

# -----------------------------------------------------------------------------
# The GEMM kernel. Forward: pre = x @ W1.T, post = relu(pre)^2. Backward (fp8 only, training):
# dpre = 2 * (g @ W2) * relu(pre), with relu(pre) = sqrt(post) rebuilt from the e4m3 post, emitted as
# e5m2 in both layouts (fp8 dx and dW1) with its amax recorded for the next step's scale.
# The constexpr flags select the forward epilogue and are dead-code-eliminated when off. Each
# transposed store is a register-tile tl.trans, so it costs writes only.
#   STORE_PRE, STORE_POST_BF  bf16 pre / post (the bf16 forward: validation)
#   EMIT_F8, EMIT_T           e4m3 post, row-major and transposed (fp8 down projection and dW2)

@triton.jit
def linear_relu_square_kernel(a_desc, b_desc, c_desc, aux_desc,
                              dequant_scale_ptr,
                              M, N, K,
                              aux_f8_desc, post_scale_ptr, post_amax_ptr, aux_t_desc,
                              c_f8_desc, c_t_desc, dpre_scale_ptr, dpre_amax_ptr, aux_w_desc,
                              BLOCK_SIZE_M: tl.constexpr,
                              BLOCK_SIZE_N: tl.constexpr,
                              BLOCK_SIZE_K: tl.constexpr,
                              NUM_SMS: tl.constexpr,
                              FORWARD: tl.constexpr,
                              USE_FP8: tl.constexpr,
                              EMIT_F8: tl.constexpr, EMIT_T: tl.constexpr, STORE_PRE: tl.constexpr,
                              STORE_POST_BF: tl.constexpr,
                              ):
    dtype = tl.bfloat16
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    # Epilogue scalars load once per CTA, above the tile loop: no store target ever aliases them.
    if USE_FP8:
        dequant_scale = tl.load(dequant_scale_ptr)
    else:
        dequant_scale = 1.0
    if EMIT_F8:
        inv_post_scale = 1.0 / tl.load(post_scale_ptr)
    else:
        inv_post_scale = 1.0
    if FORWARD:
        post_scale = 1.0
        inv_dpre_scale = 1.0
    else:
        post_scale = tl.load(post_scale_ptr)
        inv_dpre_scale = 1.0 / tl.load(dpre_scale_ptr)

    run_amax = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m = tile_id // num_pid_n
        pid_n = tile_id % num_pid_n
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            accumulator = tl.dot(a, b.T, accumulator)

        if USE_FP8:
            accumulator *= dequant_scale

        acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
        acc = tl.permute(acc, (0, 2, 1))
        acc0, acc1 = tl.split(acc)

        if FORWARD:
            c0 = acc0.to(dtype)                      # pre (bf16-rounded)
            if STORE_PRE:
                c_desc.store([offs_am, offs_bn], c0)
            c0_post = tl.maximum(c0, 0)
            c0_post = c0_post * c0_post
            if STORE_POST_BF:
                aux_desc.store([offs_am, offs_bn], c0_post)
            if EMIT_F8:
                q0 = tl.minimum(c0_post.to(tl.float32) * inv_post_scale, 448.0).to(tl.float8e4nv)
                aux_f8_desc.store([offs_am, offs_bn], q0)
                if EMIT_T:
                    aux_t_desc.store([offs_bn, offs_am], tl.trans(q0))
            c1 = acc1.to(dtype)
            if STORE_PRE:
                c_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], c1)
            c1_post = tl.maximum(c1, 0)
            c1_post = c1_post * c1_post
            if STORE_POST_BF:
                aux_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], c1_post)
            if EMIT_F8:
                q1 = tl.minimum(c1_post.to(tl.float32) * inv_post_scale, 448.0).to(tl.float8e4nv)
                aux_f8_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], q1)
                if EMIT_T:
                    aux_t_desc.store([offs_bn + BLOCK_SIZE_N // 2, offs_am], tl.trans(q1))
                run_amax = tl.maximum(run_amax, tl.max(tl.maximum(c0_post.to(tl.float32), c1_post.to(tl.float32)), axis=1))
        else:
            # aux is the e4m3 post: one [BM, BN] TMA box, re-split exactly like the accumulator.
            aux_tile = aux_w_desc.load([offs_am, offs_bn])
            aux_tile = tl.reshape(aux_tile, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
            aux_tile = tl.permute(aux_tile, (0, 2, 1))
            a0_raw, a1_raw = tl.split(aux_tile)
            c0 = (2.0 * acc0 * tl.sqrt(a0_raw.to(tl.float32) * post_scale)).to(dtype)
            c1 = (2.0 * acc1 * tl.sqrt(a1_raw.to(tl.float32) * post_scale)).to(dtype)
            c0f = c0.to(tl.float32)
            c1f = c1.to(tl.float32)
            q0 = tl.maximum(tl.minimum(c0f * inv_dpre_scale, 57344.0), -57344.0).to(tl.float8e5)
            q1 = tl.maximum(tl.minimum(c1f * inv_dpre_scale, 57344.0), -57344.0).to(tl.float8e5)
            c_f8_desc.store([offs_am, offs_bn], q0)
            c_f8_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], q1)
            c_t_desc.store([offs_bn, offs_am], tl.trans(q0))
            c_t_desc.store([offs_bn + BLOCK_SIZE_N // 2, offs_am], tl.trans(q1))
            run_amax = tl.maximum(run_amax, tl.max(tl.maximum(tl.abs(c0f), tl.abs(c1f)), axis=1))

    if FORWARD:
        if EMIT_F8:
            tl.atomic_max(post_amax_ptr, tl.max(run_amax, axis=0))
    else:
        tl.atomic_max(dpre_amax_ptr, tl.max(run_amax, axis=0))


# -----------------------------------------------------------------------------
# Activation quantize for the MLP input and the incoming gradient. The cost is passes over the
# [T, 768] residual stream, not arithmetic: the row-major half is plain ATen, which inductor fuses
# into the producer's epilogue; the transposed half is one coalesced fp8 -> fp8 pass.

@torch.library.custom_op("nanogpt::glue_fp8_t", mutates_args=())
def glue_fp8_t_op(src: torch.Tensor) -> torch.Tensor:
    """dst [N, M] = src [M, N].T for a row-major 1-byte tensor. A custom op so inductor keeps it one
    coalesced tiled pass instead of a strided pointwise copy; byte-exact."""
    assert src.ndim == 2 and src.stride(1) == 1 and src.element_size() == 1
    dst = torch.empty((src.shape[1], src.shape[0]), device=src.device, dtype=src.dtype)
    transpose_copy(src.view(torch.uint8), dst.view(torch.uint8))
    return dst

@glue_fp8_t_op.register_fake
def _(src):
    return src.new_empty((src.shape[1], src.shape[0]), dtype=src.dtype)

def quantize_dual_layout_fused(src: torch.Tensor, scale: torch.Tensor, fmt: torch.dtype):
    """(row [M, N], transposed [N, M]) fp8 copies of src / scale, saturated to fmt's range.

    Inductor fuses the row-major half into src's producer and rounds that kernel's fp32
    registers, not the stored bf16: one rounding instead of two, so never bit-identical to a
    standalone quantize, but never farther from the exact value."""
    assert src.ndim == 2
    lim = 448.0 if fmt == torch.float8_e4m3fn else 57344.0
    row = torch.clamp(src.to(torch.float32) * (1.0 / scale), -lim, lim).to(fmt)
    return row, torch.ops.nanogpt.glue_fp8_t(row)


# -----------------------------------------------------------------------------
# Weight caches: one read of a [L, H, D] bank writes both e4m3 layouts and each tile's amax.

@triton.jit
def _quantize_weights_dual_kernel(w_ptr, row_ptr, col_ptr, scale_ptr, partial_amax_ptr, w_stride_l, w_stride_h,
                                  w_stride_d, H: tl.constexpr, D: tl.constexpr, num_tiles_d: tl.constexpr,
                                  num_tiles: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
                                  WRITE_COL: tl.constexpr):
    layer = tl.program_id(0)
    tile = tl.program_id(1)
    tile_h = tile // num_tiles_d
    tile_d = tile % num_tiles_d
    offs_h = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tile_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_h[:, None] < H) & (offs_d[None, :] < D)
    v = tl.load(w_ptr + layer * w_stride_l + offs_h[:, None] * w_stride_h + offs_d[None, :] * w_stride_d, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale_ptr + layer)
    q = tl.maximum(tl.minimum(v / s, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(row_ptr + layer * H * D + offs_h[:, None] * D + offs_d[None, :], q, mask=mask)
    if WRITE_COL:
        mask_t = (offs_d[:, None] < D) & (offs_h[None, :] < H)
        tl.store(col_ptr + layer * H * D + offs_d[:, None] * H + offs_h[None, :], tl.trans(q), mask=mask_t)
    tl.store(partial_amax_ptr + layer * num_tiles + tile, tl.max(tl.max(tl.abs(v), axis=1), axis=0))

@triton.jit
def _reduce_weight_scales_kernel(partial_amax_ptr, scales_ptr, num_tiles: tl.constexpr,
                                 SCALE_MUL: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(partial_amax_ptr + layer * num_tiles + offs, mask=offs < num_tiles, other=0.0)
    tl.store(scales_ptr + layer, tl.maximum(tl.max(vals, axis=0) * SCALE_MUL, 1e-12))

def quantize_weights_dual_ntiles(H: int, D: int) -> int:
    """Partial-amax slots per layer: one per tile of _quantize_weights_dual_kernel's grid."""
    block = 128 if B3_OPT else 64
    return triton.cdiv(H, block) * triton.cdiv(D, block)

def quantize_mlp_weights_dual(bank: torch.Tensor, scales: torch.Tensor, partial_amax: torch.Tensor,
                              row: torch.Tensor, col_t: torch.Tensor, update_scales: bool,
                              write_col: bool = True):
    """Quantize a weight bank [L, H, D] (bf16) into both fp8 caches from one read.

    `row` is [L, H, D] e4m3 contiguous; `col_t` is [L, D, H] contiguous, i.e. the transpose(1, 2)
    view of a column-major [L, H, D] cache. With update_scales, `scales` [L] are first refreshed
    from the previous call's per-tile amaxes: the scale lags a step, which takes the reduction off
    the critical path and is loss-neutral because the weights move <<1% per step.
    With write_col=False, skips the transposed store when the caller rebuilds columns after an all-gather."""
    L, H, D = bank.shape
    BLOCK_H = BLOCK_D = 128 if B3_OPT else 64
    num_tiles_d = triton.cdiv(D, BLOCK_D)
    num_tiles = triton.cdiv(H, BLOCK_H) * num_tiles_d
    assert partial_amax.shape == (L, num_tiles)
    if update_scales:
        if B3_OPT:
            _reduce_weight_scales_kernel[(L,)](
                partial_amax, scales, num_tiles=num_tiles,
                SCALE_MUL=WEIGHT_SCALE_HEADROOM / 448.0,
                BLOCK=triton.next_power_of_2(num_tiles), num_warps=1,
            )
        else:
            torch.clamp(partial_amax.amax(dim=1) * (WEIGHT_SCALE_HEADROOM / 448.0), min=1e-12, out=scales)
    _quantize_weights_dual_kernel[(L, num_tiles)](
        bank, row, col_t, scales, partial_amax, bank.stride(0), bank.stride(1), bank.stride(2), H=H, D=D,
        num_tiles_d=num_tiles_d, num_tiles=num_tiles, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
        WRITE_COL=write_col, num_warps=8 if B3_OPT else 4, num_stages=2)


# -----------------------------------------------------------------------------
# Launcher.
#
# num_stages per kernel variant. Emit variants start at 3 stages and step down if one exceeds
# H100 shared memory. This is the one module-level mutable in the package, and it has to be:
# linear_relu_square runs inside torch.compile's autograd-Function subgraph, which rejects any
# Python-state mutation and cannot retry a failed launch. So the dict is read-only under compile
# and written only by eager calls, i.e. by prime_stage_cache() before compiling.
_lrs_stage_cache = {}

def linear_relu_square(a, b, aux=None, a_f8=None, b_f8=None, dequant_scale_ptr=None,
                       emit_f8=False, post_scale=None, post_amax=None,
                       emit_t=False, store_pre=True, store_post_bf=True,
                       dpre_scale=None, dpre_amax=None):
    """Forward (aux is None) returns (pre, post, post_f8, post_t), None where not requested. Backward
    (aux = the e4m3 post; fp8 operands only) returns (dpre_f8, dpre_t), the e5m2 dpre in both layouts."""
    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype
    use_fp8 = b_f8 is not None
    FORWARD = aux is None
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    # G3 path (Gluon) for the two fp8 training rows. Every condition is trace-time, and _g3_ok was decided ONCE (eagerly)
    # by prime_stage_cache, so here it is read-only. Everything else goes through the Triton kernel below.
    if FORWARD and use_fp8 and emit_f8 and emit_t and not store_pre and not store_post_bf \
            and _g3._g3_eligible(True, a_f8, b_f8, None, dequant_scale_ptr, post_scale, post_amax):
        post_f8, post_t = torch.ops.nanogpt.lrs_g3_fwd(a_f8, b_f8, dequant_scale_ptr, post_scale, post_amax)
        return None, None, post_f8, post_t
    if (not FORWARD) and use_fp8 and dpre_scale is not None \
            and _g3._g3_eligible(False, a_f8, b_f8, aux, dequant_scale_ptr, post_scale, dpre_amax):
        dpre_f8, dpre_t = torch.ops.nanogpt.lrs_g3_bwd(a_f8, b_f8, aux, dequant_scale_ptr, post_scale, dpre_scale,
                                                       dpre_amax)
        return dpre_f8, dpre_t
    # One tile shape for both passes: the backward measured 0.3824 ms at 128x256, 0.4102 ms transposed.
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 256
    BLOCK_SIZE_K = 128 if use_fp8 else 64
    num_warps = 8
    # The transposed post only exists for the fp8 dW2, when the bf16 post is dead.
    assert emit_f8 or not emit_t
    assert not (emit_t and store_post_bf)
    if not FORWARD:
        assert use_fp8 and aux.dtype == torch.float8_e4m3fn
        assert post_scale is not None and dpre_scale is not None and dpre_amax is not None
    e4m3, e5m2 = torch.float8_e4m3fn, torch.float8_e5m2
    c, aux_out, aux_f8, aux_t, c_f8, c_t = [
        torch.empty((rows, cols), device=a.device, dtype=dt) if wanted else None
        for wanted, rows, cols, dt in (
            (FORWARD and store_pre,     M, N, dtype),   # c       bf16 pre
            (FORWARD and store_post_bf, M, N, dtype),   # aux     bf16 post
            (FORWARD and emit_f8,       M, N, e4m3),    # aux_f8  e4m3 post, row
            (FORWARD and emit_t,        N, M, e4m3),    # aux_t   e4m3 post, .T
            (not FORWARD,               M, N, e5m2),    # c_f8    e5m2 dpre, row
            (not FORWARD,               N, M, e5m2))]   # c_t     e5m2 dpre, .T
    if not FORWARD:
        aux_out = aux
    # A disabled epilogue still needs a descriptor: point it at a small dummy tile rather than at a
    # live output buffer, and the wide [BM, BN] box exists exactly when the backward reads it.
    dummy_tile = torch.empty((BLOCK_SIZE_M, BLOCK_SIZE_N // 2), device=a.device, dtype=dtype) if c is None or aux_out is None else None
    box, t_box = [BLOCK_SIZE_M, BLOCK_SIZE_N // 2], [BLOCK_SIZE_N // 2, BLOCK_SIZE_M]
    a_desc = TensorDescriptor.from_tensor(a_f8 if use_fp8 else a, [BLOCK_SIZE_M, BLOCK_SIZE_K])
    b_desc = TensorDescriptor.from_tensor(b_f8 if use_fp8 else b, [BLOCK_SIZE_N, BLOCK_SIZE_K])
    c_desc = TensorDescriptor.from_tensor(c if c is not None else dummy_tile, box)
    aux_desc = TensorDescriptor.from_tensor(aux_out if aux_out is not None else dummy_tile, box)
    aux_f8_desc = TensorDescriptor.from_tensor(aux_f8, box) if aux_f8 is not None else aux_desc
    aux_t_desc = TensorDescriptor.from_tensor(aux_t, t_box) if aux_t is not None else aux_desc
    c_f8_desc = TensorDescriptor.from_tensor(c_f8, box) if c_f8 is not None else c_desc
    c_t_desc = TensorDescriptor.from_tensor(c_t, t_box) if c_t is not None else c_desc
    aux_w_desc = aux_desc if FORWARD else TensorDescriptor.from_tensor(aux_out, [BLOCK_SIZE_M, BLOCK_SIZE_N])
    # The Triton signature wants a pointer even where the kernel never loads it, so an unused scalar
    # arg gets a per-call scratch element (never a cached global: see _lrs_stage_cache).
    assert use_fp8 == (dequant_scale_ptr is not None)
    assert post_scale is not None or not (FORWARD and emit_f8)
    unused_ptr = torch.empty(1, dtype=torch.float32, device=a.device)
    dequant_scale_ptr, post_scale, post_amax, dpre_scale, dpre_amax = [
        unused_ptr if p is None else p
        for p in (dequant_scale_ptr, post_scale, post_amax, dpre_scale, dpre_amax)]

    key = (FORWARD, use_fp8, emit_f8, emit_t, store_pre, store_post_bf,
           BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_warps)
    num_stages = _lrs_stage_cache.get(key, 4 if (FORWARD and not (emit_f8 or emit_t)) else 3)
    grid = (min(NUM_SMS, triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N)), )

    def launch(stages):
        linear_relu_square_kernel[grid](
            a_desc, b_desc, c_desc, aux_desc, dequant_scale_ptr, M, N, K,
            aux_f8_desc, post_scale, post_amax, aux_t_desc,
            c_f8_desc, c_t_desc, dpre_scale, dpre_amax, aux_w_desc,
            BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K, NUM_SMS=NUM_SMS,
            FORWARD=FORWARD, USE_FP8=use_fp8,
            EMIT_F8=aux_f8 is not None, EMIT_T=aux_t is not None,
            STORE_PRE=FORWARD and store_pre, STORE_POST_BF=FORWARD and store_post_bf,
            num_stages=stages, num_warps=num_warps,
        )

    if torch.compiler.is_compiling():
        launch(num_stages)  # the retry below cannot run under compile: unprimed variants take the default
    else:
        while True:
            try:
                launch(num_stages)
                break
            except OutOfResources:  # this variant overflows shared memory: shorten the pipeline
                if num_stages <= 1:
                    raise
                num_stages -= 1
        _lrs_stage_cache[key] = num_stages
    return (c, aux_out, aux_f8, aux_t) if FORWARD else (c_f8, c_t)

def _g3_compare_with_triton(dev, nsm):
    """Compile the two G3 kernels and compare them BIT FOR BIT with the Triton path on a small but non-degenerate
    problem (forward and backward, row and transposed outputs + amax). True iff everything matches."""
    _g3._G3_NUM_SMS[0] = nsm
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    M, N, K = 256, 512, 768
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    x = (torch.randn(M, K, device=dev, generator=g) * 6).clamp(-448, 448).to(e4)
    w = (torch.randn(N, K, device=dev, generator=g) * 6).clamp(-448, 448).to(e4)
    w2 = (torch.randn(N, K, device=dev, generator=g) * 6).clamp(-448, 448).to(e4)
    gr = (torch.randn(M, K, device=dev, generator=g) * 6).clamp(-57344, 57344).to(e5)
    dq = torch.full((1,), 1.0 / 400.0, device=dev)
    dqb = torch.full((), 1.0 / 400.0, device=dev)
    a_bf, b_bf = torch.zeros(M, K, device=dev, dtype=torch.bfloat16), torch.zeros(N, K, device=dev, dtype=torch.bfloat16)
    ps0 = torch.ones((), device=dev)
    amax_t = torch.zeros(1, device=dev)
    _g3._g3_ok[0] = False                   # so that linear_relu_square takes the pure Triton path below
    linear_relu_square(a_bf, b_bf, a_f8=x, b_f8=w, emit_f8=True, emit_t=True, dequant_scale_ptr=dq, post_scale=ps0,
                       post_amax=amax_t, store_pre=False, store_post_bf=False)
    ps = (amax_t[0] * 1.03 / 448.0).clone().reshape(())
    amax_t.zero_()
    _, _, pf_t, pt_t = linear_relu_square(a_bf, b_bf, a_f8=x, b_f8=w, emit_f8=True, emit_t=True,
                                          dequant_scale_ptr=dq, post_scale=ps, post_amax=amax_t, store_pre=False,
                                          store_post_bf=False)
    amax_g = torch.zeros(1, device=dev)
    pf_g, pt_g = torch.ops.nanogpt.lrs_g3_fwd(x, w, dq, ps, amax_g)
    ok = (torch.equal(pf_t.view(torch.uint8), pf_g.view(torch.uint8))
          and torch.equal(pt_t.view(torch.uint8), pt_g.view(torch.uint8)) and torch.equal(amax_t, amax_g))
    dsc0 = torch.full((), 0.015625, device=dev)
    damax_t = torch.zeros(1, device=dev)
    linear_relu_square(gr.to(torch.bfloat16), w2.to(torch.bfloat16), aux=pf_t, a_f8=gr, b_f8=w2, dequant_scale_ptr=dqb,
                       post_scale=ps, dpre_scale=dsc0, dpre_amax=damax_t)
    dsc = (damax_t[0] * 1.25 / 57344.0).clone().reshape(())
    damax_t.zero_()
    df_t, dt_t = linear_relu_square(gr.to(torch.bfloat16), w2.to(torch.bfloat16), aux=pf_t, a_f8=gr, b_f8=w2,
                                    dequant_scale_ptr=dqb, post_scale=ps, dpre_scale=dsc, dpre_amax=damax_t)
    damax_g = torch.zeros(1, device=dev)
    df_g, dt_g = torch.ops.nanogpt.lrs_g3_bwd(gr, w2, pf_t, dqb, ps, dsc, damax_g)
    ok = ok and (torch.equal(df_t.view(torch.uint8), df_g.view(torch.uint8))
                 and torch.equal(dt_t.view(torch.uint8), dt_g.view(torch.uint8)) and torch.equal(damax_t, damax_g))
    torch.cuda.synchronize(dev)
    return bool(ok)


def _g3_prime_base(dev, nsm):
    """Decide _g3_ok: G3 is on only if Gluon imports, the GPU is Hopper, and the compiled G3 kernels reproduce the
    Triton path bit for bit. Eager, once: writes only _G3_NUM_SMS / _g3_ok / G3_FALLBACK_REASON (never under compile).
    Any exception => stay on Triton. Every fallback is printed on rank 0."""
    _g3._g3_ok[0] = False
    reason = None
    if not _g3._HAVE_GLUON:
        reason = f"Gluon is not importable ({_g3._GLUON_IMPORT_ERROR})"
    elif torch.cuda.get_device_capability(dev)[0] != 9:
        reason = "the GPU is not Hopper (sm_90)"
    else:
        try:
            _g3._g3_ok[0] = _g3_compare_with_triton(dev, nsm)
            if not _g3._g3_ok[0]:
                reason = "outputs differ from the Triton kernel"
        except Exception as _e:
            _g3._g3_ok[0] = False
            reason = f"{type(_e).__name__}: {str(_e)[:200]}"
    _g3.G3_FALLBACK_REASON = reason
    if reason is not None and int(os.environ.get("RANK", "0")) == 0:
        print(f"[linear_relu_square] G3 (Gluon) disabled, using the Triton kernel: {reason}", flush=True)


def _g3_prime(dev, nsm):
    """Start-up check of the Gluon path (eager, called by prime_stage_cache): G3 against the Triton kernel, then, if G3
    passed, the ping-pong forward against G3. Sets G3_ACTIVE / G3PP_ACTIVE and the matching *_FALLBACK_REASON."""
    _g3._G3_PP[0] = 0                       # G3 is compared against the Triton kernel on its own
    _g3_prime_base(dev, nsm)
    _g3.G3_ACTIVE = bool(_g3._g3_ok[0])
    if _g3.G3_ACTIVE:
        _g3._g3pp_selfcheck(dev)            # sets _G3_PP[0], G3PP_ACTIVE, G3PP_FALLBACK_REASON
    else:
        _g3.G3PP_ACTIVE, _g3.G3PP_FALLBACK_REASON = False, "G3 is off"


def prime_stage_cache():
    """Resolve num_stages for every linear_relu_square variant training reaches, by launching each
    once on one-tile inputs (shared-memory pressure depends only on the variant, not on M/N/K).
    Call once, before torch.compile traces the model. It also runs the Gluon start-up checks
    (_g3_prime), which set mlp_g3.G3_ACTIVE / G3PP_ACTIVE."""
    dev = torch.device("cuda")
    M, N, K = (128, 256, 128)  # one (BLOCK_M, BLOCK_N) tile, one fp8 K-block
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    zeros = lambda fmt, *shape: torch.zeros(*shape, device=dev, dtype=fmt)
    a, b = zeros(torch.bfloat16, M, K), zeros(torch.bfloat16, N, K)
    a_e4, b_e4 = zeros(torch.float8_e4m3fn, M, K), zeros(torch.float8_e4m3fn, N, K)
    g_f8, aux_e4 = zeros(torch.float8_e5m2, M, K), zeros(torch.float8_e4m3fn, M, N)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    amax = torch.zeros(num_sms, dtype=torch.float32, device=dev)
    # Each row mirrors one caller: the bf16 forward (validation, no backward) and the fp8 forward and
    # backward (training). These are every variant a run reaches.
    for kwargs in ({},                                                    # bf16 forward
                   {"a_f8": a_e4, "b_f8": b_e4, "dequant_scale_ptr": one, "emit_f8": True,
                    "emit_t": True, "post_scale": one, "post_amax": amax,
                    "store_pre": False, "store_post_bf": False},          # fp8 forward
                   {"aux": aux_e4, "a_f8": g_f8, "b_f8": b_e4, "dequant_scale_ptr": one,
                    "post_scale": one, "dpre_scale": one, "dpre_amax": amax}):  # fp8 backward
        linear_relu_square(a, b, **kwargs)
    torch.cuda.synchronize(dev)
    _g3_prime(dev, num_sms)


# -----------------------------------------------------------------------------
# The four fp8 _scaled_mm GEMMs, each its own custom op so it stays opaque to inductor and shows up
# by name in traces. They differ only in which operand is transposed and in use_fast_accum (False
# on every gradient GEMM). Output is bf16 to match the bank grad dtype; fp32 would double the
# reduce_scatter volume.

from track_1_short.perf.kernels.selected_lt import selected_mm

def _f8_mm_op(name, transpose_b, fast_accum):
    def _fn(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor) -> torch.Tensor:
        return selected_mm(a, b.T if transpose_b else b, out_dtype=torch.bfloat16, scale_a=a_scale,
                                scale_b=b_scale, use_fast_accum=fast_accum)
    _fn.__name__ = name + "_op"
    op = torch.library.custom_op("nanogpt::" + name, _fn, mutates_args=())
    op.register_fake(lambda a, b, a_scale, b_scale:
                     a.new_empty((a.shape[0], b.shape[0] if transpose_b else b.shape[1]), dtype=torch.bfloat16))
    return op

dp_f8_op = _f8_mm_op("dp_f8", transpose_b=False, fast_accum=True)     # x3  = post_f8 @ W2_f8 (down projection)
wg2_f8_op = _f8_mm_op("wg2_f8", transpose_b=True, fast_accum=False)   # dW2 = post_t_f8 @ g_t_f8.T
wg1_f8_op = _f8_mm_op("wg1_f8", transpose_b=True, fast_accum=False)   # dW1 = dpre_t_f8 @ x_t_f8.T
dx_f8_op = _f8_mm_op("dx_f8", transpose_b=False, fast_accum=False)    # dx  = dpre_f8 @ w1_f8_col


# EXACT_LEVERS=bankinplace: a weight gradient written straight into matrix `index` of the bank's gradient buffer
# (bank_grad.flatten(0, 1)[index]), the dense twin of moe_mlp.dw_into_bank. wg_f8_into is wg1_f8 / wg2_f8 with out=
# (the same cuBLASLt call); mul_into is the folded dW2's product, one bf16 rounding as before.
@torch.library.custom_op("nanogpt::wg_f8_into", mutates_args={"bank_grad"})
def wg_f8_into(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor, bank_grad: torch.Tensor,
               index: int) -> None:
    from track_1_short.perf.kernels.selected_lt import run
    run(a, b.T, a_scale, b_scale, False, 14, bank_grad.flatten(0, 1)[index])


@wg_f8_into.register_fake
def _(a, b, a_scale, b_scale, bank_grad, index) -> None:
    return None


@torch.library.custom_op("nanogpt::mul_into", mutates_args={"bank_grad"})
def mul_into(src: torch.Tensor, scale: torch.Tensor, bank_grad: torch.Tensor, index: int) -> None:
    torch.mul(src, scale, out=bank_grad.flatten(0, 1)[index])


@mul_into.register_fake
def _(src, scale, bank_grad, index) -> None:
    return None


class FusedLinearReLUSquareFunction(torch.autograd.Function):
    """relu(x @ W1.T)^2 @ W2 as one autograd op. x is the [T, 768] bf16 normed residual; W1/W2 are
    [H, 768] bf16 bank slices. Called with only (x, W1, W2) it runs the bf16 forward (validation, under
    no_grad: it has no backward). Training passes the fp8 caches and scales too (see GPT._mlp_fp8_args),
    all of them:
      W1_f8 / w1_f8_col   W1 in e4m3, row-major and column-major
      W2_f8 / w2_f8_row   W2 in e4m3, column-major and row-major
      x_f8 / x_f8_t       the input in e4m3 and its transpose
      dequant_scale       x_scale * w1_scale;  dq_bwd = w2_scale * g_scale
      post_scale/amax, dpre_scale/amax  the delayed activation scales and their amax slots
      p_fold              the residual post-lambda folded into the down-projection scale (w2_scale
                          and dq_bwd), or None. It rides along only so its gradient can be returned.
      bank_grad, bank_slot  EXACT_LEVERS=bankinplace: the bank's persistent gradient buffer [slots, 2, H, 768] and
                          this MLP's slot. dW1 / dW2 are written into bank_grad[slot, 0] / [slot, 1] and autograd
                          gets None for W1 / W2, so nothing stacks the bank's gradient (moe_mlp.dw_into_bank).
    """
    @staticmethod
    def forward(ctx, x, W1, W2, W1_f8=None, dequant_scale=None, x_f8=None, W2_f8=None, w2_scale=None,
                post_scale=None, post_amax=None, w2_f8_row=None, dq_bwd=None, x_f8_t=None, x_scale=None,
                w1_f8_col=None, w1_scale=None, g_scale=None, dpre_scale=None, dpre_amax=None, p_fold=None,
                bank_grad=None, bank_slot=None):
        x_flat = x.view((-1, x.shape[-1]))
        if W1_f8 is None:  # validation: nothing saved, the backward below is fp8-only
            _, post, _, _ = linear_relu_square(x_flat, W1)
            return (post @ W2).view(x.shape)
        # The fp8 forward emits the e4m3 post in both layouts (the fp8 down projection and dW2) and
        # no bf16 pre or post.
        _, _, post_f8, post_t = linear_relu_square(
            x_flat, W1, a_f8=x_f8.view((-1, x_f8.shape[-1])), b_f8=W1_f8, emit_f8=True, emit_t=True,
            dequant_scale_ptr=dequant_scale, post_scale=post_scale, post_amax=post_amax,
            store_pre=False, store_post_bf=False)
        x3 = torch.ops.nanogpt.dp_f8(post_f8, W2_f8, post_scale, w2_scale)
        # Intermediates go through save_for_backward: stashing them on ctx inside the compiled
        # subgraph pins them past their last use (+3.3 MB). The optional p_fold is trace-time constant.
        ctx.save_for_backward(*((x, W1, W2) + ((p_fold,) if p_fold is not None else ())
                                + ((bank_grad,) if bank_grad is not None else ())))
        # Persistent caches and scales are kept by name.
        ctx.fold_p = p_fold is not None
        ctx.bank_slot = bank_slot if bank_grad is not None else None
        ctx.post_f8, ctx.post_t, ctx.post_scale = post_f8, post_t, post_scale
        ctx.w2_f8_row, ctx.dq_bwd, ctx.x_f8_t, ctx.x_scale = w2_f8_row, dq_bwd, x_f8_t, x_scale
        ctx.w1_f8_col, ctx.w1_scale, ctx.g_scale = w1_f8_col, w1_scale, g_scale
        ctx.dpre_scale, ctx.dpre_amax = dpre_scale, dpre_amax
        return x3.view(x.shape)

    @staticmethod
    def backward(ctx, grad_output):
        # No star-unpack of saved_tensors and no bool-as-index: keeps dynamo happy.
        st = ctx.saved_tensors
        x, W2 = st[0], st[2]
        p_fold = st[3] if ctx.fold_p else None
        slot = ctx.bank_slot   # EXACT_LEVERS=bankinplace: dW1 / dW2 go to bank_grad's matrices 2 * slot, 2 * slot + 1
        bank_grad = st[-1] if slot is not None else None
        g_flat = grad_output.view((-1, grad_output.shape[-1]))

        # 1. Quantize the incoming gradient (one pass, both layouts), then dW2 = post^T @ g.
        g_f8, g_f8_t = quantize_dual_layout_fused(g_flat, ctx.g_scale, fmt=torch.float8_e5m2)
        if slot is not None and not ctx.fold_p:
            torch.ops.nanogpt.wg_f8_into(ctx.post_t, g_f8_t, ctx.post_scale, ctx.g_scale, bank_grad, 2 * slot + 1)
            dW2 = None
        else:
            dW2 = torch.ops.nanogpt.wg2_f8(ctx.post_t, g_f8_t, ctx.post_scale, ctx.g_scale)

        # 2. Post-lambda folded into the down-projection scale: the forward computed out = post @ (p * W2),
        # so dW2 above is d/d(p*W2). Then dL/dW2 = p * dW2 and dL/dp = <dW2, W2>, an [H, 768] dot that
        # replaces two [T, 768] passes at the residual add.
        grad_p = None
        if ctx.fold_p:
            grad_p = (dW2.float() * W2.float()).sum().to(p_fold.dtype)
            if slot is not None:
                torch.ops.nanogpt.mul_into(dW2, p_fold, bank_grad, 2 * slot + 1)
                dW2 = None
            else:
                dW2 = dW2 * p_fold

        # 3. dpre in e5m2 (both layouts, from the kernel epilogue), then dW1 and dx.
        dpre_f8, dpre_t = linear_relu_square(
            g_flat, W2, aux=ctx.post_f8, a_f8=g_f8, b_f8=ctx.w2_f8_row,
            dequant_scale_ptr=ctx.dq_bwd, post_scale=ctx.post_scale,
            dpre_scale=ctx.dpre_scale, dpre_amax=ctx.dpre_amax)
        if slot is not None:
            torch.ops.nanogpt.wg_f8_into(dpre_t, ctx.x_f8_t, ctx.dpre_scale, ctx.x_scale, bank_grad, 2 * slot)
            dW1 = None
        else:
            dW1 = torch.ops.nanogpt.wg1_f8(dpre_t, ctx.x_f8_t, ctx.dpre_scale, ctx.x_scale)
        dx = torch.ops.nanogpt.dx_f8(dpre_f8, ctx.w1_f8_col, ctx.dpre_scale, ctx.w1_scale)

        # One slot per forward input: (x, W1, W2), 16 fp8 args, p_fold (, bank_grad, bank_slot).
        return (dx.view(x.shape), dW1, dW2) + (None,) * 16 + (grad_p,) + ((None, None) if slot is not None else ())

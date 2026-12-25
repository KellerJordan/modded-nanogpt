"""Causal self-attention: YaRN RoPE, varlen FlashAttention-3, and the per-layer extras (XSA, gates).

Heads have mixed widths (record #360): each layer's module is built with its own query/key width
(qk_dim, 64 or 128) and value/output width (v_dim, 64 or 128). The layer-to-width map lives in
model/gpt.py. FA3 reads the widths unpadded, which needs record #360's patched FA3 build (below).
"""
import hashlib
import math
import pathlib
from dataclasses import dataclass

import torch
from track_1_short.model import flat_vjp
import torch.nn.functional as F
import triton
import triton.language as tl
from kernels import get_kernel
from torch import Tensor, nn


@triton.jit
def _yarn_build_rows_kernel(freq_ptr, f1_ptr, f2_ptr, lo, hi, D: tl.constexpr, PAIRED: tl.constexpr, BLOCK_R: tl.constexpr):
    r = lo + tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = r < hi
    d = tl.arange(0, D)
    freq = tl.load(freq_ptr + d)
    sign = tl.where((d & 1) == 1, -1.0, 1.0)
    if not PAIRED:
        theta = r[:, None].to(tl.float32) * freq[None, :]
        tl.store(f1_ptr + r[:, None] * D + d[None, :], tl.cos(theta).to(tl.bfloat16), mask=mask[:, None])
        tl.store(f2_ptr + r[:, None] * D + d[None, :], (tl.sin(theta) * sign[None, :]).to(tl.bfloat16), mask=mask[:, None])
    else:
        W = 2 * D
        rf = r[:, None].to(tl.float32)
        t1 = (2.0 * rf) * freq[None, :]
        t2 = (2.0 * rf + 1.0) * freq[None, :]
        tl.store(f1_ptr + r[:, None] * W + d[None, :], tl.cos(t1).to(tl.bfloat16), mask=mask[:, None])
        tl.store(f1_ptr + r[:, None] * W + D + d[None, :], tl.cos(t2).to(tl.bfloat16), mask=mask[:, None])
        tl.store(f2_ptr + r[:, None] * W + d[None, :], (tl.sin(t1) * sign[None, :]).to(tl.bfloat16), mask=mask[:, None])
        tl.store(f2_ptr + r[:, None] * W + D + d[None, :], (tl.sin(t2) * sign[None, :]).to(tl.bfloat16), mask=mask[:, None])

from track_1_short.exact_levers import FA3_NO_SELECT
from track_1_short.perf.kernels.qkv_rope import PackedFP8QKV, qk_norm_rope_forward

# Record #360's FA3 build, patched to take unequal query/key and value head widths ((64, 128) and
# (128, 64)). Pinned to the immutable commit of its v1 tag, and the loaded binary is checked against
# the sha256 published in that repo's src_patches/, so a swapped artifact fails here instead of
# silently changing behaviour. It links libcudart.so.13, which the Dockerfile's CUDA 13 base provides.
FA3_REPO = "devenpzak/flash-attn3-12864"
FA3_REVISION = "64c1e6d1f2780e7931839f41426ddcdb564a7cb9"
FA3_BINARY_SHA256 = "9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b"


def load_flash_attn3():
    """The pinned, checksum-verified patched FA3 kernel's flash_attn_interface."""
    # The publisher is a personal Hub account, which kernels>=0.16 does not trust by default. Trust
    # comes instead from the pinned commit and the binary checksum below.
    fa3 = get_kernel(FA3_REPO, revision=FA3_REVISION, trust_remote_code=True)
    binary = next(pathlib.Path(fa3.__file__).parent.glob("_flash_attn3_cuda_*.so"))
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert digest == FA3_BINARY_SHA256, f"unexpected FA3 binary {binary}"
    return fa3.flash_attn_interface


flash_attn_interface = load_flash_attn3()


class FlashAttnVarlenTruncBwd(torch.autograd.Function):
    """FA3 varlen sliding-window attention whose backward uses a narrower left window (PR #371)."""

    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen, softmax_scale, window, window_bwd):
        _tok = q.size(0) if q.size(1) == 4 else q.size(0)*q.size(1)//6
        _fw_tbl = flat_vjp.fw_cfg_h4 if q.size(1) == 4 else flat_vjp.fw_cfg
        if q.size(1) in (3, 6, 4) and (_tok, v.size(-1)) in _fw_tbl and (window, window_bwd) == {16384: (128, 128), 32768: (384, 256), 49152: (640, 384), 40960: (640, 640)}.get(_tok):
            out,softmax_lse,bounds=flat_vjp.online_attention(q,k,v,cu_seqlens,max_seqlen,softmax_scale,window,window_bwd)
        else:
            bounds=cu_seqlens[:0]
            out, softmax_lse, *_ = flash_attn_interface._flash_attn_forward(
                q, k, v,
                None, None,  # k_new, v_new
                None,  # qv
                None,  # out
                cu_seqlens, cu_seqlens,
                None,  # cu_seqlens_k_new
                None, None,  # seqused_q, seqused_k
                max_seqlen, max_seqlen,
                None, None, None,  # page_table, kv_batch_idx, leftpad_k
                None, None, None,  # rotary_cos/sin, seqlens_rotary
                None, None, None,  # q/k/v descale
                softmax_scale,
                causal=True,
                window_size_left=window,
                window_size_right=0,
                attention_chunk=0,
                softcap=0.0,
                num_splits=1,
                pack_gqa=None,
                sm_margin=0,
            )
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens, bounds)
        ctx.max_seqlen = max_seqlen
        ctx.softmax_scale = softmax_scale
        ctx.window_bwd = window_bwd
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, softmax_lse, cu_seqlens, bounds = ctx.saved_tensors
        _tok = q.size(0) if q.size(1) == 4 else q.size(0)*q.size(1)//6
        _bw_tbl = flat_vjp.flat_cfg_h4 if q.size(1) == 4 else flat_vjp.flat_cfg
        if q.size(-1)==64 and q.size(1) in (3, 6, 4) and (_tok, v.size(-1)) in _bw_tbl and ctx.window_bwd == {16384: 128, 32768: 256, 49152: 384, 40960: 640}.get(_tok):
            from track_1_short.model.flat_vjp import flat_backward
            dq,dk,dv=flat_backward(dout,q,k,v,out,softmax_lse,cu_seqlens,ctx.max_seqlen,ctx.softmax_scale,ctx.window_bwd,bounds)
            return dq,dk,dv,None,None,None,None,None
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        flash_attn_interface._flash_attn_backward(
            dout, q, k, v, out, softmax_lse,
            cu_seqlens, cu_seqlens,
            None, None,  # seqused_q, seqused_k
            ctx.max_seqlen, ctx.max_seqlen,
            dq, dk, dv,
            ctx.softmax_scale,
            True,  # causal
            ctx.window_bwd,
            0,  # window_size_right
            0.0,  # softcap
            False,  # deterministic
            0,  # sm_margin
        )
        return dq, dk, dv, None, None, None, None, None


class Yarn(nn.Module):
    """RoPE cos/sin tables for one head width, rescaled (YaRN) whenever its layers' window grows.

    Row t of a paired table packs positions 2t and 2t+1 side by side, so every table has max_seq_len
    rows. Each row depends only on its position and the current frequencies, so rebuilding a row range
    gives bitwise the rows a full rebuild would. That makes the partial rebuild legal: once
    GPT.limit_yarn_rebuild sets `rebuild_rows` (right before the clock, to the longest training
    sequence), apply() rebuilds only the rows training reads, and ensure_full() completes the table
    before a validation reads it all (record #360: a window change otherwise rebuilds all 262k rows of
    three tables on the clock).
    """
    # Rotating dims: all of a 64-wide head, the first half of a 128-wide one (half-truncate RoPE by
    # @YouJiacheng); the rest stay fixed. The 32 frequencies are shared by both widths (record #360).
    ROTARY_DIM = 64

    def __init__(self, head_dim, max_seq_len, paired=False, *, attn_scale: float, device):
        super().__init__()
        assert head_dim >= self.ROTARY_DIM
        self.device = device
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.paired = paired
        self.base_attn_scale = attn_scale
        width = head_dim if not paired else 2 * head_dim
        # Allocated once and rewritten in place by reset() and apply(): the CUDA graphs bake their addresses.
        self.factor1 = nn.Buffer(torch.empty(max_seq_len, width, dtype=torch.bfloat16, device=device), persistent=False)
        self.factor2 = nn.Buffer(torch.empty(max_seq_len, width, dtype=torch.bfloat16, device=device), persistent=False)
        # Rows apply() rebuilds (all until GPT.limit_yarn_rebuild lowers it), and how many rows are current.
        self.rebuild_rows = max_seq_len
        self.valid_rows = 0
        self.reset()

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(
            0, 1, steps=self.ROTARY_DIM // 2, dtype=torch.float32, device=self.device
        )
        angular_freq = angular_freq.repeat_interleave(2)
        # half-truncate RoPE by @YouJiacheng (w/ base freq tuning)
        self.angular_freq = torch.cat([
            angular_freq, angular_freq.new_zeros(self.head_dim - self.ROTARY_DIM)
        ])
        self._build_rows(0, self.max_seq_len)
        # inspired by 0.12 from @leloykun and learnable scalars used by @brendanh0gan https://x.com/hi_tysam/status/1879693583898591283
        self.attn_scale = self.base_attn_scale

    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        self._build_rows(0, min(self.max_seq_len, self.rebuild_rows))
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1

    def ensure_full(self):
        """Rebuild the rows the last apply() skipped (before a forward longer than rebuild_rows)."""
        if self.valid_rows < self.max_seq_len:
            self._build_rows(self.valid_rows, self.max_seq_len)

    def _build_rows(self, lo: int, hi: int):
        """Rows [lo, hi) from the current frequencies; rows [0, hi) are then current (lo is 0 or valid_rows)."""
        assert lo == 0 or lo == self.valid_rows
        if hi > lo:
            block_r = 64
            _yarn_build_rows_kernel[(triton.cdiv(hi - lo, block_r),)](
                self.angular_freq, self.factor1, self.factor2, lo, hi,
                D=self.head_dim, PAIRED=self.paired, BLOCK_R=block_r, num_warps=4,
            )
        self.valid_rows = hi

@dataclass(slots=True)
class AttnArgs:
    sa_lambdas: torch.Tensor
    seqlens: torch.Tensor
    bm_size: int
    yarn: Yarn
    key_offset: bool
    aux_v: torch.Tensor | None  # added to V; full head width (num_heads * head_dim) on every layer
    xsa_alpha: torch.Tensor | None
    train_max_seq_len: torch.Tensor
    # A 0-D gain folded into the output projection with sa_lambdas[1]: the layer's residual post-lambda,
    # so the residual add takes the attention output as is (perf/residual_fusion.py). None = no gain.
    o_gain: torch.Tensor | None = None
    # Attention backward's left window; None = bm_size (exact).
    bm_size_bwd: int | None = None
    # Centered Bias-Aware SSMax (fused into QK-norm + RoPE with zero extra HBM traffic on Q/K/V).
    log_n: torch.Tensor | None = None
    ssmax_s: torch.Tensor | None = None


from track_1_short.perf.kernels.selected_lt import Projection

class CausalSelfAttention(nn.Module):
    """One attention layer at its own head widths. No parameters: the weights come from the GPT's banks.

    forward takes this layer's weights already cut to its widths, all in nn.Linear [out, in] layout:
      qk_w [2 * num_heads * qk_dim, dim]   Q rows then K rows
      v_w  [num_heads * v_dim, dim]
      o_w  [dim, num_heads * v_dim]
    """
    def __init__(
        self, num_heads: int, head_dim: int, qk_dim: int, v_dim: int,
        val_max_seq_len: int, paired: bool = False,
    ):
        super().__init__()
        assert qk_dim <= head_dim and v_dim <= head_dim
        self.val_max_seq_len = val_max_seq_len
        self.num_heads = num_heads
        self.head_dim = head_dim  # the width aux_v arrives at
        self.qk_dim = qk_dim
        self.v_dim = v_dim
        self.paired = paired

    def forward(
        self, x: Tensor, attn_args: AttnArgs, qk_w: Tensor, v_w: Tensor, o_w: Tensor,
        qkv_fp8=None,
    ):
        """qkv_fp8 (training only; None under validation): (weight_f8, weight_f8_t, weight_scale, x_scale,
        grad_scale, x_f8, x_f8_t), this layer's packed weight cache, its static fp8 scales and its
        already-quantized input."""
        B, T = x.size(0), x.size(1) # batch size, sequence length
        assert B == 1, "varlen sequences requires B == 1"
        assert T % 16 == 0
        H = self.num_heads
        # unpack attention args
        aux_v = attn_args.aux_v
        sa_lambdas, key_offset = attn_args.sa_lambdas, attn_args.key_offset
        seqlens, bm_size = attn_args.seqlens, attn_args.bm_size
        train_max_seq_len, yarn = attn_args.train_max_seq_len, attn_args.yarn
        assert yarn.head_dim == self.qk_dim
        # The partial key offset shifts a key's non-rotating dims, so only a head with some can carry it.
        assert not key_offset or self.qk_dim > Yarn.ROTARY_DIM

        # EXACT_LEVERS=fa3copy: training keeps q, k, v as the kernel's [tokens, heads, dim] tensors and hands them to FA3
        # as they are. A q[None] ... q[0] round trip costs nothing forward, but the backward of the select materializes
        # dq / dk (and dv on three layers) into a fresh buffer: a copy kernel after every FA3 backward.
        batched = not (FA3_NO_SELECT and qkv_fp8 is not None)
        lead = (B,) if batched else ()
        # QK norm @Grad62304977 and rotary run in the projection's epilogue on both paths.
        if qkv_fp8 is not None:
            weight_f8, weight_f8_t, weight_scale, x_scale, grad_scale, x_f8, x_f8_t = qkv_fp8
            q, k, v = PackedFP8QKV(
                x, qk_w.type_as(x), v_w.type_as(x),
                weight_f8, weight_f8_t, weight_scale, sa_lambdas[0],
                x_scale, grad_scale,
                yarn.factor1[:T], yarn.factor2[:T], H,
                self.paired, key_offset, Yarn.ROTARY_DIM, x_f8, x_f8_t,
                attn_args.log_n, attn_args.ssmax_s,
            )
            if batched:
                q, k, v = q[None], k[None], v[None]
        else:
            # Validation (no_grad): a bf16 projection and the forward norm/rotary kernel.
            qkv_weight = sa_lambdas[0] * torch.cat((qk_w, v_w)).type_as(x)
            qkv = F.linear(x, qkv_weight)
            qk, v = qkv.split((2 * H * self.qk_dim, H * self.v_dim), dim=-1)
            qk = qk.view(B, T, 2 * H, self.qk_dim)
            v = v.view(B, T, H, self.v_dim)
            q, k = qk_norm_rope_forward(
                qk[0], yarn.factor1[:T], yarn.factor2[:T], H, Yarn.ROTARY_DIM, self.paired, key_offset,
                attn_args.log_n, attn_args.ssmax_s,
            )
            q, k = q[None], k[None]
        max_len = train_max_seq_len if self.training else self.val_max_seq_len

        # A narrower V takes the leading v_dim dims of each head of aux_v: the same as adding at full
        # width and dropping the rest.
        if aux_v is not None:
            aux_v = aux_v.view(*lead, T, H, self.head_dim)[..., :self.v_dim]
        if not self.paired:
            if aux_v is not None:
                v = v + aux_v
        else:
            # Paired heads: adjacent heads' queries attend to each other's keys. Two copies of the
            # input stream are interleaved (q, k already are, by the norm/rotary kernel), which
            # doubles each sequence's length and halves the effective window.
            v = v.reshape(*lead, T * 2, H // 2, self.v_dim)
            if aux_v is not None:
                v = v + aux_v.reshape(v.shape)
            seqlens = 2 * seqlens
            max_len = 2 * max_len

        # use flash_attn over flex_attn @varunneal. flash_attn_varlen suggested by @YouJiacheng
        if batched:
            q, k, v_fa = q[0], k[0], v[0]
        else:
            v_fa = v
        bm_size_bwd = attn_args.bm_size_bwd
        if self.training and ((bm_size_bwd is not None and bm_size_bwd < bm_size) or (self.qk_dim==64 and H in (3,6,4) and bm_size_bwd in (128,256,384,640))):
            y = FlashAttnVarlenTruncBwd.apply(q, k, v_fa, seqlens, max_len, yarn.attn_scale, bm_size, bm_size_bwd)
        else:
            y = flash_attn_interface.flash_attn_varlen_func(q, k, v_fa, cu_seqlens_q=seqlens, cu_seqlens_k=seqlens,
                                                            max_seqlen_q=max_len, max_seqlen_k=max_len,
                                                            causal=True, softmax_scale=yarn.attn_scale, window_size=(bm_size, 0))
        y = y.view(*lead, T, H, self.v_dim)
        # Gated XSA (arXiv:2603.09078) with learnable strength: subtract per-head fraction tanh(α)
        # of y aligned with v̂. Non-paired only (v shape doesn't line up for paired layers).
        if attn_args.xsa_alpha is not None and not self.paired:
            dot = (y * v).sum(-1, keepdim=True)
            denom = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
            alpha = torch.tanh(attn_args.xsa_alpha).type_as(y).view(*lead, T, H, 1)
            y = y - alpha * (dot / denom) * v
        y = y.contiguous().view(B, T, H * self.v_dim) # re-assemble all head outputs side by side
        # The output scale rounds to bf16 in the one product with O, with or without o_gain.
        o_scale = sa_lambdas[1] if attn_args.o_gain is None else sa_lambdas[1] * attn_args.o_gain
        if qkv_fp8 is not None:
            return Projection.apply(y, o_scale * o_w.type_as(y))
        return F.linear(y, o_scale * o_w.type_as(y))

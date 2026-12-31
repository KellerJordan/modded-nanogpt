"""Single-launch copies for the address-stable inputs owned by a CUDA step graph.

Each graph key owns six destination tensors. Their dtypes can differ, so the kernel keeps one typed
pointer pair per input rather than flattening through a byte view. Every destination is written in place,
which leaves the CUDA-graph addresses and the baked-address census unchanged.

What it replaces: six sequential `dst.copy_(src)` calls in `StepGraphs.forward()` before every
forward graph replay (inputs, targets, cum_seqlens, ngram_slots, mtp_weights, prefix_weight).

Why it is faster: replaces six small D2D copy launches per step (7,164 launches over a 1,194-step
run) with one bitwise-exact Triton kernel launch, leaving every baked CUDA-graph address unchanged.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


BLOCK = 256
NUM_WARPS = 4


@triton.jit
def _copy_static_inputs_kernel(
    src0, dst0, n0,
    src1, dst1, n1,
    src2, dst2, n2,
    src3, dst3, n3,
    src4, dst4, n4,
    src5, dst5, n5,
    blocks0, blocks1, blocks2, blocks3, blocks4, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    start = 0

    if pid < blocks0:
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst0 + offsets, tl.load(src0 + offsets, mask=offsets < n0, other=0), mask=offsets < n0)
        return
    start += blocks0
    if pid < start + blocks1:
        offsets = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst1 + offsets, tl.load(src1 + offsets, mask=offsets < n1, other=0), mask=offsets < n1)
        return
    start += blocks1
    if pid < start + blocks2:
        offsets = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst2 + offsets, tl.load(src2 + offsets, mask=offsets < n2, other=0), mask=offsets < n2)
        return
    start += blocks2
    if pid < start + blocks3:
        offsets = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst3 + offsets, tl.load(src3 + offsets, mask=offsets < n3, other=0), mask=offsets < n3)
        return
    start += blocks3
    if pid < start + blocks4:
        offsets = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst4 + offsets, tl.load(src4 + offsets, mask=offsets < n4, other=0), mask=offsets < n4)
        return
    start += blocks4
    offsets = (pid - start) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst5 + offsets, tl.load(src5 + offsets, mask=offsets < n5, other=0), mask=offsets < n5)


def copy_static_inputs(src, dst) -> None:
    """Copy six live step inputs into six address-stable graph buffers in one launch."""
    if len(src) != 6 or len(dst) != 6:
        raise ValueError("step graphs require exactly six static input tensors")
    pairs = tuple(zip(src, dst, strict=True))
    device = src[0].device
    for source, target in pairs:
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError("static input source and destination geometry must match")
        if (source.device != device or target.device != device
                or not source.is_contiguous() or not target.is_contiguous()):
            raise ValueError("static input copies require contiguous tensors on one device")
    if not src[0].is_cuda:
        for source, target in pairs:
            target.copy_(source)
        return

    lengths = tuple(t.numel() for t in src)
    blocks = tuple(triton.cdiv(length, BLOCK) for length in lengths)
    _copy_static_inputs_kernel[(sum(blocks),)](
        src[0], dst[0], lengths[0], src[1], dst[1], lengths[1],
        src[2], dst[2], lengths[2], src[3], dst[3], lengths[3],
        src[4], dst[4], lengths[4], src[5], dst[5], lengths[5],
        blocks[0], blocks[1], blocks[2], blocks[3], blocks[4], BLOCK,
        num_warps=NUM_WARPS, num_stages=1,
    )

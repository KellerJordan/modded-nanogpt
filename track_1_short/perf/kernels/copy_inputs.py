"""Single-launch copies for the address-stable inputs owned by a CUDA step graph.

Each graph key owns six destination tensors. Their dtypes can differ, so the kernel keeps one typed
pointer pair per input rather than flattening through a byte view. Every destination is written in place,
which leaves the CUDA-graph addresses and the baked-address census unchanged.

What it replaces: six sequential `dst.copy_(src)` calls in `StepGraphs.forward()` before every
forward graph replay (inputs, targets, cum_seqlens, ngram_slots, mtp_weights, prefix_weight).

Why it is faster: replaces six small D2D copy launches per step (8,970 launches over a 1,495-step
run) with one bitwise-exact Triton kernel launch, leaving every baked CUDA-graph address unchanged.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


BLOCK = 512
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


class StaticInputCopier:
    """Per-key cached launcher for copy_static_inputs: avoids per-step Python shape/grid loops."""
    __slots__ = ("dst0", "dst1", "dst2", "dst3", "dst4", "dst5",
                 "n0", "n1", "n2", "n3", "n4", "n5",
                 "b0", "b1", "b2", "b3", "b4", "grid", "is_cuda")

    def __init__(self, dst) -> None:
        if len(dst) != 6:
            raise ValueError("step graphs require exactly six static input tensors")
        self.dst0, self.dst1, self.dst2, self.dst3, self.dst4, self.dst5 = dst
        self.is_cuda = self.dst0.is_cuda
        lengths = tuple(t.numel() for t in dst)
        self.n0, self.n1, self.n2, self.n3, self.n4, self.n5 = lengths
        blocks = tuple(triton.cdiv(length, BLOCK) for length in lengths)
        self.b0, self.b1, self.b2, self.b3, self.b4 = blocks[:5]
        self.grid = (sum(blocks),)

    def copy(self, src) -> None:
        s0, s1, s2, s3, s4, s5 = src
        if not self.is_cuda:
            copy_static_inputs(src, (self.dst0, self.dst1, self.dst2, self.dst3, self.dst4, self.dst5))
            return
        _copy_static_inputs_kernel[self.grid](
            s0, self.dst0, self.n0, s1, self.dst1, self.n1,
            s2, self.dst2, self.n2, s3, self.dst3, self.n3,
            s4, self.dst4, self.n4, s5, self.dst5, self.n5,
            self.b0, self.b1, self.b2, self.b3, self.b4, BLOCK,
            num_warps=NUM_WARPS, num_stages=1,
        )

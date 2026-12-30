import triton
import triton.language as tl
@triton.jit
def _continuation(X, Y, START, FREQ, WEIGHT):
    # Back off to the longest matching suffix within this document (cf. #376).
    # Count all tied continuations. Y is only used to look up the probability of the scored token.
    i = tl.program_id(0)
    start = tl.load(START + i)
    best, count, hits = 0, 0, 0
    for base in range(start + 1, i, 256):
        j = base + tl.arange(0, 256)
        match = j < i
        length = tl.full((256,), 0, tl.int32)
        for d in tl.static_range(16):
            prev = tl.load(X + j - d - 1, match & (j > start + d), other=-1)
            match = match & (prev == tl.load(X + i - d, i >= start + d, other=-2))
            length += match.to(tl.int32)
        depth = tl.maximum(best, tl.max(length, 0))
        keep = (length == depth) & (depth > 0)
        token = tl.load(X + j, keep, other=-1)
        count = tl.where(depth > best, 0, count) + tl.sum(keep.to(tl.int32), 0)
        hits = tl.where(depth > best, 0, hits) + tl.sum((token == tl.load(Y + i)).to(tl.int32), 0)
        best = depth
    tl.store(FREQ + i, hits / tl.maximum(count, 1))
    # Fixed interpolation weight 0.5 * (best / 16) ** 2.5, including zero when there is no match.
    k = best * (1.0 / 16)
    tl.store(WEIGHT + i, 0.5 * k * k * tl.sqrt(k))

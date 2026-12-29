"""Exact-first stratified candidate sets for the widest Stage-2 sampled-softmax steps (PR #403 adapted to CPLM).

Replaces the final third of Stage 2 (125 steps at T = 49,152, P = 24,576) with 2 chunks of 24,576 rows at
width P = 12,288:
  - Exact band [0 .. num_exact - 1] (default 6,144, rounded up to a multiple of 8): all chunk targets,
    COPY_TOKEN_ID (50257), and highest-frequency tokens seen so far via O(V) np.argpartition (weight = 1.0).
  - Tail band [num_exact .. 12,287] (6,144 uniform without replacement): one shared Horvitz-Thompson weight
    tail_w = (V - num_exact) / num_tail (7.1875 at num_exact = 6,144).

Because exact and tail classes occupy contiguous 8-aligned column ranges, the 256-entry FP8 LUT CUDA CE kernel
reads only two scalar floats per chunk (num_exact, tail_w) instead of a per-column col_logw array. Because
CHUNK_ROWS = 24,576 < sampled_head.MIN_ROWS (32,768), lm_head backward stays on exact dense FP8 GEMMs across
all 49,152 tokens while halving Stage-2c logit GEMM width (24,576 -> 12,288).
"""
import numpy as np

from track_1_short.config import COPY_TOKEN_ID

REPLACED_COUNTS = frozenset({24576})
WIDTH = 12288
EXACT_IDS = 6144
CHUNK_ROWS = 24576
MIN_TAIL_IDS = 256
TAIL_SEED = 20011


def stratified_counts(record_counts: list[int]) -> list[int]:
    """Candidate width per step, replacing Stage-2c's P = 24,576 with stratified WIDTH = 12,288."""
    assert WIDTH not in record_counts, f"{WIDTH} is already a record candidate count"
    return [WIDTH if count in REPLACED_COUNTS else count for count in record_counts]


class StratifiedBuilder:
    """Host build of a step's exact-first stratified sets. Scratch is reused, so one build runs at a time."""

    def __init__(self, vocab_size: int, max_rows: int, rank: int):
        assert max_rows % CHUNK_ROWS == 0
        self.vocab_size = V = vocab_size
        self.rank = rank
        max_chunks = max_rows // CHUNK_ROWS
        self.counts = np.zeros(V, dtype=np.int64)
        self.mark = np.zeros(V + 1, dtype=bool)
        self.pos = np.empty(V + 1, dtype=np.int64)
        self.pos[V] = -1
        self.arange = np.arange(WIDTH, dtype=np.int64)
        self.candidates = np.empty(max_chunks * WIDTH, dtype=np.int64)
        self.tail_meta = np.empty((max_chunks, 2), dtype=np.float32)  # [chunks, (num_exact, tail_w)]
        self.target_pos, self.prefix_pos = np.empty((2, max_rows), dtype=np.int64)
        self.reset()

    def reset(self):
        self.counts.fill(0)
        self.rng = np.random.Generator(np.random.PCG64([TAIL_SEED, self.rank]))
        self.grown_chunks = 0

    def observe(self, targets: np.ndarray):
        """Count a step's targets. Called for every sampled step, after its set is built."""
        self.counts += np.bincount(targets, minlength=self.vocab_size)

    def build(self, targets: np.ndarray, prefix_table: np.ndarray | None):
        """Return (candidates, target_pos, prefix_pos, tail_meta) for one microbatch; views into scratch."""
        V, mark, pos = self.vocab_size, self.mark, self.pos
        T = targets.shape[0]
        assert T % CHUNK_ROWS == 0, f"{T} rows is not a whole number of {CHUNK_ROWS}-row chunks"
        chunks = T // CHUNK_ROWS
        # Top WIDTH tokens by frequency contain at least (WIDTH - num_targets) >= (num_exact - num_targets)
        # unmarked tokens, so O(V) argpartition + O(WIDTH log WIDTH) sort matches full argsort exactly.
        neg_counts = -self.counts
        pool = np.argpartition(neg_counts, WIDTH)[:WIDTH]
        order = pool[np.argsort(neg_counts[pool], kind="stable")]
        for k in range(chunks):
            rows = slice(k * CHUNK_ROWS, (k + 1) * CHUNK_ROWS)
            chunk_targets = targets[rows]
            mark.fill(False)
            mark[chunk_targets] = True
            mark[COPY_TOKEN_ID] = True  # CPLM <copy> gate is always exact (col < num_exact)
            num_targets = int(np.count_nonzero(mark[:V]))
            # Round num_exact up to a multiple of 8 so every 8-byte vectorized load in the LUT CE kernel
            # is 100% exact or 100% tail with zero per-lane branch.
            num_exact = ((max(EXACT_IDS, num_targets) + 7) // 8) * 8
            num_tail = WIDTH - num_exact
            assert num_tail >= MIN_TAIL_IDS, f"{num_targets} distinct targets leave a tail of {num_tail}"
            self.grown_chunks += num_targets > EXACT_IDS
            if num_exact != num_targets:
                need = num_exact - num_targets
                mark[order[~mark[order]][:need]] = True
            exact_ids = np.flatnonzero(mark[:V])
            rest = np.flatnonzero(~mark[:V])
            tail_ids = self.rng.choice(rest, size=num_tail, replace=False)
            self.candidates[k * WIDTH:k * WIDTH + num_exact] = exact_ids
            self.candidates[k * WIDTH + num_exact:(k + 1) * WIDTH] = tail_ids
            self.tail_meta[k, 0] = np.float32(num_exact)
            self.tail_meta[k, 1] = np.float32(max(1.0, rest.size / num_tail))
            # Only exact_ids are indexed in pos: every target is exact, and tail prefix targets stay -1 (no-op).
            pos[:V].fill(-1)
            pos[exact_ids] = self.arange[:num_exact]
            np.take(pos, chunk_targets, out=self.target_pos[rows])
            if prefix_table is not None:
                np.take(pos, np.take(prefix_table, chunk_targets), out=self.prefix_pos[rows])
        prefix_pos = None if prefix_table is None else self.prefix_pos[:T]
        return self.candidates[:chunks * WIDTH], self.target_pos[:T], prefix_pos, self.tail_meta[:chunks]

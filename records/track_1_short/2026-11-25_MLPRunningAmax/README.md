# Track 1: One amax atomic per CTA instead of per tile in the MLP kernel (exact, +9/−5 lines, −0.34 s)

**TL;DR:** A bit-exact, +9/−5 line change to `linear_relu_square_kernel` that speeds up training by 340 ms
against record #92 (−0.84 %). Each CTA keeps a running amax across its tiles and merges it with
a single atomic after the loop, instead of once per tile. 
This tiny change can be stacked on top of every open PR.

## The change

The kernel keeps track of the amax for the delayed fp8 scale.
Every 128×256 tile is reduced with a full 2D `tl.max` and combined with a `tl.atomic_max` 
per tile. The `axis=0` reduction crosses multiple warps, requiring cross-warp synchronisation.

Now every CTA keeps a `[BLOCK_SIZE_M]` running row-max across its tiles and merges it once 
after the loop:

```python
run_amax = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
for tile_id in tl.range(S, N):
    run_amax = tl.maximum(run_amax, tl.max(tl.maximum(c0_post, c1_post), axis=1))
tl.atomic_max(post_amax_ptr, tl.max(run_amax, axis=0))
```

## Exactness

Max is associative and commutative, and `post` and `|dpre|` are non-negative, so taking the 
max over the rows once after the tile loop instead of once per tile
results in the identical amax.

A kernel-only test against record #92's kernel confirms this for all tested configurations (fp8
 forward and backward for the training shapes). On 1×H100 (N = 2816, K = 768, M = 16k–49k) the 
kernel is 1.059–1.070× faster in the forward and 1.037–1.054× in the backward.

## Speed

Training time of #92 (`4ea6b93`) and this PR (`7d55e16`), 12 interleaved runs each on the same 8×H100 80GB node:

| | n | train time | sd | val loss |
|---|---|---|---|---|
| #92 | 12 | 40646.3 ms | 150.4 | 3.27552 |
| this PR | 12 | **40306.6 ms** | 125.2 | 3.27600 |

This PR is 339.7 ms (0.84 %) faster on average. Both arms run ~0.7 s slower on this node than the
record's 39.9 s. 
Val loss is unchanged by construction (bit-exact), with the 0.0005 gap being seed noise.

## Runs

| round | arm | train time (ms) | val loss | log |
|---|---|---|---|---|
| 1 | #92 | 40556 | 3.2766 | [647bbf0e](baseline/647bbf0e-1f99-45ae-b556-17ccf105e209.txt) |
| 1 | this PR | 40243 | 3.2749 | [72091a53](this_pr/72091a53-891c-4a6f-b8b6-ce5c28ca7773.txt) |
| 1 | this PR | 40252 | 3.2764 | [16d0c049](this_pr/16d0c049-14a4-4f6f-ad31-076877dbce8e.txt) |
| 1 | #92 | 40560 | 3.2756 | [5597fe11](baseline/5597fe11-dd3e-4c24-8f8b-e92e41744bbb.txt) |
| 2 | this PR | 40264 | 3.2760 | [5840e438](this_pr/5840e438-e65c-4dcf-b946-a951ff3bd40b.txt) |
| 2 | #92 | 40557 | 3.2743 | [5a509bcc](baseline/5a509bcc-83ed-49b0-9201-a14922ec0660.txt) |
| 2 | #92 | 40552 | 3.2750 | [a28e3f03](baseline/a28e3f03-8147-48f5-a660-656d368df404.txt) |
| 2 | this PR | 40525 | 3.2771 | [45231fb7](this_pr/45231fb7-e7e7-4e15-ad36-a86bf321cab3.txt) |
| 3 | #92 | 40996 | 3.2759 | [32fe20bf](baseline/32fe20bf-f1fe-4db4-93d0-4bfadadcc360.txt) |
| 3 | this PR | 40371 | 3.2756 | [e6a0b7f1](this_pr/e6a0b7f1-92bd-4a5a-be9b-437ea899d870.txt) |
| 3 | #92 | 40779 | 3.2767 | [c7a84e4f](baseline/c7a84e4f-d687-4b5d-8340-2795794cf00b.txt) |
| 3 | this PR | 40593 | 3.2759 | [59bca773](this_pr/59bca773-20a1-415d-9d63-de0f3e5e1f84.txt) |
| 4 | this PR | 40218 | 3.2779 | [3b99ec4c](this_pr/3b99ec4c-8cdd-43ac-bd8c-bfffeb71dc7c.txt) |
| 4 | #92 | 40551 | 3.2763 | [d44ae645](baseline/d44ae645-97c3-4c44-b525-44a5cd93f2bd.txt) |
| 4 | this PR | 40224 | 3.2766 | [376787f3](this_pr/376787f3-b85c-4610-a181-6eb2058713bd.txt) |
| 4 | #92 | 40787 | 3.2736 | [bf21a6b4](baseline/bf21a6b4-e40d-40d1-9c1c-467f5849526f.txt) |
| 5 | #92 | 40557 | 3.2760 | [4860e4b3](baseline/4860e4b3-4049-47fe-8b93-e0ba3c8aabbe.txt) |
| 5 | this PR | 40229 | 3.2749 | [75a48717](this_pr/75a48717-0273-4ea1-9c95-ce7d98cd99c2.txt) |
| 5 | this PR | 40237 | 3.2759 | [233d440a](this_pr/233d440a-ca6d-4447-ae58-14c00bdd3f63.txt) |
| 5 | #92 | 40533 | 3.2753 | [efe91d18](baseline/efe91d18-df11-4bf4-8a33-b34d6c5ca721.txt) |
| 6 | this PR | 40265 | 3.2767 | [56cfbbbd](this_pr/56cfbbbd-6a1e-460a-b361-f18020399d8b.txt) |
| 6 | #92 | 40550 | 3.2731 | [893735c8](baseline/893735c8-2aec-48ca-bc49-6203f42066ce.txt) |
| 6 | #92 | 40778 | 3.2778 | [490e20cb](baseline/490e20cb-cbf9-4c14-9fb7-307bf3ad0b9e.txt) |
| 6 | this PR | 40258 | 3.2741 | [c8234cd3](this_pr/c8234cd3-5970-4d55-be55-1b223bfc24a1.txt) |

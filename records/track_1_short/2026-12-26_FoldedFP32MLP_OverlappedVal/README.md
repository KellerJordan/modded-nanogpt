# Track 1: Faster FP8 MLP epilogue and overlapped final validation (−0.88 s)

Base: `4ea6b93` (Record #92, 39.9 s official) · Tested revision: `5f0d844` · Code diff: 6 files, `+260 / −49` (excluding `records/`) · Unchanged 1,194-step schedule · No new env vars or `torch.compile` / `torch._inductor.config` flags.

## Summary
Reduces mean training time on an 8× NVIDIA H100-80GB machine from **40.538 s to 39.662 s (−0.876 s / −2.16%; median 40.535 s → 39.593 s, −0.942 s / −2.32%)** across interleaved unseeded runs of `5f0d844` vs `4ea6b93`, with matched validation loss (**3.27548 ± 0.00184**, `n = 8` unseeded runs at `5f0d844`, all 8 `< 3.28`, one-sided `p = 1.10e-4 < 0.01`).

## Results

Interleaved unseeded runs on the same 8×H100-80GB machine (`4× master` interleaved with `8× PR` in `master, pr, pr` cycles). Values are mean ± sample SD.

| Revision | Runs | Train time (s) | Median (s) | Pre-`s25` (s) | Loop `s25→s1194` (s) | Post-1194 tail (s) | Val loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master (`4ea6b93`) | 4 | 40.538 ± 0.089 | 40.535 | 0.630 ± 0.086 | 39.481 ± 0.014 | 0.427 ± 0.035 | 3.27918 ± 0.00665 |
| PR (`5f0d844`) | 8 | 39.662 ± 0.119 | 39.593 | 0.503 ± 0.117 | 38.993 ± 0.008 | 0.166 ± 0.002 | 3.27548 ± 0.00184 |
| Difference | | **−0.876 (−2.16%)** | **−0.942 (−2.32%)** | −0.127 | −0.488 | −0.262 | −0.00370 |

- **Rule 2 gate (`5f0d844`, `n = 8`, `df = 7`):** one-sided Student's t-test against `3.28`: `t = −6.96`, `p = 1.10e-4` (min `3.2727`, max `3.2779`, 8/8 `< 3.28`).
- **All exact-commit `5f0d844` unseeded runs (`n = 11`, `df = 10`, including an earlier 3×3 interleaved check at `5f0d844`: mean −751 ms / median −459 ms with one 41.1 s master outlier):** mean `3.27536 ± 0.00167`, max `3.2779`, `t = −9.22`, `p = 1.67e-6`.

### Individual Runs

#### Baseline (`4ea6b93`)
| # | Log | Train time (ms) | Pre-`s25` (ms) | Loop `s25→s1194` (ms) | Post-1194 tail (ms) | Val loss |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [d2df68bd.txt](baseline/d2df68bd-fadf-4a3f-85a7-1c1dc20dcbb5.txt) | 40448 | 582 | 39478 | 388 | 3.2784 |
| 2 | [7252c946.txt](baseline/7252c946-3839-44c2-b710-38fbcc2b114d.txt) | 40633 | 752 | 39462 | 419 | 3.2752 |
| 3 | [229d36a5.txt](baseline/229d36a5-b4cd-4483-8224-2e6d838ed410.txt) | 40478 | 561 | 39488 | 429 | 3.2888 |
| 4 | [f31e3bfb.txt](baseline/f31e3bfb-6a01-4d99-a25e-746e4c393cef.txt) | 40592 | 625 | 39495 | 472 | 3.2743 |

#### This PR (`5f0d844`)
| # | Log | Train time (ms) | Pre-`s25` (ms) | Loop `s25→s1194` (ms) | Post-1194 tail (ms) | Val loss |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [b0a678ac.txt](this_pr/b0a678ac-792d-4fd7-a468-31b1a9ed19da.txt) | 39604 | 442 | 38995 | 167 | 3.2748 |
| 2 | [4bee1025.txt](this_pr/4bee1025-da69-4409-84bc-b5faa2c86b00.txt) | 39802 | 643 | 38995 | 164 | 3.2751 |
| 3 | [835255f6.txt](this_pr/835255f6-9748-44ba-a301-fd8b39f5ff79.txt) | 39582 | 423 | 38991 | 168 | 3.2778 |
| 4 | [0f1d50e0.txt](this_pr/0f1d50e0-ac90-456a-b576-c32d77a19ee6.txt) | 39571 | 414 | 38994 | 163 | 3.2779 |
| 5 | [025ee0b6.txt](this_pr/025ee0b6-ae79-44e8-9dd9-dcf919c42d4b.txt) | 39576 | 416 | 38992 | 168 | 3.2762 |
| 6 | [71369242.txt](this_pr/71369242-d9ff-4558-b987-bf188c97746f.txt) | 39869 | 696 | 39006 | 167 | 3.2757 |
| 7 | [11d20df1.txt](this_pr/11d20df1-300d-42f9-8a9b-a986d3d70d51.txt) | 39716 | 576 | 38976 | 164 | 3.2727 |
| 8 | [1bf7ac27.txt](this_pr/1bf7ac27-b8b0-496b-b94e-5f618ac3d233.txt) | 39574 | 414 | 38997 | 163 | 3.2736 |

## Changes

- **FP8 MLP epilogue (`track_1_short/perf/kernels/mlp.py`).** Folds `dequant_scale / sqrt(post_scale)` (FP8 forward, when `not STORE_PRE and not STORE_POST_BF`) and `2 * dequant_scale * sqrt(post_scale) / dpre_scale` (FP8 backward) into a single pre-loop per-CTA scalar, quantizing directly from FP32 to FP8 without intermediate BF16 roundtrips and rescaling only the scalar tile amax. Requires `dequant_scale, post_scale, dpre_scale > 0` (guaranteed by the existing delayed-scale floors in `track_1_short/model/gpt.py:908-909,918-919`). Raises default `num_stages` from `3` to `4` for forward configs emitting FP8 or transposed outputs (keeping the existing `OutOfResources` fallback).
  - Standalone H100 microbenchmarks (`M ∈ {16384, 32768, 49152}`, `N = 2816`, `K = 768`): forward 4.3–6.1% faster, backward 7.7–8.8% faster. On `(49152, 2816, 768)` backward, skipping the BF16 roundtrip flips ~1.55% of FP8 outputs by 1 ULP.

- **Overlapped final validation (`track_1_short/data.py`, `track_1_short/ngram_table.py`, `train_gpt.py`).** Reads only the required `val_tokens + 1` tokens (21 MB instead of the 191 MB shard) and prepares batches, n-gram row IDs, sorted `int32` want lists, and owner cuts on a single background CPU worker started at `total_steps - 60` (created lazily after the canonical-mask fork and shut down after validation). Uploads batches via `PinnedBatchStaging` at `total_steps - 4` (5 of 16 slots alongside the remaining 4 training steps). Pipelines all 5 validation batches' row-ID `all_to_all_single` exchanges via shared `_exchange_eval_pulls()`.

- **Canonical mask scheduling (`track_1_short/canonical_mask.py`, `train_gpt.py`).** Moves `canon_mask_builder.start()` (`os.fork()`) from step 0 (empty GPU queue) to `step = 660` (leaving ~18 s before `total_steps - 24` for the ~3–4 s build), then overlaps H2D (`total_steps - 24`), async `dist.broadcast`, and on-clock worker `cudaHostUnregister` (`total_steps - 14`, queued behind val-prep on the single-worker pool). `model.canon_mask` is read only by validation.

- **Tail averaging (`track_1_short/tail_average.py`).** Computes squared Frobenius norms on each rank's disjoint 1/8 shard via `torch.linalg.vector_norm(..., dtype=torch.float32).square()`, reduces a 10-float tensor with one `all_reduce(SUM)`, rescales shards in place, and enqueues all `all_gather_into_tensor(..., async_op=True)` calls before waiting.

- **Prefix-table collective warmup (`train_gpt.py`).** Warms up the `int64 MAX` NCCL `all_reduce` kernel during the existing off-clock warmup section on the dummy `-1` `prefix_table` (a value no-op across identical buffers); the actual prefix-table construction and `all_reduce(MAX)` remain inside the timed loop.

## Correctness and timing

- **Validation data equivalence:** The validation token stream is unchanged; `prepare_val_batches_cpu()` was verified bit-identical to `val_loader()` across all 8 ranks × 5 batches (inputs, targets, `cu_seqlens`, `ngram_ids`, sorted `int32` wants, and owner cuts), and returns `None` to fall back to `val_loader()` if `val_tokens + 1 >= shard_len`.
- **Fallback guard:** Overlapped final-val prep and mask transfer are enabled only when `val_loss_every == 0` and `total_steps >= 120`, keeping the original synchronous path for intermediate validations and short schedules.
- **Timing boundaries:** Canonical-mask fork/build/H2D/broadcast/host-unregister, validation reading/prep/upload, n-gram pulls, and tail averaging all start and join inside `[t0, synchronize)` (only the dummy `int64 MAX` collective warmup is off-clock, alongside existing kernel/graph warmups).
- **Numerics:** Removing the intermediate BF16 rounding in `linear_relu_square_kernel` and switching to shard-local norm reduction change rounding/summation order; unseeded validation loss results at `5f0d844` are reported above.

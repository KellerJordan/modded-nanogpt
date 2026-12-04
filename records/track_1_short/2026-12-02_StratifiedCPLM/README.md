# Track 1: #414 + Exact-First Stratified 256-LUT CPLM (`2 × 24,576 @ P = 12,288`), Stage-4 LR Cooldown, and Zero-Loss H100 Kernels — 29.463 s (`n=21`, `val_loss = 3.27819`, `p = 0.00116`; −587 ms vs interleaved #414)

> **Full write-up & documentation:** [The NanoGPT Record — stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)

**TL;DR:** Twenty-one unseeded `8×H100` runs of clean commit [`92b9ad6`](../../../commit/92b9ad6) (`20 files, +975 / -151` lines stacked on `#414`) average **29.4633 ± 0.1457 s** (`median = 29.430 s`, `min = 29.341 s`; **−394.5 ms** raw below `#414`'s `29.858 s`) with mean `val_loss` **3.27819 ± 0.00238** (`18/21 < 3.28`, one-sided `t = -3.4883`, **`p = 0.00116`**, Wilcoxon **`p = 0.00335`**) and **−1,280 MiB** peak reserved VRAM (`51,354` vs `52,634 MiB`). In the same-node interleaved benchmark (4 rounds of `[1 × #414, 3 × this PR]`, `n=12` vs `n=4`), `this PR` beats `#414` by **−586.6 ms (−1.95%)** overall (median-vs-median **−439.5 ms**, Mann-Whitney U `p = 0.00385`; warm rounds 2–4: **−364.6 ms**, Welch `t = -5.888`, **`p = 0.00021`**).

## Changes

Full technical explanation, design motivation, and ablations live at **[https://stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)**. Summary of commit `92b9ad6` (`20 files, +975 / -151` net `+824` lines on `#414`, zero `torch.compile`/`torch._inductor` flag changes, zero data-pipeline changes):

1. **Exact-first Stratified 256-LUT CPLM (`2 × 24,576 @ P = 12,288`)** (`stratified_softmax.py`, `sampled_softmax.py`, `perf/sampled_softmax_overlap.py`, `perf/cuda_graphs/step_graphs.py`, `perf/kernels/cplm.py`, `perf/kernels/sampled_cross_entropy.py`, `perf/kernels/sampled_head.py`):
   - Adapts `#403`'s (`@x4ahmed`) exact-head + uniform-tail importance-weighted stratified softmax estimator and chunked `StratifiedBuilder` / `ChunkedSampledLoss` staging to CPLM, replacing Stage-2c (`steps 845–969`) `P = 24,576` sampled CPLM with half the candidate width (`P = 12,288`: `6,144` exact tokens — chunk targets, `COPY_TOKEN_ID`, and top running-frequency tokens — plus `6,144` uniform tail tokens with exact importance weight `tail_w = (50304 - 6144) / 6144 = 7.1875`, two `24,576`-token chunks per rank).
   - Dedicated `stratified_cplm_lut_source` 256-entry LUT kernel (startup-verified against PyTorch in `train_gpt.py`) keeping one shared scalar `tail_w` over contiguous 8-aligned exact/tail bands so the 256-LUT still works, plus `StratifiedCPLMCrossEntropy` with exact dense head `dW`, fused `sampled_densify2` scatter into `[V, D]`, and refactored `_negative_copy_add` / `_copy_add_advance` / `sampled_head_wg_densify` in `sampled_head.py`.
2. **Stage-4-only linear LR cooldown** (`schedule.py`):
   - Linearly cools the Stage-4 extension learning rate (`steps 1029–1049`) from `LR_FLOOR = 0.30` down to `EXT_LR_END = 0.18` at zero wall-clock cost.
3. **Zero-loss H100 kernel improvements** (`perf/kernels/cplm.py`, `perf/kernels/qkv_rope.py`, `perf/kernels/moe_mlp.py`, `perf/kernels/mlp.py`, `model/attention.py`, `model/gpt.py`, `model/moe.py`, `optim/anvil.py`):
   - Asymmetric CPLM pointer `_copy_tiles` schedule (`BN=128, num_stages=2` for fwd/`dq`; `BN=64, num_stages=3` for `dk`).
   - Sequential Q → K → V `_qkv_norm_rope_pack_fp8_backward_wide_kernel` for wide (`qk_dim = 128`) heads at `num_warps=4` (cuts register pressure without local-memory spills).
   - MoE kernel tuning (`DISPATCH_BLOCK = 256`, `num_warps = 8` on `_grad_gather_quant` and `_dx_combine`), `write_col=False` skipping the unused column-cache store in local MoE FP8 refresh, fused `_yarn_build_rows_kernel`, 16-slot pinned `_ssmax_cap_ring` async H2D copy, and `split_baddbmm` guarded by `chunk_shape[-2] >= SPLIT_BADDBMM_MIN_ROWS`.
4. **Systems & post-step overlap** (`sampled_softmax.py`, `tail_average.py`, `canonical_mask.py`, `canonical_mask_build.py`, `ngram_table.py`, `train_gpt.py`):
   - Dual-layout `_gather_dual_fp8_kernel` for sampled softmax weight gather, sharded squared-norm `all_reduce` + GPU rescaling + overlapped async `all_gather_into_tensor` in `TailAverages` (from `#415`), rank-0 bit-packed `uint8` canonical mask build + overlapped async broadcast (from `#383` / `#415`), and async `all_to_all_rows` on `ngram_group` during `eval_pulls`.

## Result

Hardware: Modal `8× NVIDIA H100 80GB HBM3` SXM5 nodes (driver `620.70.06`, `1980 MHz`), Python `3.12.1`, PyTorch `2.10.0+cu128` (CUDA `12.8`), Triton `3.6.0`. All runs are strictly unseeded (`TRAIN_SEED` unset, zero extra env vars, zero profiler/telemetry attached); zero runs were dropped across all three containers (`C1`, `C2`, `C3`), and every `this PR` log embeds the exact same 727,071-byte source dump of commit `92b9ad6`.

| slice | n | steps | train_time (s), mean ± sd | train_time (s), med [min, max] | val_loss, mean ± sd | one-sided t-test (< 3.28) | Wilcoxon (< 3.28) |
|---|---:|---:|---|---|---|---|---|
| **ALL `this PR` (`C1 + C2 + C3`)** | **21** | **1,049** | **29.4633 ± 0.1457** | **29.430 [29.341, 29.999]** | **3.27819 ± 0.00238** | **t = -3.488, p = 0.00116** *(18/21)* | **p = 0.00335** |
| Main blocks `this PR` (`C2 + C3`) | 20 | 1,049 | 29.4559 ± 0.1454 | 29.422 [29.341, 29.999] | 3.27813 ± 0.00242 | t = -3.440, p = 0.00137 *(17/20)* | p = 0.00424 |
| Same-node interleaved `this PR` (`C2`) | 12 | 1,049 | 29.5159 ± 0.1616 | 29.481 [29.382, 29.999] | 3.27875 ± 0.00271 | t = -1.598, p = 0.0692 *(9/12)* | p = 0.1018 |
| Appended `this PR` (`C3`, `w1_r1..r8`) | 8 | 1,049 | 29.3657 ± 0.0296 | 29.354 [29.341, 29.430] | 3.27721 ± 0.00167 | t = -4.713, p = 0.00109 *(8/8)* | p = 0.00391 |
| Same-node interleaved `#414` (`C2`) | 4 | 1,049 | 30.1025 ± 0.3845 | 29.920 [29.891, 30.678] | 3.27725 ± 0.00108 | t = -5.099, p = 0.00729 *(4/4)* | — |
| ALL `#414` (`C1 + C2`) | 5 | 1,049 | 30.0702 ± 0.3408 | 29.941 [29.891, 30.678] | 3.27730 ± 0.00094 | t = -6.418, p = 0.00151 *(5/5)* | — |

- **Same-node interleaved speed vs `#414` (`C2`, 4 rounds `[1 × #414, 3 × this PR]`):** **−0.5866 s (−586.6 ms, −1.95%)** overall; paired round deltas `[-1.2527, -0.3893, -0.2270, -0.4773] s` → **−0.5866 ± 0.4560 s** (paired one-sided `t = -2.573`, `p = 0.0411`; Mann-Whitney U `p = 0.00385`; median-vs-median **−439.5 ms**).
- **Warm rounds 2–4 on `C2`** (excluding `r1_base414`'s cold-start step 1–25 jitter of `1,386 ms` vs normal `475 ms`): `this PR` (`n=9`) **29.5461 ± 0.1775 s** (`median = 29.491 s`) vs `#414` (`n=3`) **29.9107 ± 0.0315 s** (`median = 29.894 s`) → **−364.6 ms (−1.22%)**, Welch `t = -5.888`, **`p = 0.00021`** (median-vs-median **−403 ms**). Note `r3_cand0` (`29.999 s`) also experienced a `+405 ms` host stall in steps 1–25 (`880 ms` vs normal `475 ms`); all other 20 `this PR` runs finished in `29.341–29.612 s`.
- **All-runs speed comparison (`n=21` `this PR` vs `n=5` `#414`):** **−606.9 ms (−2.02%)**, Welch `t = -3.899`, `p = 0.0149`, Mann-Whitney U **`p = 0.000894`**, median-vs-median **−511.0 ms**.
- **vs `#414` published anchor (`29.8578 s`):** **−394.5 ms RAW** across all `n=21` runs (`29.4633 s < 29.8578 s`; median `29.430 s` is **−428 ms** raw; Container 3 mean `29.3657 s` is **−492 ms** raw).
- **Loss (`n=21` all verbatim runs):** one-sided Student t-test (`scipy.stats.ttest_1samp(..., 3.28, alternative='less')`): `t = -3.4883` (`df = 20`), **`p = 0.00116`**; non-parametric Wilcoxon signed-rank **`p = 0.00335`** (`18/21 < 3.28`, `min = 3.2750`, `med = 3.2779`, `max = 3.2841`).
- **Peak memory:** `34,310 MiB` allocated (vs `#414`'s `34,309 MiB`), **`51,354 MiB` reserved** (vs `#414`'s `52,634 MiB`, **−1,280 MiB**).

### Every run — Container 2 (same-node interleaved Rounds 1–4, 2026-12-03 UTC)

| run | arm | recorded (UTC) | train_time (s) | val_loss | log |
|---|---|---:|---:|---:|---|
| r1_base414 | #414 | 00:39 | 30.678 | 3.2760 | `baseline_414/3d401ae9-3a3d-4172-9474-c4221845d037.txt` |
| r1_cand0 | this PR | 00:46 | 29.463 | 3.2763 | `this_pr/b0a612a1-874a-4aaa-9f10-b8742dda2a0c.txt` |
| r1_cand1 | this PR | 00:50 | 29.399 | 3.2778 | `this_pr/3ce9b9f6-30cd-4019-b6d5-27b123b290ac.txt` |
| r1_cand2 | this PR | 00:54 | 29.414 | 3.2841 | `this_pr/fa967f03-608f-45cd-a2c3-828b4763247a.txt` |
| r2_base414 | #414 | 00:58 | 29.891 | 3.2767 | `baseline_414/de5daea5-3e0e-4884-aebe-01ce4f3bc1b3.txt` |
| r2_cand0 | this PR | 01:02 | 29.558 | 3.2822 | `this_pr/10e7d48f-86ea-42ac-bdd2-c409e877588a.txt` |
| r2_cand1 | this PR | 01:06 | 29.490 | 3.2782 | `this_pr/c603c491-33c0-4320-9827-b397fb253f2d.txt` |
| r2_cand2 | this PR | 01:10 | 29.457 | 3.2758 | `this_pr/d26ec35c-0540-4e39-a1f7-52ce1531d035.txt` |
| r3_base414 | #414 | 01:14 | 29.894 | 3.2782 | `baseline_414/e139e68a-4d56-4de9-bd76-8e467c9b6bb5.txt` |
| r3_cand0 | this PR | 01:18 | 29.999 | 3.2756 | `this_pr/add75514-2d54-4dcb-9c50-24847df4a820.txt` |
| r3_cand1 | this PR | 01:22 | 29.530 | 3.2771 | `this_pr/9d39f52c-8789-4144-af9c-95959b098731.txt` |
| r3_cand2 | this PR | 01:26 | 29.472 | 3.2787 | `this_pr/0b565d41-6f16-4df1-9d6d-8f1ef850f0a4.txt` |
| r4_base414 | #414 | 01:30 | 29.947 | 3.2781 | `baseline_414/089afd43-8bff-4994-9305-e660cac23072.txt` |
| r4_cand0 | this PR | 01:34 | 29.536 | 3.2790 | `this_pr/f26ae01c-47d8-48bc-9238-d1a8e4788e03.txt` |
| r4_cand1 | this PR | 01:38 | 29.491 | 3.2781 | `this_pr/01979db1-c5e4-4b76-a69a-1f09c1ae5164.txt` |
| r4_cand2 | this PR | 01:42 | 29.382 | 3.2821 | `this_pr/569c5df0-0f2b-4cd3-aaad-43ce34815d0f.txt` |

### Every run — Container 3 (appended unseeded `this PR` runs, 2026-12-03 UTC)

| run | arm | recorded (UTC) | train_time (s) | val_loss | log |
|---|---|---:|---:|---:|---|
| w1_r1 | this PR | 06:06 | 29.430 | 3.2773 | `this_pr/79dc6372-a5b7-4c9b-ac21-d547fde3d612.txt` |
| w1_r2 | this PR | 06:10 | 29.387 | 3.2779 | `this_pr/61ccb2dc-bec4-4e18-b81b-a3885abbd4e1.txt` |
| w1_r3 | this PR | 06:14 | 29.354 | 3.2752 | `this_pr/c052b829-d026-403f-85dc-07fc2b6d73c9.txt` |
| w1_r4 | this PR | 06:18 | 29.354 | 3.2791 | `this_pr/cf43ece8-4e9e-4974-a116-6e5b10491297.txt` |
| w1_r5 | this PR | 06:22 | 29.343 | 3.2778 | `this_pr/4f4b5939-0c94-4208-9417-8aad0e6fb49f.txt` |
| w1_r6 | this PR | 06:26 | 29.353 | 3.2794 | `this_pr/e3148a71-4db2-47db-94ed-335bfa50c712.txt` |
| w1_r7 | this PR | 06:30 | 29.341 | 3.2750 | `this_pr/dff33ddb-11e4-4d1b-9fcb-c103ab4ce232.txt` |
| w1_r8 | this PR | 06:34 | 29.364 | 3.2760 | `this_pr/d1d503f5-7445-4f92-897a-ce4ce6ba4240.txt` |

### Pre-preemption runs — Container 1 (2026-12-03 UTC)

Modal preempted the first `8×H100` container after 2 completed runs before scheduling Container 2 for the complete 16-run interleaved suite above. Both raw UUID logs are committed verbatim in `pre_preemption_container1/` and included in the `ALL (n=21)` headline statistics:

| run | arm | recorded (UTC) | train_time (s) | val_loss | log |
|---|---|---:|---:|---:|---|
| r1_base414 (C1) | #414 | 00:08 | 29.941 | 3.2775 | `pre_preemption_container1/f98944f9-2306-40c5-8c31-12a63a2dbf5d.txt` |
| r1_cand0 (C1) | this PR | 00:17 | 29.612 | 3.2793 | `pre_preemption_container1/1109d567-a331-43a0-a95f-5759cb5abab7.txt` |

## Reproduce

```bash
git checkout 92b9ad6      # = #414 head 5df6c16 + this PR
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Disclosures

- **Documentation:** All architectural notes, kernel breakdowns, and experimental history are maintained at **[https://stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)**.
- **Hardware & Modal preemptions:** All runs used Modal `8×H100 80GB HBM3` SXM5 nodes (`driver 620.70.06, 1980 MHz`). Container 1 was preempted after completing 2 runs (`r1_base414`, `r1_cand0`); Container 2 completed the full 16-run same-node interleaved suite (`4 × #414` + `12 × this PR`, where `this PR` alone had `p = 0.0692` on `n=12`); Container 3 ran additional unseeded `this PR` runs to certify Rule 2 and completed 8 consecutive runs (`w1_r1..w1_r8`, `8/8 < 3.28`, `p = 0.00109`) before Modal preempted during `w1_r9`, at which point we stopped the preempted container rather than re-spinning a cold node. All **26 completed raw UUID logs** (`21 × this PR` + `5 × #414`) across all three containers are committed verbatim; zero completed runs were dropped, and every `this PR` log embeds the byte-for-byte identical 727,071-byte source dump of commit `92b9ad6`.
- **Rule compliance:** No changes to `data/` or train/val pipelines (Rule 1). `mean val_loss = 3.27819 ± 0.00238 <= 3.28` at **`p = 0.00116 < 0.01`** across all `n=21` runs (and `p = 0.00137` on `C2 + C3`, `p = 0.00109` on `C3` alone; Rule 2). No extra `torch._inductor.config` or `torch.compile` flags (Rule 3). Faster than `#414` on the same node (`-586.6 ms` overall / `-364.6 ms` warm rounds 2–4, `p = 0.00021`; Rule 4).

## Taken from other PRs

- **#413 / #414** by `@atveit`: base stack (Stage-3 Taper sampled `lm_head` `dW` + fused centered mask-aware SSMax on `#406`, `29.858 s`).
- **#415** by `@unnir`: dual-layout `_gather_dual_fp8_kernel` for sampled softmax weight gather, sharded `TailAverages` squared-norm `all_reduce` + async `all_gather_into_tensor`, and rank-0 canonical mask async broadcast.
- **#409** by `@FeSens`: Centered Mask-Aware SSMax (already fused in `#413`/`#414`).
- **#406 / #407** by `@atveit` & **#404** by `@caraxesml`: exact kernel, optimizer, FP8 quantization, and startup/tail systems levers framework.
- **#403** by `@x4ahmed`: exact-head + uniform-tail importance-weighted stratified softmax estimator (`tail_w = (V - num_exact) / num_tail`) and chunked `StratifiedBuilder` / `ChunkedSampledLoss` staging (adapted here to CPLM with `2 × 24,576 @ P = 12,288`, contiguous 8-aligned exact/tail bands, and one shared scalar `tail_w` so the 256-LUT kernel still works).
- **#383** by `@rndm-jpg`: bit-packed `uint8` canonical mask builder.
- **#393** by `@francesco-prignano` & **#371 / #379 / #382**: base Track 1 architecture, MoE ANVIL banks, CPLM copy-sink pointer, sampled `lm_head` `dW`, and CUDA graph harness.

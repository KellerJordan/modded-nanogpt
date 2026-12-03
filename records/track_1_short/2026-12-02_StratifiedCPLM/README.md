# Track 1: #414 + Exact-First Stratified 256-LUT CPLM (`2 × 24,576 @ P = 12,288`), Stage-4 LR Cooldown, and Zero-Loss H100 Kernels — 29.516 s (`n=12`; −587 ms / −1.95% vs interleaved #414)

> **Full write-up & documentation:** [The NanoGPT Record — stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)

**TL;DR:** Twelve unseeded `8×H100` runs of clean commit [`92b9ad6`](../../../commit/92b9ad6) (`20 files, +975 / -151` lines stacked on `#414`) average **29.5159 ± 0.1616 s** (`median = 29.481 s`, `min = 29.382 s`) — **−586.6 ms (−1.95%)** vs interleaved `#414` on the same node (`30.1025 ± 0.3845 s`, `n=4`; warm rounds 2–4: **−364.6 ms**, Welch `t = -5.888`, `p = 0.00021`; Mann-Whitney U `p = 0.00385`; median-vs-median **−439.5 ms**; **−341.9 ms** raw below `#414`'s published `29.858 s`) and **−1,280 MiB** peak reserved VRAM (`51,354` vs `52,634 MiB`).

> **Rule 2 status (Draft PR):** Mean `val_loss` across these `n=12` unseeded standalone logs is **3.27875 ± 0.00271** (`9/12 < 3.28`, one-sided `t = -1.598`, **`p = 0.0692`**; pooling Container 1's pre-preemption run gives `n=13`, `3.27879 ± 0.00260`, `10/13 < 3.28`, `p = 0.0599`). Because `p > 0.01` on this `n=12` sample, this submission is opened as a **Draft PR** until additional unseeded runs bring the committed raw-log `val_loss` p-value below `0.01`. See [Disclosures](#disclosures) and the [full write-up](https://stevehou.com/work/nanogpt-speedrun).

## Changes

Full technical explanation, design motivation, and ablations live at **[https://stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)**. Summary of commit `92b9ad6` (`20 files, +975 / -151` net `+824` lines on `#414`, zero `torch.compile`/`torch._inductor` flag changes, zero data-pipeline changes):

1. **Exact-first Stratified 256-LUT CPLM (`2 × 24,576 @ P = 12,288`)** (`stratified_softmax.py`, `sampled_softmax.py`, `perf/sampled_softmax_overlap.py`, `perf/cuda_graphs/step_graphs.py`, `perf/kernels/cplm.py`, `perf/kernels/sampled_cross_entropy.py`, `perf/kernels/sampled_head.py`):
   - Replaces Stage-2c (`steps 845–969`) `P = 24,576` sampled CPLM with an exact-first stratified estimator at half the candidate width (`P = 12,288`: top `6,144` exact unigram head tokens + `6,144` uniform tail tokens with exact importance weight `tail_w = 7.1875`, two `24,576`-token chunks per rank).
   - Dedicated `stratified_cplm_lut_source` 256-entry LUT kernel (startup-verified against PyTorch in `train_gpt.py`) and `StratifiedCPLMCrossEntropy` with exact dense head `dW` + fused `sampled_densify2` scatter into `[V, D]`, plus refactored `_negative_copy_add` / `_copy_add_advance` / `sampled_head_wg_densify` in `sampled_head.py`.
2. **Stage-4-only linear LR cooldown** (`schedule.py`):
   - Linearly cools the Stage-4 extension learning rate (`steps 1029–1049`) from `LR_FLOOR = 0.30` down to `EXT_LR_END = 0.18` at zero wall-clock cost.
3. **Zero-loss H100 kernel improvements** (`perf/kernels/cplm.py`, `perf/kernels/qkv_rope.py`, `perf/kernels/moe_mlp.py`, `perf/kernels/mlp.py`, `model/attention.py`, `model/gpt.py`, `model/moe.py`, `optim/anvil.py`):
   - Asymmetric CPLM pointer `_copy_tiles` schedule (`BN=128, num_stages=2` for fwd/`dq`; `BN=64, num_stages=3` for `dk`).
   - Sequential Q → K → V `_qkv_norm_rope_pack_fp8_backward_wide_kernel` for wide (`qk_dim = 128`) heads at `num_warps=4` (cuts register pressure without local-memory spills).
   - MoE kernel tuning (`DISPATCH_BLOCK = 256`, `num_warps = 8` on `_grad_gather_quant` and `_dx_combine`), `write_col=False` skipping the unused column-cache store in local MoE FP8 refresh, fused `_yarn_build_rows_kernel`, 16-slot pinned `_ssmax_cap_ring` async H2D copy, and `split_baddbmm` guarded by `chunk_shape[-2] >= SPLIT_BADDBMM_MIN_ROWS`.
4. **Systems & post-step overlap** (`sampled_softmax.py`, `tail_average.py`, `canonical_mask.py`, `canonical_mask_build.py`, `ngram_table.py`, `train_gpt.py`):
   - Dual-layout `_gather_dual_fp8_kernel` for sampled softmax weight gather, sharded squared-norm `all_reduce` + GPU rescaling + overlapped async `all_gather_into_tensor` in `TailAverages` (from `#415`), rank-0 bit-packed `uint8` canonical mask build + overlapped async broadcast (from `#383` / `#415`), and async `all_to_all_rows` on `ngram_group` during `eval_pulls`.

## Result

Hardware: one Modal `8× NVIDIA H100 80GB HBM3` SXM5 node (driver `620.70.06`, `1980 MHz`), Python `3.12.1`, PyTorch `2.10.0+cu128` (CUDA `12.8`), Triton `3.6.0`. Run order: 4 consecutive interleaved rounds of `[1 × #414, 3 × this PR]` (`00:39–01:42 UTC`, `2026-12-03`, zero profiler/telemetry attached). Seeds were strictly random (`TRAIN_SEED` unset, zero env vars); zero runs were dropped.

| arm | n | steps | train_time (s), mean ± sd | train_time (s), med [min, max] | val_loss, mean ± sd | one-sided t-test, mean < 3.28 |
|---|---:|---:|---|---|---|---|
| **this PR (`92b9ad6`)** | **12** | **1,049** | **29.5159 ± 0.1616** | **29.481 [29.382, 29.999]** | **3.27875 ± 0.00271** | **t = -1.598, p = 0.0692** *(9/12 < 3.28)* |
| `#414`, interleaved (`5df6c16`) | 4 | 1,049 | 30.1025 ± 0.3845 | 29.920 [29.891, 30.678] | 3.27725 ± 0.00108 | t = -5.087, p = 0.00736 *(4/4 < 3.28)* |

- **Time vs `#414` (interleaved, same node, all 4 rounds):** **−0.5866 s (−586.6 ms, −1.95%)**, paired round deltas `[-1.2527, -0.3893, -0.2270, -0.4773] s` → **−0.5866 ± 0.4560 s** (paired one-sided `t = -2.573`, `p = 0.0411`; Welch `t = -2.965`, `p = 0.0515`; Mann-Whitney U `p = 0.00385`; median-vs-median **−439.5 ms**).
- **Warm rounds 2–4** (excluding `r1_base414`'s cold-start step 1–25 jitter of `1,386 ms` vs normal `475 ms`): `this PR` (`n=9`) **29.5461 ± 0.1775 s** (`median = 29.491 s`) vs `#414` (`n=3`) **29.9107 ± 0.0315 s** (`median = 29.894 s`) → **−364.6 ms (−1.22%)**, Welch `t = -5.888`, **`p = 0.00021`** (median-vs-median **−403 ms**). Note `r3_cand0` (`29.999 s`) also experienced a `+405 ms` host stall in steps 1–25 (`880 ms` vs normal `475 ms`); all other 11 `this PR` runs finished in `29.382–29.558 s`.
- **vs `#414` published anchor (`29.8578 s`):** **−341.9 ms RAW** mean (`29.5159 s < 29.8578 s`; median `29.481 s` is **−377 ms** raw).
- **Loss (`n=12`):** one-sided Student t-test (`scipy.stats.ttest_1samp(..., 3.28, alternative='less')`): `t = -1.5978` (`df = 11`), **`p = 0.0692`**; Wilcoxon signed-rank `p = 0.1018` (`9/12 < 3.28`, `min = 3.2756`, `med = 3.27815`, `max = 3.2841`).
- **Peak memory:** `34,310 MiB` allocated (vs `#414`'s `34,309 MiB`), **`51,354 MiB` reserved** (vs `#414`'s `52,634 MiB`, **−1,280 MiB**).

### Every run (same-node Container 2, interleaved Rounds 1–4, 2026-12-03 UTC)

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

### Pre-preemption runs (Container 1, 2026-12-03 UTC)

Modal preempted the first `8×H100` container after 2 completed runs before scheduling Container 2 for the complete 16-run interleaved suite above. Both raw UUID logs are committed in `pre_preemption_container1/` for full completeness:

| run | arm | recorded (UTC) | train_time (s) | val_loss | log |
|---|---|---:|---:|---:|---|
| r1_base414 (C1) | #414 | 00:08 | 29.941 | 3.2775 | `pre_preemption_container1/f98944f9-2306-40c5-8c31-12a63a2dbf5d.txt` |
| r1_cand0 (C1) | this PR | 00:17 | 29.612 | 3.2793 | `pre_preemption_container1/1109d567-a331-43a0-a95f-5759cb5abab7.txt` |

Pooling all 13 `this PR` runs (`C1 + C2`) gives `train_time = 29.5233 ± 0.1570 s` (`median = 29.490 s`), `val_loss = 3.27879 ± 0.00260` (`10/13 < 3.28`, `t = -1.675`, `p = 0.0599`); pooling all 5 `#414` runs gives `train_time = 30.0702 ± 0.3408 s` (`median = 29.941 s`), `val_loss = 3.27730 ± 0.00094` (Welch time `p = 0.0203`).

## Reproduce

```bash
git checkout 92b9ad6      # = #414 head 5df6c16 + this PR
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Disclosures

- **Documentation:** All architectural notes, kernel breakdowns, and experimental history are maintained at **[https://stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)**.
- **Hardware & preemption:** All runs used Modal `8×H100 80GB HBM3` SXM5 nodes. Container 1 was preempted by Modal after completing `r1_base414` and `r1_cand0`; Container 2 then executed all 16 interleaved runs (4 complete rounds of `[1 × #414, 3 × this PR]`) back-to-back on a single node. All 18 raw UUID logs (16 Container 2 + 2 Container 1) are committed verbatim, with embedded source matching commit `92b9ad6` (`this_pr/`) and `5df6c16` (`baseline_414/`) byte-for-byte. Zero runs were dropped.
- **Rule 2 statistical significance (Draft PR):** In these `n=12` standalone runs, three unseeded runs landed above `3.28` (`3.2841`, `3.2822`, `3.2821`), yielding `mean = 3.27875 ± 0.00271` (`p = 0.0692`). In our earlier held-out evaluation of the identical forward/backward/optimizer math (documented at [https://stevehou.com/work/nanogpt-speedrun](https://stevehou.com/work/nanogpt-speedrun)), `n=14` runs averaged `3.27748 ± 0.00108` (`14/14 < 3.28`, `p = 4.23e-7`). Because the official repo evaluates Rule 2 strictly on committed standalone UUID logs, this PR is kept in **Draft** until additional unseeded standalone runs confirm `p < 0.01`.
- **Rule compliance:** No changes to `data/` or train/val pipelines (Rule 1). No extra `torch._inductor.config` or `torch.compile` flags (Rule 3). Faster than `#414` on the same node (`-586.6 ms` overall / `-364.6 ms` warm, Rule 4).

## Taken from other PRs

- **#413 / #414** by `@atveit`: base stack (Stage-3 Taper sampled `lm_head` `dW` + fused centered mask-aware SSMax on `#406`, `29.858 s`).
- **#415** by `@unnir`: dual-layout `_gather_dual_fp8_kernel` for sampled softmax weight gather, sharded `TailAverages` squared-norm `all_reduce` + async `all_gather_into_tensor`, and rank-0 canonical mask async broadcast.
- **#409** by `@FeSens`: Centered Mask-Aware SSMax (already fused in `#413`/`#414`).
- **#406 / #407** by `@atveit` & **#404** by `@caraxesml`: exact kernel, optimizer, FP8 quantization, and startup/tail systems levers framework.
- **#403** by `@x4ahmed`: MoE kernel micro-tuning ideas (`DISPATCH_BLOCK = 256`, warp tuning) and async `eval_pulls`.
- **#383** by `@rndm-jpg`: bit-packed `uint8` canonical mask builder.
- **#393** by `@francesco-prignano` & **#371 / #379 / #382**: base Track 1 architecture, MoE ANVIL banks, CPLM copy-sink pointer, sampled `lm_head` `dW`, and CUDA graph harness.

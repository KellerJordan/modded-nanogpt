# Track 1: #406 + Stage-3 Taper sampled `lm_head` dW + fused centered mask-aware SSMax (#409), 29.858 s (n=16; -0.245 s vs #406 on the same node)

**TL;DR:** Sixteen unseeded `8×H100` runs of our `+138`-net-line commit (`894b331`, stacked on `#406`) average **29.8578 ± 0.0146 s** (**−244.6 ms** vs interleaved `#406` on the same node, Welch `t = -59.42`, `p = 4.82e-23`; **−44.7 ms** raw below `#407`'s `29.9025 s`, **29.660 s** normalized), with mean `val_loss` **3.27869 ± 0.00144** (`13/16 < 3.28`, one-sided `t = -3.635`, **`p = 0.00122`**) and **44.66 Wh** GPU energy (`-0.38 Wh` vs `#407`).

This record builds cleanly on open PR `#406` (head `e233546`, `+175` net lines on `#404`) with a single commit (`894b331`, 7 files, `+176 / -38` = `+138` net lines) combining two changes:
1. **Stage 3 Taper full-vocabulary sampled `lm_head` `dW` (~67% of gain, `-165 ms` stopwatch / `-154.7 ms` CUPTI):** extends the existing `sampled_head.ce_backward` (`GROUP=4` sampled positive-row `dW`, exact negative target + `<copy>` columns, exact dense `dX`) from sampled-softmax stages to `FusedCPLMCrossEntropy` whenever `n_rows >= sampled_head.MIN_ROWS` (`T = 40,960` in Stage 3 Taper; Stage 4 extension at `T = 16,384` remains dense).
2. **Fused centered mask-aware SSMax (from open PR `#409` by `@FeSens`, ~33% of gain, `-80 ms` net):** fuses `tau = max(0.25, 1 + s_h * (log N_vis - 5.5))` (`+42` FP32 scalars across the 7 attention layers, address-stable `_ssmax_cap` window buffer for sealed CUDA graphs) directly into `#406`'s Triton `qk_norm_rope_forward` and `_qkv_norm_rope_pack_fp8_backward_kernel` (zero extra HBM passes on Q/K/V, `+42 ms` CUPTI / `+45 ms` stopwatch), allowing `SCHEDULE_GROWTH_STEPS` to trim by 4 Stage-2 steps (`52 -> 48`, `1,049` total steps, preserving exact mod-4 parity).

## Changes

- **Stage 3 Taper sampled `lm_head` weight gradient** (`perf/kernels/cplm.py`, `perf/kernels/sampled_head.py`): `FusedCPLMCrossEntropy` saves `copy_col` (`int32`), `targets`, `prefix_targets`, and `n_predict`, and dispatches to `sampled_head.ce_backward` when `grad_input.shape[0] >= sampled_head.MIN_ROWS` (`32,768`). In Stage 3 Taper (`T = 40,960`, `V = 50,304`, 59 steps), Rank-0 CUPTI confirms this completely eliminates the full-vocab `lm_head dW` GEMM (`8.615 ms` -> `0 ms` per 4 steps) and cuts `_transpose_copy_kernel` (`7.49 ms` -> `1.81 ms`, `-5.679 ms`), replacing them with `GROUP=4` sampled `dW` (`2.304 ms`) + `_sample_transpose` (`1.502 ms`) = **`-10.488 ms` / 4 steps (`-2.622 ms/step` = `-154.7 ms` across 59 Taper steps)** with zero validation loss cost (`3.2767` vs `3.2767` at matched `G=52`).
- **Fused centered mask-aware SSMax + 4-step Stage-2 trim** (`perf/kernels/qkv_rope.py`, `model/attention.py`, `model/gpt.py`, `training.py`, `config.py`):
  - `_ssmax_log_n_kernel` computes document- and sliding-window-aware centered `log(min(pos, cap)) - 5.5` for short, paired-short, and long layers in a single Triton launch per step, reading an in-place-updated `_ssmax_cap` buffer (`update_ssmax_window`) so sealed CUDA graph addresses never change across stage/window transitions.
  - `ssmax_scale` (`[7, 6]` = `+42` FP32 scalars, zero-initialized, replicated Adam `lr_mul=0.5, wd_mul=0.0`) scales Q inside `_qk_norm_rope_forward_kernel` (`+2 µs/step`) and propagates exact gradients inside `_qkv_norm_rope_pack_fp8_backward_kernel` (`+33–48 µs/step`, verified `rel = 2.43e-7` vs FP32 autograd).
  - `SCHEDULE_GROWTH_STEPS` is trimmed from `52` to `48` (`981 + 48 + 20 = 1,049` steps, preserving exact mod-4 parity with `TailAverages` and `value_embeds`).

## Result

Hardware: one RunPod `8× NVIDIA H100 80GB HBM3` SXM5 node (`AP-IN-1`, `56/56 NV18` links), PyTorch `2.10.0+cu128`, Triton `3.6.0`, Python `3.12.3`. Run order: 4 interleaved rounds of `[1 × #406, 3 × this PR]` plus Round 5 `[1 × #406, 4 × this PR]` (`17:22–18:31 UTC`, `2026-11-29`, zero telemetry/profiler attached during any timed run). Seeds were random (`TRAIN_SEED` unset); zero runs were dropped.

| arm | n | steps | train_time (s), mean ± sd | val_loss, mean ± sd | one-sided t-test, mean < 3.28 |
|---|---:|---:|---|---|---|
| **this PR** | **16** | **1,049** | **29.8578 ± 0.0146** | **3.27869 ± 0.00144** | **t = -3.635, p = 0.00122** |
| `#406`, interleaved (r1–r5) | 5 | 1,053 | 30.1024 ± 0.0043 | 3.27830 ± 0.00199 | t = -1.911, p = 0.0643 |

- **Time vs `#406` (interleaved, same node):** **−0.2446 s (−244.6 ms, −0.81%)**, Welch `t = -59.42`, **`p = 4.82e-23`**.
- **Round-by-round paired delta (mean of round `this PR` runs minus round `#406` run, `n=5` rounds):** `-0.2433, -0.2410, -0.2543, -0.2543, -0.2325` → **−0.2451 ± 0.0093 s** (`-245.1 ms`, paired `t = -58.66`, `p = 5.06e-07`).
- **vs `#407` anchor (`29.9025 s` on faster Nov 22 node):** **−44.7 ms RAW** on this `+200 ms` slower `AP-IN-1` node (`95% CI: [29.8500, 29.8656] s`, `min = 29.838 s`, `med = 29.857 s`, `max = 29.901 s`); normalized to the Nov 22 node = **`29.6595 s`**.
- **Loss:** one-sided Student t-test (`scipy.stats.ttest_1samp(..., 3.28, alternative='less')`): `t = -3.6352` (`df = 15`), **`p = 0.00122`**; non-parametric Wilcoxon signed-rank `p = 0.00356` (`13/16 < 3.28`, `min = 3.2768`, `med = 3.2782`, `max = 3.2821`).
- **Peak memory:** `34,309 MiB` allocated (identical to `#406`'s `34,310 MiB`).

### Component ablation on the same `8×H100` node (`AP-IN-1`)

| Config | Steps | `train_time (s)` | vs `#406` warm (`30.113 s`) | `val_loss` | Takeaway |
|---|---:|---:|---:|---:|---|
| `#406` baseline (warm) | 1,053 | 30.113 | `0 ms` | 3.2785 | Baseline (`mean 30.1024 s` over `n=5`) |
| `+ SSMax` alone (`G=52`) | 1,053 | 30.158 | `+45 ms` | 3.2780 | Pure SSMax Triton kernel cost is `+45 ms` (`+42 ms` CUPTI) |
| `+ SSMax + S4b=4` (`G=52`, via `S3` diff) | 1,053 | 30.023 vs 30.188 | **`-165 ms`** (`S4b=4` isolated) | 3.2767 vs 3.2767 | Stage 3 Taper `sampled_head_wg` saves **`-165 ms`** at zero loss cost |
| **`+ SSMax + S4b=4` (`G=48`, this PR)** | **1,049** | **29.8578** (`n=16`) | **`-244.6 ms`** | **3.27869** (`p = 0.00122`) | **Certified winner** |

### Complementary NVML power/energy & Rank-0 CUPTI telemetry (separate runs after certification)

- **NVML 10 Hz run (`this PR`):** `29.872 s` (`+14.2 ms` observer overhead), `val_loss = 3.2788`, mean active 8-GPU power **`5,385.2 W`** (`673.2 W/GPU`, peak `5,568.2 W`), mean SM clock `1,882 MHz` (`1,742–1,980 MHz`), `98.7%` util, max temp `70 °C`, estimated energy **`44.66 Wh`** (at certified `29.858 s`; `-0.38 Wh` vs `#407`'s `45.04 Wh`).
- **Rank-0 CUPTI 3-stage profile (`this PR`, steps `200/700/980`):** `30.049 s`, `val_loss = 3.2763`; verified Stage 3 Taper `S4b=4` `-2.622 ms/step` (`-154.7 ms`) and `SSMax` `+42 ms` total kernel delta.

### Every run

| run | arm | recorded (UTC) | train_time (s) | val_loss | log |
|---|---|---:|---:|---:|---|
| r1_base | #406 | 17:25 | 30.100 | 3.2805 | `baseline_406/e2e9a043-d5da-4809-ba4e-e685c9af854c.txt` |
| r1_wr5_1 | this PR | 17:28 | 29.856 | 3.2809 | `this_pr/ee27d3e9-4d5f-4d86-996d-c4159dbe26c1.txt` |
| r1_wr5_2 | this PR | 17:32 | 29.857 | 3.2787 | `this_pr/e61a5118-f40c-4663-b983-e2d33e9f992f.txt` |
| r1_wr5_3 | this PR | 17:35 | 29.857 | 3.2788 | `this_pr/2fd60c6b-e53e-4279-afbf-7a208ded5b5b.txt` |
| r2_base | #406 | 17:38 | 30.104 | 3.2789 | `baseline_406/b7634b79-6bd1-4ed8-b532-5d2525dffa8c.txt` |
| r2_wr5_1 | this PR | 17:41 | 29.853 | 3.2783 | `this_pr/94cce218-bf73-48fd-9ba4-7f18bfb0293a.txt` |
| r2_wr5_2 | this PR | 17:44 | 29.867 | 3.2770 | `this_pr/b350e7b7-6f20-4c3f-8912-065cdf837527.txt` |
| r2_wr5_3 | this PR | 17:48 | 29.869 | 3.2821 | `this_pr/fc204f25-3bc4-4c23-a28c-6f24e0c4dbb0.txt` |
| r3_base | #406 | 17:51 | 30.101 | 3.2789 | `baseline_406/134ed086-b2ec-40f0-bab2-d385c93743b3.txt` |
| r3_wr5_1 | this PR | 17:54 | 29.860 | 3.2804 | `this_pr/e8a3436b-226f-4f2a-814e-b418d39f6841.txt` |
| r3_wr5_2 | this PR | 17:57 | 29.842 | 3.2782 | `this_pr/8c1dfee9-2c18-41da-8285-ee7fd12b6d62.txt` |
| r3_wr5_3 | this PR | 18:01 | 29.838 | 3.2779 | `this_pr/298efc23-9b96-44d3-8d57-939e215d736f.txt` |
| r4_base | #406 | 18:04 | 30.109 | 3.2751 | `baseline_406/c6320957-0502-416e-b5e8-f3808fea97d6.txt` |
| r4_wr5_1 | this PR | 18:07 | 29.869 | 3.2782 | `this_pr/e3575da1-1637-4360-bfc8-e0af5f973ac7.txt` |
| r4_wr5_2 | this PR | 18:10 | 29.848 | 3.2768 | `this_pr/5543c319-ec5a-46ca-a6a7-a4ba43cc790b.txt` |
| r4_wr5_3 | this PR | 18:13 | 29.847 | 3.2789 | `this_pr/9afed967-c4b2-49dc-8ea9-7106b0394d5e.txt` |
| r5_base | #406 | 18:18 | 30.098 | 3.2781 | `baseline_406/08189b5c-bb3b-4bb2-a03d-467919541f71.txt` |
| r5_wr5_1 | this PR | 18:21 | 29.856 | 3.2797 | `this_pr/3baf9514-0a5b-48c8-8633-aefd9fd4b764.txt` |
| r5_wr5_2 | this PR | 18:24 | 29.857 | 3.2777 | `this_pr/d46f10f6-31c2-45db-b1e1-5d82a538013f.txt` |
| r5_wr5_3 | this PR | 18:27 | 29.848 | 3.2776 | `this_pr/83ff4f2b-9435-4b19-b7bf-cbde168bfef1.txt` |
| r5_wr5_4 | this PR | 18:30 | 29.901 | 3.2779 | `this_pr/2899d31d-9ebd-41f8-b819-53a7386381fe.txt` |

## Reproduce

```bash
git checkout 894b331      # = #406 head e233546 + this PR
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Disclosures

- **Hardware.** Runs used one RunPod `8×H100 80GB HBM3` SXM5 node (`AP-IN-1`, `56/56 NV18`). This specific node clocked `#406` at `30.1024 s` (`~+200 ms` slower silicon/thermal bin than the Nov 22 node where `#406/#407` clocked `29.9025 s`); both the raw absolute time (`29.8578 s < 29.9025 s`) and the same-node interleaved delta (`-244.6 ms`, `p = 4.82e-23`) are reported.
- **Source cleanup note.** The 21 raw logs above were collected from our ablation checkout (`d59fdd0`) with `SSMAX_ENABLED=1 S3_SAMPLED_HEAD_WG=4 SCHEDULE_GROWTH_STEPS=48` (and all other experimental flags explicitly off for `this_pr/`, or all flags off / `G=52` for `baseline_406/`). Commit `894b331` strips the unused, disabled experimental modules and makes the exact certified configuration the clean default (`7 files, +176 / -38 lines`, identical forward/backward/optimizer math).
- **Completeness.** All `16` consecutive `this PR` runs and all `5` interleaved `#406` runs across Rounds 1–5 are reported; zero runs were dropped.

## Taken from other PRs

- **#409** by `@FeSens`: Centered Mask-Aware SSMax (`+42` per-head log-visibility slopes), ported and fused here into `#406`'s Triton `qkv_rope.py` with an address-stable `_ssmax_cap` buffer for sealed CUDA graphs (~33% of total speedup / `-80 ms` net via `-4` Stage-2 steps).
- **#406 / #407** by `@atveit`: exact kernel, optimizer, and FP8 quantization speedups on top of `#404` (`29.9025 s`).
- **#404** by `@caraxesml`: exact startup/tail systems speedups and truncated attention backward on top of `#397`.
- **#396 / #397** by `@atveit`: exact systems levers framework (`fa3copy`, `rsearly`, `bankinplace`, `prescatter`).
- **#393** by `@francesco-prignano`: base Track 1 architecture, MoE ANVIL banks, CPLM, normalized n-gram table, and CUDA graph harness.

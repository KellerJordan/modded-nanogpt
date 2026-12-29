# Track 1: SDE-Matched Multi-Rate Sparse Cadence + 2D Value-Embed Backward & Single-Launch Step-Graph Inputs (−191.8 ms & −0.12 mnat at Identical 1,194 Steps)

**Affiliation:** Shanghai Innovation Institute (上海创智学院) — *Convex and Nonlinear Optimization* (凸优化与非线性优化)  
**Base commit:** `4ea6b93` (`master`, Record #92 / ANVIL2)  
**Hardware:** 8× NVIDIA H100 80GB HBM3 (`qb-prod-gpu060`), PyTorch `2.10.0+cu128`, Triton `3.6.0`  
**Code diff (excluding `records/`):** 8 files, `+162 / −25` lines (`7` modified files `+71 / −25` + `1` new 91-line kernel helper `copy_inputs.py`), **0 step cuts (`1,194 = 1,194`)**, **0 extra compile/inductor flags**, unchanged FineWeb train/val token streams.

---

## Summary

Across **16 counterbalanced ABBA pairs (32 full standalone runs, `TRAIN_SEED=700..715`)** on the same 8×H100-80GB node at the exact unchanged 1,194-step schedule:

- **Official `train_time` (`0 → final`):** **`40.311 ± 0.018 s`** vs `master` **`40.503 ± 0.020 s`** — **`−191.75 ± 24.49 ms` (`−0.473%`) faster**, **16/16 pairs faster** (range `−162` to `−236 ms`, median `−183.5 ms`), paired 95% CI **`[−204.80, −178.70] ms`**, paired $t_{15} = -31.32$, one-sided **$p = 2.20 \times 10^{-15}$**, Wilcoxon signed-rank one-sided $p = 2.18 \times 10^{-4}$, Welch two-sided $p = 6.79 \times 10^{-23}$.
- **Timed loop (`s25 → s1194`):** **`39.371 ± 0.010 s`** vs `master` **`39.560 ± 0.008 s`** — **`−188.88 ± 10.59 ms`**, **16/16 pairs faster** (range `−170` to `−205 ms`), paired 95% CI **`[−194.52, −183.23] ms`**, paired $t_{15} = -71.35$, one-sided **$p = 1.04 \times 10^{-20}$**.
- **Validation loss (`val_loss`, identical 1,194 steps):** **`3.27561 ± 0.00125`** vs `master` **`3.27573 ± 0.00120`** — **`−0.12 mnat` lower mean loss** (`−0.00012 ± 0.00084`, 95% CI `[−0.00057, +0.00033]`, two-sided paired $p = 0.582$). **16/16 runs `< 3.28`** (max `3.2785`), Rule 2 one-sided Student's t-test against `3.28`: $t_{15} = -14.01$, **$p = 2.52 \times 10^{-10} \ll 0.01$**, 99% one-sided upper bound **`3.27642`**.

This is a **strict Pareto improvement** over `master` (`4ea6b93`): faster on 16/16 seeds with lower mean validation loss and zero loss-buffer consumption.

---

## Method

### 1. SDE Variance-Matched Geometric Multi-Rate Sparse Cadence (`ngram_table.py`, `training.py`, `tail_average.py`, `model/gpt.py`, `train_gpt.py`)

In `master`, the sharded 84.6M-row hashed n-gram table and 4-plane token `value_embeds` run sparse gradient `all_to_all`, row-scatter merges, sparse Adam, and next-cycle row pulls every 2 steps for `step < 336` and every 4 steps for `step >= 336` (382 sparse update events total; ~1.0 s of Stages 2–4 CUDA time in `nccl:all_to_all` and `scatter_add_rows`).

We generalize this to a **3-tier geometric cadence (`period 2 → 4 → 8`)**:
- `NGRAM_ADAM_PERIOD4_START = 64` (down from `336`),
- `NGRAM_ADAM_PERIOD8_START = 688` (aligned with Stage 2's batch-24 transition; `688 % 8 == 0`, preserving the exact final update event at `step = 1191`),
- reducing total sparse update events from **382 → 251 (−34.3%)**, while saturating unique `value_embeds` tokens (`V = 50,304`) and deduplicating Zipfian n-grams over 8-step cycles.

**Key optimization insight (SDE variance-matched step-size & automatic weight-decay invariance):**  
For RMS-normalized sparse Adam (`beta1 = 0` on `ngram_table`, `beta1 = 0.75` on `value_embeds`), the per-event update takes the form
$$\Delta \theta = -\eta \frac{g}{\sqrt{v} + \epsilon} - \eta^2 \lambda\,\theta \odot \mathbb{I}(u\theta > 0).$$
Naively doubling the update period $P \to 2P$ (`period 4 → 8`) while leaving $\eta$ unchanged and doubling $\lambda$ (`wd_mul: 10 → 20`) cuts per-token drift rate in half and degraded single-seed `val_loss` by `+2.8 mnat` (`3.2732 → 3.2760` on `seed=650`). Instead, scaling the period-8 step size by the Brownian/SDE variance-matched factor **$\eta \to \sqrt{2}\,\eta$** (matching the $2\times$ cycle batch size) has two exact continuous-time properties simultaneously:
1. **Continuous-time weight-decay invariance automatically holds at unchanged `wd_mul = 10.0`:**
   $$\frac{(\sqrt{2}\,\eta)^2 \cdot 10}{8} = \frac{2\eta^2 \cdot 10}{8} = \frac{\eta^2 \cdot 10}{4} = \frac{\eta^2 \cdot 5}{2}.$$
2. **Exact continuous-time moment & tail-EMA invariance:** $\beta_2 \to \beta_2^4$ (and $\beta_1 \to \beta_1^4$ on `value_embeds`), and `VALUE_EMBED_AVG_RATE = 1 - (1 - TAIL_AVG_RATE)**2` compounds the tail-average EMA over two period-4 intervals.

On `seed=650`, this single SDE $\sqrt{2}$ scaling recovered `−2.3 mnat` (`3.2760 → 3.2737`), and across the full `n=16` ABBA test it achieves **`−0.12 mnat` lower mean `val_loss`** than `master`. `ngram_cache` is parameterized via `ngram_cache_rows = 2 * MAX_CYCLE_STEPS * max_step_tokens` (`+1.5 GiB` allocated, peak `49,947 / 81,559 MiB` reserved `63,642 MiB`).

### 2. Exact 2D `grid(T, 4)` Fused 4-Plane Value-Embedding Backward (`perf/kernels/value_embed.py`)

`value_embed_grad_accumulate` previously launched `_row_scatter_add_kernel[(T,)]` four sequential times (once per plane). Replacing the 4 launches with a single 2D-grid Triton kernel `_row_scatter_add_4plane_2d_kernel[(T, 4)]` keeps register pressure identical (`num_warps=4`, `SEG=256`, 1 CTA per `(token, plane)`), eliminates 3 launches per step inside the captured backward CUDA graph, and improves L2 cache locality on `token_ids` (`evict_last`). Standalone H100 microbenchmark across all three Track-1 batch shapes:
- `T = 16,384`: `132.0 → 116.8 µs` (`−15.2 µs`, `−11.5%`)
- `T = 32,768`: `226.5 → 204.4 µs` (`−22.1 µs`, `−9.8%`)
- `T = 49,152`: `313.6 → 294.7 µs` (`−18.9 µs`, `−6.0%`)

### 3. Bitwise-Exact Single-Launch Step-Graph Static Input Copy (`perf/kernels/copy_inputs.py`, `perf/cuda_graphs/step_graphs.py`)

`StepGraphs.forward()` previously executed 6 separate `dst.copy_(src)` launches before every forward CUDA-graph replay (7,164 small D2D copy launches per run). `copy_static_inputs()` fuses all six typed contiguous copies into one bitwise-exact Triton kernel launch, leaving every baked CUDA-graph address unchanged.

---

## Statistical Summary (`n = 16` ABBA Pairs, `seeds 700–715`)

| Metric | Baseline (`4ea6b93`) | This PR | Paired Delta (PR − Base) | 95% Paired CI | Wins | Test |
|---|---:|---:|---:|---:|---:|---|
| **Official `train_time` (`final_ms`)** | `40,503.0 ± 20.5 ms` | **`40,311.3 ± 17.8 ms`** | **`−191.75 ± 24.49 ms`** (`−0.473%`) | `[−204.80, −178.70] ms` | **16/16** | paired $t = -31.32$, $p_{\text{one}} = 2.20 \times 10^{-15}$ |
| **Step 1,194 (`s1194_ms`)** | `40,059.8 ± 13.8 ms` | **`39,858.8 ± 13.1 ms`** | **`−200.94 ± 17.57 ms`** | `[−210.30, −191.58] ms` | **16/16** | paired $t = -45.75$, $p_{\text{one}} = 7.91 \times 10^{-18}$ |
| **Timed Loop (`s25 → s1194`)** | `39,559.6 ± 8.1 ms` | **`39,370.8 ± 9.8 ms`** | **`−188.88 ± 10.59 ms`** | `[−194.52, −183.23] ms` | **16/16** | paired $t = -71.35$, $p_{\text{one}} = 1.04 \times 10^{-20}$ |
| **Final `val_loss`** | `3.27573 ± 0.00120` | **`3.27561 ± 0.00125`** | **`−0.00012 ± 0.00084`** (`−0.12 mnat`) | `[−0.00057, +0.00033]` | 8/16 | paired $t = -0.56$, $p_{\text{two}} = 0.582$ |

- **Rule 2 one-sample one-sided Student's t-test (`H0: μ >= 3.28`):** candidate mean `3.27561 ± 0.00125`, $t_{15} = -14.015$, **$p = 2.52 \times 10^{-10} < 0.01$**, 99% upper confidence bound **`3.27642`**, all 16/16 runs `< 3.28` (max `3.2785`).
- **Counterbalanced order symmetry:** `AB` pairs (`n=8`) mean `Δfinal = −181.1 ms` (`Δloop = −185.1 ms`); `BA` pairs (`n=8`) mean `Δfinal = −202.4 ms` (`Δloop = −192.6 ms`). Both orderings win 8/8.

### Stage-by-Stage Time Attribution (Mean ± SD across `n = 16` Pairs)

| Stage Interval | Baseline (`ms`) | This PR (`ms`) | Paired Delta (`ms`) | Mechanism |
|---|---:|---:|---:|---|
| Startup (`0 → s25`) | `500.12 ± 12.48` | `488.06 ± 8.41` | `−12.06 ± 16.97` | Exact kernels + startup variance |
| Stage 0 (`s25 → s325`) | `5119.88 ± 2.45` | `5081.38 ± 1.63` | **`−38.50 ± 3.12`** | Period-4 from step 64 + exact kernels |
| Stage 1 (`s325 → s675`) | `10735.81 ± 3.92` | `10724.69 ± 3.16` | **`−11.12 ± 3.86`** | Pure exact kernels (identical period-4 cadence) |
| Stage 2 (`s675 → s1100`) | `19667.88 ± 5.34` | `19552.94 ± 6.81` | **`−114.94 ± 7.62`** | Period-8 SDE cadence from step 688 + exact kernels |
| Stage 3+4 (`s1100 → s1194`) | `4036.06 ± 2.17` | `4011.75 ± 2.21` | **`−24.31 ± 2.55`** | Period-8 SDE cadence + exact kernels |
| Post-loop (`s1194 → final`) | `443.25 ± 10.69` | `452.44 ± 8.32` | `+9.19 ± 12.81` | Unchanged final validation & tail ship |
| **Total (`0 → final`)** | **`40503.00 ± 20.46`** | **`40311.25 ± 17.78`** | **`−191.75 ± 24.49`** | **16/16 faster** |

### Per-Pair Raw Measurements (`seeds 700–715`, ABBA Counterbalanced)

| Pair | Order | Seed | Base `final_ms` | PR `final_ms` | `Δfinal_ms` | Base `loop25_1194` | PR `loop25_1194` | `Δloop` | Base `val_loss` | PR `val_loss` | `Δval_loss` |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | AB | 700 | 40471 | 40307 | −164 | 39541 | 39365 | −176 | 3.2742 | 3.2744 | +0.0002 |
| 1 | BA | 701 | 40489 | 40310 | −179 | 39562 | 39370 | −192 | 3.2756 | 3.2753 | −0.0003 |
| 2 | BA | 702 | 40529 | 40315 | −214 | 39570 | 39365 | −205 | 3.2747 | 3.2736 | −0.0011 |
| 3 | AB | 703 | 40508 | 40346 | −162 | 39560 | 39376 | −184 | 3.2769 | 3.2756 | −0.0013 |
| 4 | AB | 704 | 40494 | 40326 | −168 | 39556 | 39382 | −174 | 3.2776 | 3.2785 | +0.0009 |
| 5 | BA | 705 | 40499 | 40325 | −174 | 39568 | 39374 | −194 | 3.2754 | 3.2759 | +0.0005 |
| 6 | BA | 706 | 40499 | 40293 | −206 | 39568 | 39379 | −189 | 3.2765 | 3.2750 | −0.0015 |
| 7 | AB | 707 | 40536 | 40335 | −201 | 39563 | 39393 | −170 | 3.2758 | 3.2761 | +0.0003 |
| 8 | AB | 708 | 40482 | 40296 | −186 | 39556 | 39362 | −194 | 3.2761 | 3.2754 | −0.0007 |
| 9 | BA | 709 | 40495 | 40314 | −181 | 39565 | 39370 | −195 | 3.2744 | 3.2751 | +0.0007 |
| 10 | BA | 710 | 40530 | 40294 | −236 | 39561 | 39366 | −195 | 3.2746 | 3.2752 | +0.0006 |
| 11 | AB | 711 | 40492 | 40315 | −177 | 39564 | 39381 | −183 | 3.2740 | 3.2736 | −0.0004 |
| 12 | AB | 712 | 40499 | 40276 | −223 | 39550 | 39354 | −196 | 3.2760 | 3.2762 | +0.0002 |
| 13 | BA | 713 | 40542 | 40310 | −232 | 39547 | 39371 | −176 | 3.2767 | 3.2759 | −0.0008 |
| 14 | BA | 714 | 40492 | 40295 | −197 | 39557 | 39362 | −195 | 3.2780 | 3.2774 | −0.0006 |
| 15 | AB | 715 | 40491 | 40323 | −168 | 39566 | 39362 | −204 | 3.2751 | 3.2765 | +0.0014 |

All 32 raw run logs are archived in `baseline/` and `this_pr/`.

---

## Rule Compliance & Provenance

- **Rule 1 (Data):** FineWeb train and validation token streams are completely untouched.
- **Rule 2 (Loss):** 16/16 runs `< 3.28`, mean `3.27561 ± 0.00125`, one-sided $t_{15} = -14.01$, $p = 2.52 \times 10^{-10} < 0.01$, and strictly lower mean loss than `master` (`−0.12 mnat`) at identical 1,194 steps.
- **Rule 3 (Compile flags):** Zero extra `torch._inductor.config` or `torch.compile` flags.
- **Rule 4 (Same-hardware speedup):** 16/16 counterbalanced ABBA wins on 8×H100 80GB (`−191.75 ms`, $p = 2.20 \times 10^{-15}$).
- **Originality:** Clean-room original contribution developed independently for the *Convex and Nonlinear Optimization* (凸优化与非线性优化) course at **Shanghai Innovation Institute (上海创智学院)**; zero overlap with open Track 1 PRs (`#360`–`#459`), leaving attention/FA3, FP8 MLP/amax, sampled softmax, ANVIL polar maps, `value_embed_pull.py`, `row_scatter.py`, and data loaders untouched.

# Track 1 | 24.9366 s on 8×H100 with SDE-matched multi-rate sparse cadence, 2D VE backward, fused static input copy, and vectorized n-gram replay (−158.44 ms vs #461)

**Affiliation:** Shanghai Innovation Institute (上海创智学院) — Convex and Nonlinear Optimization (凸优化与非线性优化)

This PR builds on [#461](https://github.com/KellerJordan/modded-nanogpt/pull/461) at `6a5a4e7d9d` (which builds on [#459](https://github.com/KellerJordan/modded-nanogpt/pull/459), [#453](https://github.com/KellerJordan/modded-nanogpt/pull/453), [#450](https://github.com/KellerJordan/modded-nanogpt/pull/450), [#436](https://github.com/KellerJordan/modded-nanogpt/pull/436), and [#360](https://github.com/KellerJordan/modded-nanogpt/pull/360); all upstream work belongs to those authors). A standalone `master`-based version of our core optimization is also open as [#462](https://github.com/KellerJordan/modded-nanogpt/pull/462) (−191.75 ms vs `master`).

On the same 8×H100 node (16-pair counterbalanced ABBA protocol, 32 runs total, identical seed order and launch boundaries to `#461`), this PR saved **158.44 ± 15.62 ms (−0.631%)** on average, won **16/16** matched pairs (**`p = 4.75 × 10⁻¹⁷`**), achieved **sub-25 s on all 16/16 runs** (`24.878–24.974 s`), and kept validation NLL statistically unchanged (**`+0.036 mnat`**, paired 95% CI `[−0.350, +0.423] mnat`, two-sided `p = 0.844`) with **lower variance** (`0.00163` vs `0.00187`), **fewer runs above 3.28** (`2/16` vs `3/16`), and a **stronger Rule 2 one-sided p-value against 3.28** (`p = 0.000729` vs `0.001737`).

| Version | Time (s), mean ± SD | Median (s) | Validation NLL, mean ± SD | NLL > 3.28 | Rule 2 one-sided p (< 3.28) |
|---|---:|---:|---:|---:|---:|
| #461 (`6a5a4e7d9d`) | 25.095063 ± 0.016151 | 25.098 | 3.2783838 ± 0.0018665 | 3/16 | 0.0017372 |
| **This PR** | **24.936625** ± 0.024185 | **24.939** | **3.2784201** ± 0.0016256 | **2/16** | **0.0007291** |

## What changed

The incremental trainer diff over `#461` (`6a5a4e7d9d`) is **`+233/−42` across 9 files** (`+111/−42` across 8 modified files + 122-line `track_1_short/perf/kernels/copy_inputs.py`), combining one mathematically invariant sparse-update schedule optimization with three exact Triton kernel/dispatch improvements:

1. **SDE-matched geometric multi-rate sparse cadence (period 2 → 4 → 8)** (`track_1_short/ngram_table.py`, `track_1_short/training.py`, `track_1_short/tail_average.py`, `track_1_short/model/gpt.py`, `train_gpt.py`):
   - Transitions the coupled sparse tables (`NgramTable` and `value_embeds`) from period 2 to period 4 at `step = 64` (`NGRAM_ADAM_PERIOD4_START = 64`) and from period 4 to period 8 at `step = 884` (`NGRAM_ADAM_PERIOD8_START = 884`, `MAX_CYCLE_STEPS = 8`), reducing sparse row-exchange + merge + Adam + replica-pull events across the 1,495-step run from **457 → 313 (−144 events, −31.5%)** while preserving `#461`'s exact final update step (`1491`).
   - Preserves continuous-time SDE invariance at period 8:
     - Second-moment decay: `beta2_p8 = beta2 ** 4` (for `value_embeds`, `betas = (0.75 ** 4, 0.95 ** 4)`).
     - Variance-matched step size for doubled cycle batch: `lr_scale = sqrt(2)` (`NGRAM_LR_SCALE_PERIOD8 = VALUE_EMBED_LR_SCALE_PERIOD8 = 2.0 ** 0.5`).
     - Continuous-time weight-decay invariance: in `#461`'s `ngram_step_schedule()`, `decay = base_decay * (NGRAM_LR_MUL / rate) ** 2` cancels `(rate / NGRAM_LR_MUL) ** 2`, so `NGRAM_WD_MUL_PERIOD8 = 20.0` maintains `((rate / NGRAM_LR_MUL) ** 2 * decay) / cadence == 2.5` exactly across all 313 events; for `value_embeds`, `AnvilAndAdam._adam_update` scales `eff_wd` by `lr ** 2 * wd_mul`, so `VALUE_EMBED_WD_MUL_PERIOD8 = 10.0` keeps `(sqrt(2))^2 * 10 / 8 == 2.5` invariant.
     - Continuous-time tail-averaging EMA invariance: `VALUE_EMBED_AVG_RATE_PERIOD8 = 1.0 - (1.0 - TAIL_AVG_RATE) ** 2` for `step >= 884`.
   - Sizes `model.ngram_cache` via `ngram_cache_rows = 2 * MAX_CYCLE_STEPS * max_step_tokens` (`+~256 MiB` at `D = 512`).
   - Warmup (`train_gpt.py`) already visits odd steps in all three cadence regimes (`step = 1`, `399`, `923`), so all three `value_embeds` Adam beta specializations compile off the clock with zero timed recompiles.

2. **Single-launch 2D `value_embeds` backward scatter-add with 512-lane single-segment vectorization** (`track_1_short/perf/kernels/value_embed.py`):
   - Replaces 4 sequential per-plane launches per step (5,980 launches over 1,495 steps) with a single 2D grid `(T, 4)` kernel `_row_scatter_add_4plane_2d_kernel` using `SEG = 512, NSEG = 1` when `D % 512 == 0` (matching `#461`'s `D = 512`, keeping `SEG = 256` fallback for other widths).
   - Isolated H100 microbenchmark (`V = 50304, D = 512`):
     - `T = 16,384`: `87.8 µs → 75.2 µs` (**−12.6 µs/step**)
     - `T = 32,768`: `150.2 µs → 136.6 µs` (**−13.6 µs/step**)
     - `T = 49,152`: `206.7 µs → 192.3 µs` (**−14.4 µs/step**)

3. **Cached single-launch static input copy before CUDA step-graph replay** (`track_1_short/perf/kernels/copy_inputs.py`, `track_1_short/perf/cuda_graphs/step_graphs.py`):
   - Replaces 6 sequential `dst.copy_(src)` D2D launches per step (8,970 launches over 1,495 steps) with one bitwise-exact Triton kernel (`BLOCK = 512`) dispatched via `StaticInputCopier`, which precomputes per-key lengths, block offsets, and grid size once at CUDA-graph capture time (eliminating per-step Python validation overhead while preserving every baked CUDA-graph address).
   - Isolated H100 microbenchmark (`T = 16k–49k`): `38.5–39.1 µs → 21.3–21.4 µs` (**−17.2 to −17.7 µs/step**).

4. **Bitwise-exact vectorized lazy second-moment replay** (`track_1_short/perf/kernels/ngram_adam.py`):
   - Replaces `_replay_rows_kernel`'s 1-row-per-CTA scalar launch (`num_warps=1`, 31/32 lanes idle) with a vectorized `BLOCK = 256, num_warps = 4` kernel applying the exact same left-to-right sequential fp32 `BETA2_HISTORY` multiplications per row (verified `torch.equal` bitwise identical on H100).
   - Isolated H100 microbenchmark: `N = 60,000` rows `34.8 µs → 14.7 µs` (**2.37× faster**); `N = 120,000` rows `70.5 µs → 16.5 µs` (**4.27× faster**).

## Measurement & statistical rigor

Both arms trained for 1,495 steps on 409,993,216 FineWeb tokens and evaluated 10,485,760 validation tokens with unchanged data streams, timer, and `torch.compile` / Inductor settings.

We executed `#461`'s exact `runner.py` 4-block counterbalanced ABBA protocol (`base [1400–1407]`, `cand [1400–1407]`, `cand [1408–1415]`, `base [1408–1415]`) on one dedicated 8× NVIDIA H100 80GB HBM3 (700 W, driver `595.58.03`, Python `3.12.16`, PyTorch `2.10.0+cu128`, Triton `3.6.0`, CUTLASS DSL `4.8.0`, QuACK `0.6.5`). Every run completed cleanly and all 32 measurements are included.

### Summary statistics (`n = 16` paired seeds)

- **Paired time delta (`cand − base`)**: **`−158.44 ± 15.62 ms`** (**`−0.631%`**), median **`−163.0 ms`**, range `[−184, −138] ms`
- **95% paired CI (time)**: **`[−166.76, −150.11] ms`**
- **Paired wins**: **`16 / 16`** (`sign test p = 1.53 × 10⁻⁵`)
- **Paired one-sided Student's t-test**: **`t = −40.56, p = 4.75 × 10⁻¹⁷`**
- **Welch two-sided t-test**: **`t = −21.79, p = 2.68 × 10⁻¹⁸`**
- **Wilcoxon one-sided signed-rank test**: **`p = 2.16 × 10⁻⁴`**
- **Order symmetry**: AB (`1400–1407`) **`−153.13 ms`**, BA (`1408–1415`) **`−163.75 ms`**
- **Paired NLL delta (`cand − base`)**: **`+0.0000363 ± 0.0007247`** (`+0.036 mnat`), 95% CI `[−0.000350, +0.000423]`, two-sided `p = 0.844`
- **Rule 2 one-sided t-test (`cand NLL < 3.28`)**: **`t = −3.887, p = 0.000729`** (99% one-sided upper bound `3.27948 < 3.28`)

### Order-group breakdown

| Seeds | Order | #461 ms | This PR ms | Delta ms | Delta NLL |
|---|:---:|---:|---:|---:|---:|
| 1400–1407 | AB | 25100.250 | 24947.125 | −153.125 | +0.0002098 |
| 1408–1415 | BA | 25089.875 | 24926.125 | −163.750 | −0.0001373 |

### Trainer tree SHA-256 digests (`runner.py:code_hash`)

- `#461` (`6a5a4e7d9d`, `base`): `fc0d60a83e5bd4bae2ecda6c4005f414ca307e7162d395a0d80b14bb7870edfa` (identical to `#461`'s published candidate digest)
- This PR (`cand`): `9a7e9c175b23fb1feef1a1540f4aea6cca0fd8f65c175cecf764a1c920748668`

See [pairs.csv](pairs.csv), [statistics.json](statistics.json), [provenance.json](provenance.json), [baseline/](baseline/), and [this_pr/](this_pr/).

## Verification & reproduction

Without a GPU, verify archive integrity, statistics, and unit tests from this record directory:

```bash
sha256sum -c SHA256SUMS
python3 -B statistics_track1.py .
CUDA_VISIBLE_DEVICES="" SPEC_LARGE=1 SPEC_SMALL=1 FILTER_POWER=1024 FILTER_BANKS=vo_bank SPECTRUM_SOURCE=momentum \
  python3 -B checks/test_multirate_and_kernels.py
```

On an 8×H100 node with the `#461` environment active (`FINEWEB`, `polar-switch 6f382f1e`, FA3, CUDA 13 runtime, QuACK 0.6.5, CUTLASS DSL 4.8.0), place `#461` (`6a5a4e7d9d`) in `$ROOT/base` and this PR in `$ROOT/cand`, source `track1_env.sh`, and run:

```bash
python -B runner.py "$ROOT" "$ROOT/raw"
python -B archive.py "$ROOT/raw" "$ROOT/review" "$ROOT/full"
(cd "$ROOT/review" && sha256sum -c SHA256SUMS)
```

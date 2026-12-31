# Track 1 | 25.522 s on 8×H100 with packed attention and overlap (−415 ms vs #453)

This work is part of the final project for the **Convex and Nonlinear Optimization** course at **Shanghai Innovation Institute** (上海创智学院).

The same-node mean changed from **25.937250 s to 25.522000 s**. The candidate was faster in **16/16** pairs. Mean Δ was **-415.250 ms** (-1.601%), with a 95% paired t interval of [-439.70, -390.80] ms.

| Arm, n = 16 | Time in s, mean ± SD | Final loss, mean ± SD | Above 3.28 | Loss t | Loss p |
|---|---:|---:|---:|---:|---:|
| A · #453 | 25.937250 ± 0.039735 | 3.2784144 ± 0.0018116 | 3/16 | -3.5009 | 0.001609 |
| B · candidate | 25.522000 ± 0.013885 | 3.2782351 ± 0.0022348 | 6/16 | -3.1589 | 0.003244 |

- One-sided paired time test, B < A, t(15) = -36.2041, **p = 2.571e-16**. Paired SD = 45.879 ms. Two-sided Welch test, t = -39.4620, p = 2.118e-19.
- Mean Δ by order was -414.500 ms for AB and -416.000 ms for BA. The one-sided sign test gives p = 1.526e-05 (0 ties).
- Loss tests are one-sample, one-sided against 3.28. Mean paired Δloss = -0.0001793. The candidate passes the standalone p < 0.01 loss test.

All 32 measured runs are included. The earlier 16-pair study of `51c2ca1` informed development. This table uses a fresh ABBA session against #453 and reuses the prescribed seed range. It contains no measurements from the earlier session.

All SDs are sample SDs. Pairing follows #453. The eight runs within a block share a process, so seed-level p-values cannot rule out a block-level effect. The published 25.922 s for #453 came from another node and is excluded from the comparison.

## Changes relative to #453

1. **Packed short-window attention.** Dispatch the actual tensor shapes and window pairs to the packed kernels already in the tree. Three paired layers interleave two rows per token, giving two heads at twice the row count. Two four-head layers use a 256-row backward window at 49,152 tokens. Both cases missed the original dispatch tables. Forward and backward choose independently. Unsupported combinations stay on FA3. The new paths preserve the original document boundaries, full forward normalization and narrower backward window. Reused tile configurations only set launch geometry and loop options.
2. **Adam gradients.** Group independent copies and additions by dtype. This lets PyTorch use its multi-tensor path while preserving the tied embedding fold and each accumulator's order of contributions.
3. **Batch lookahead.** Schedule pinned copies of future batches on the existing scatter stream. Lookahead only needs host tensors. The compute stream joins at the end of the step, and each consumed buffer records the compute stream to prevent premature allocator reuse.
4. **Gluon forward kernels.** Share the dense and MoE epilogue. Fuse BF16 conversion with ReLU, square after rounding, then use the saturating E4M3 conversion to clamp the result. Dequantization and rescaling stay in the original order.
5. **cuBLASLt.** Add three shape-specific choices for the Stage 0 head weight gradient, Stage 2 stratified logits and the full-vocabulary taper input gradient. Keep the existing pre-capture byte comparison and PyTorch fallback.

## Protocol

Stage lengths are 416, 467, 556, 36 and 20 steps. The 36-step batch taper is part of the main schedule. The last 20 steps are the separate extension stage.

One 8× NVIDIA H100 80GB HBM3 node, one session, four consecutive launches of the upstream `run.sh`. Each launch warms up once and runs eight seeds with the upstream reset logic. The evaluation set has 10,485,760 tokens. Each arm uses 1,455 base steps plus 20 Stage 2 growth steps and 20 extension steps, for **1,495 steps and 409,993,216 training tokens** per run. The gains are `[0.25, 1]`. The reported wall time is the final `train_time` in the upstream log. It excludes compilation, warmup and the off-clock validation forward pass.

**A** is #453 and **B** is this change. Blocks run A 650–657 → B 650–657 → B 658–665 → A 658–665. Match by seed, with Δ defined as B − A. Exploratory training used separate seeds.

Driver 595.58.03, Python 3.12.10, PyTorch 2.10.0+cu128, CUDA 13 runtime for FA3, `kernels==0.16.1`, `huggingface-hub==1.29.0`, `quack-kernels==0.6.5`, `nvidia-cutlass-dsl==4.8.0`, `polar-switch@6f382f1e` and `devenpzak/flash-attn3-12864@64c1e6d1`.

## Verification

- The original FA3 checks run before capture. The warmup verification keys now distinguish the head count and the forward window pair. A separate test of 16 input configurations with synthetic documents compared output and dQ/dK/dV against FA3, with maximum relative L2 error below 0.00205. The repository tolerance is 0.005.
- For the five newly dispatched forward shapes we checked all queries against 29 individual key positions spanning document and tile edges. One-hot upstream gradients also checked backward window support. Existing support was retained across a 1,350-case CPU dispatch check.
- Dense and MoE forward kernels were compared on four batch sizes with finite inputs. Both FP8 layouts and the recorded maximum matched byte for byte.
- All three new cuBLASLt plans passed the existing rank-zero byte checks at warmup. Missing or mismatched plans fall back to the original path.
- Copy and add were checked byte for byte on first-step, tied and untied gradients, mixed dtypes, strided views and empty lists. The synthetic tied case used two launches in place of 19.
- A pinned-ring reuse test checked all 768 tensors from 192 batches at four sizes, with delayed reads on the compute stream.

The training and validation token streams, model, optimizer equations, schedules and clock boundaries are unchanged. Packed attention changes floating-point reduction order. Outputs and gradients can differ from FA3. We therefore test final loss independently against 3.28. No compile or Inductor flags were added. G3 equivalence covers finite training values and positive finite scales. The old explicit minimum and the new saturating conversion can handle NaNs differently. Existing floating-point atomics can vary between runs, so the full training trajectories may differ.

## Why these changes

In a rank-zero Nsight Systems capture of steps 1,272–1,295 on 51c2ca1, FA3 used 71.25 ms of kernel time, including 15.57 ms of backward preprocessing and postprocessing. All three paired layers and the two four-head short-window layers were using FA3 at these steps. Centralizing the dispatch preserves the previous cases while recognizing their actual shapes and windows.

The packed backward computes dQ and the row dot product together, followed by a dK/dV pass. It uses the saved LSE and full-window output even when the backward window is narrower. For a query at index i and window W, the valid keys start at max(document start, i − W) and end at i, inclusive. This is the existing truncated derivative.

A schedule walk finds 4,317 additional two-head calls per direction per rank and 1,356 forward and 1,112 backward four-head calls. The five layers are 0, 2 and 5 for paired attention and 1 and 8 for four-head short-window attention. The wide-head layers keep their original kernels.

The same 24 steps in a separate candidate capture used 34.12 ms in FA3 and 26.80 ms in the packed forward, backward and range construction kernels combined. The sum decreased by 10.32 ms. The GPU intervals include instrumentation overhead. Neither trace was used for the record.

Two exploratory measurements on seeds 645 and 646 were 205 and 292 ms faster than 51c2ca1. The exploratory harness could also switch optimizer and communication variants, so the screen was used only to select a candidate. Its controls and 51c2ca1 ran in separate processes with different graph pool layouts. No additional optimizer or communication variants were included.

The earlier systems changes target the many individual gradient additions, host-to-device copies at lookahead steps, and repeated work in dense and expert FP8 epilogues. The measured comparison uses separate launches and includes every selected change. Kernel times can overlap and cannot be added to predict the end-to-end saving.

## Paired runs

All times are in milliseconds. Δ is candidate minus baseline. Losses are displayed to seven decimal places. The tests use the full values in [pairs.csv](pairs.csv).

| Seed | Order | A time | B time | Δ | A loss | B loss |
|---:|:---:|---:|---:|---:|---:|---:|
| 650 | AB | 25869 | 25541 | -328 | 3.2823799 | 3.2820969 |
| 651 | AB | 26036 | 25498 | -538 | 3.2776453 | 3.2784593 |
| 652 | AB | 25925 | 25513 | -412 | 3.2780206 | 3.2791140 |
| 653 | AB | 25920 | 25539 | -381 | 3.2796755 | 3.2779062 |
| 654 | AB | 25923 | 25505 | -418 | 3.2782147 | 3.2800281 |
| 655 | AB | 25923 | 25505 | -418 | 3.2769308 | 3.2768328 |
| 656 | AB | 25922 | 25507 | -415 | 3.2758918 | 3.2753856 |
| 657 | AB | 25918 | 25512 | -406 | 3.2771637 | 3.2747192 |
| 658 | BA | 25887 | 25536 | -351 | 3.2792404 | 3.2801282 |
| 659 | BA | 25938 | 25524 | -414 | 3.2807066 | 3.2800448 |
| 660 | BA | 26002 | 25530 | -472 | 3.2769821 | 3.2755561 |
| 661 | BA | 25936 | 25524 | -412 | 3.2782931 | 3.2802732 |
| 662 | BA | 25942 | 25531 | -411 | 3.2808735 | 3.2789323 |
| 663 | BA | 25943 | 25522 | -421 | 3.2792766 | 3.2802558 |
| 664 | BA | 25969 | 25540 | -429 | 3.2768981 | 3.2753866 |
| 665 | BA | 25943 | 25525 | -418 | 3.2764380 | 3.2766428 |

## Reproduction

The branch preserves all 43 commits between upstream `4ea6b93` and #453. The base revision is `17291c32370083c3fccc37e057ea1a83fbcd8886`. The measured candidate revision is `c3d6690389875c2248dfd209199df1ae5e2b5b3a`. From a checkout containing both commits, set `FINEWEB` to an absolute path to the standard GPT-2 FineWeb shards. Use the pinned environment from #453, including its FA3 snapshot and tokenizer cache. Run on one 8×H100 node. The two worktree names are part of the audit.

```bash
set -eu
repo=$(git rev-parse --show-toplevel)
scripts="$repo/records/track_1_short/2026-12-29_PackedShortWindows"
root=$(mktemp -d)
git worktree add --detach "$root/base" 17291c32370083c3fccc37e057ea1a83fbcd8886
git worktree add --detach "$root/cand" c3d6690389875c2248dfd209199df1ae5e2b5b3a
for arm in base cand
do
  mkdir -p "$root/$arm/data"
  ln -s "$FINEWEB" "$root/$arm/data/fineweb10B"
done
(cd "$FINEWEB" && sha256sum -c "$scripts/data.sha256")
python "$scripts/runner.py" "$root" "$root/results"
```

Use a CPU environment with SciPy (tested with 1.15.3) for the analysis. With the same paths as above, these commands archive a fresh run and verify the published numbers.

```bash
python3 -B "$scripts/archive.py" "$root/results" "$root/record" "$root/full"
(cd "$scripts" && sha256sum -c SHA256SUMS)
python3 -B "$scripts/statistics_track1.py"
```

[Paired data](pairs.csv) · [Statistics](statistics.json) · [Provenance](provenance.json) · [#453 logs](baseline/) · [Candidate logs](this_pr/)

Each folder contains two block consoles, 16 per-seed JSON results and 16 complete per-seed console spans from `SCREEN_BEGIN` through `SCREEN_RESULT`. The shared preamble is in the block console. The local installation prefix in startup warnings is replaced with `$WORK`. Trailing spaces are stripped from the shared launch preamble. The per-seed text is unmodified. The runner checks the eight GPU identities, the source fingerprint and step and token counts. The archiver checks embedded source against the measured files and retains full source-bearing logs in the separate evidence directory.

## Attribution

Based on [#453](https://github.com/KellerJordan/modded-nanogpt/pull/453) by @FeSens. The branch retains the authors and commits of [#436](https://github.com/KellerJordan/modded-nanogpt/pull/436) by @Recqvq and its predecessors, [#442](https://github.com/KellerJordan/modded-nanogpt/pull/442) and [#441](https://github.com/KellerJordan/modded-nanogpt/pull/441) by @PUYU1002 and [#450](https://github.com/KellerJordan/modded-nanogpt/pull/450) by @SchumiDing (as included at `9cfb1b9`).

The attention change extends the existing packed kernels contributed by @bangzhehuang in `b56cf00` and generalized for four heads by @yigitkucuk in `0945678`. The two-head and additional four-head window dispatches are the new contribution here.

Thanks to @rfbr for [#456](https://github.com/KellerJordan/modded-nanogpt/pull/456). Its prefix warmup, delayed mask start and CPU validation routing motivated the initial screens. Those experiments are excluded from this patch.

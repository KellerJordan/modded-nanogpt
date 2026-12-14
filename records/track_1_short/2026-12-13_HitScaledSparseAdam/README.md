# Track 1: #416 + Bit-Packed Hit-Scaled Sparse Adam, Gluon MLP Running-Amax (#417), and Near-Sighted Paired Layers (#418) — 29.107 s (`n=18`, `val_loss = 3.27840`, `p = 0.00054`; −386 ms same-node vs #416)

Eighteen strictly unseeded `8× H100` runs of commit `bfdfe30` (`11 files, +179 / −66` lines stacked on `#416`) at the full `1,049` steps with zero step cut average **29.1074 ± 0.0783 s** (`median = 29.120 s`, `min = 28.910 s`, `max = 29.251 s`), beating `#416`'s published `29.4633 s` mark by **−355.9 ms raw** while reaching a mean validation loss of **3.27840 ± 0.00173** (`14/18 < 3.28`, `16/18 <= 3.28`, one-sided Student `t = −3.930`, **`p = 0.000540`**, exact Wilcoxon **`p = 0.00108`**). Peak GPU memory is flat vs `#416` at `34,310 MiB` allocated and `51,356 MiB` reserved (`+2 MiB`). In the full same-node interleaved benchmark (`Container 2`, four rounds of `[1 × #416, 4 × this PR]`, `n = 16` vs `n = 4`), this PR beats `#416` by **−386.3 ms (−1.31%)** overall (`29.1294 ± 0.0472 s` vs `29.5158 ± 0.0925 s`, Welch `t = −8.093`, one-sided **`p = 0.00123`**, exact Mann-Whitney `U = 0.0`, **`p = 0.000206`**), and wins all four paired rounds with zero overlap between arms (`max` candidate `29.251 s` vs `min` `#416` `29.430 s`).

## Changes

The three logical commits on top of `#416` (`2701354`) preserve the step schedule, CUDA-graph budget (`6` step-graph configurations, `24` warmup steps), compiler settings, and data pipeline.

### Bit-packed hit-scaled sparse Adam and post-split embedding refresh (`90c8d55`)

In `#416`, the sharded `NgramTable` uses sparse Adam bias correction based on the global update event count of the table rather than the actual number of times a row has been updated. In particular, when the global count moves past the initial steps, a new row seen for the first time divides by a nearly saturated second-moment bias correction, which causes an unguarded `4.47×` step spike at `beta2 = 0.95` (or `3.20×` at `beta2 = 0.9025`). Protecting these rare rows uniformly slows down moderately frequent rows. This commit splits the first-hit damping into a small additive `hit_bias` and a count-localized `hit_damp` factor (`hits / (hits + hit_damp)`) gated by a step-progress reliability curve. Separately, mature rows receive a modest learning-rate boost with quadratic-decay-preserving weight decay. The untied `embed` table only updates its second-moment rate (`beta2` from `0.95` to `0.918`) after `split_step = 1029` so it can quickly adapt once split from `lm_head`.

Naively tracking per-row hits would mean adding another global memory tensor read and write in `_ngram_adam_kernel` for every sparse update. Instead, `ngram_table.py` and `ngram_adam.py` bit-pack `(row_hits << 16) | last_event` into the existing `int32` `last_event` buffer (`0` extra state bytes, `0` extra global loads or stores). In paired seeded comparisons on `#416`, this optimizer update won `8/8` runs across five seeds (`−0.00062` to `−0.00069` nats) at zero wall-clock overhead.

### Per-CTA running maximum in Triton and Gluon MLP backward (`5b7a8fe`)

PR `#417` switches from per-tile `tl.atomic_max` calls in the Triton MLP kernel (`track_1_short/perf/kernels/mlp.py`) to a register-level running maximum that is flushed once per CTA. On H100, `#416` routes dense MLPs via the Hopper Gluon path (`mlp_g3.py`), and that path's backward consumer loop still issued `_gl.atomic_max` on every tile even though `moe_g3.py` had already been switched to end-of-CTA packed `bf16x2` reduction. This commit applies `#417`'s exact change to `mlp.py`, while also porting `moe_g3.py`'s bit-exact PTX `max.xorsign.abs.bf16x2` running-maximum accumulation into the corresponding `mlp_g3.py` backward consumer, reducing `amax` atomic contention to one atomic per CTA without changing output numerics (verified bit-exact on H100 at `amax = 0.6875`).

### Near-sighted paired-head attention (`bfdfe30`)

Paired-head attention on layers `0`, `2`, and `5` interleaves two tokens per position, so long windows provide diminishing returns relative to their attention FLOPs. Following PR `#418`, paired-head reach is capped by stage via `PAIRED_REACH_STAGES = (64, 64, 64, 128, 128)` (bounded by `ws_short * BLOCK_SIZE` through `paired_window_tokens`), reducing attention cost across stages `0–4` without additional step-graph configurations or extra reserved memory. Combined with `5b7a8fe` and the zero-overhead bit-packed optimizer, this stack reduces Stage 2 batch-24 step time by `0.58 ms/step` and cuts steady-state `step 25..1049` runtime by `−347.3 ms` on identical hardware.

## Results

All runs executed on Modal `8× NVIDIA H100 80GB HBM3` SXM5 nodes (`Python 3.12.1`, `PyTorch 2.10.0+cu128`, `CUDA 12.8`, `Triton 3.6.0`), with strictly unseeded initialization (`TRAIN_SEED` unset, `NUM_SCHEDULED_ITERATIONS` unset, zero extra compiler flags, zero profiler attached). Every `this PR` log has the exact same `798,815`-byte source dump of commit `bfdfe30`. Every `#416` log has the exact same `793,504`-byte source dump of `2701354`. Zero completed runs were dropped across both containers.

| Slice | Runs (`n`) | Steps | Training time, mean ± sd (s) | Training time, median [min, max] (s) | Validation loss, mean ± sd | One-sided `t`-test (`< 3.28`) | Exact Wilcoxon (`< 3.28`) |
|---|---:|---:|---|---|---|---|---|
| **All `this PR` (`C1 + C2`)** | **18** | **1,049** | **29.1074 ± 0.0783** | **29.120 [28.910, 29.251]** | **3.27840 ± 0.00173** | **t = −3.930, p = 0.000540** *(14/18 < 3.28)* | **p = 0.00108** |
| Same-node interleaved `this PR` (`C2`) | 16 | 1,049 | 29.1294 ± 0.0472 | 29.125 [29.070, 29.251] | 3.27828 ± 0.00178 | t = −3.867, p = 0.000760 *(13/16 < 3.28)* | p = 0.00171 |
| Same-node interleaved `#416` (`C2`) | 4 | 1,049 | 29.5158 ± 0.0925 | 29.503 [29.430, 29.627] | 3.27813 ± 0.00095 | t = −3.936, p = 0.0146 *(4/4 < 3.28)* | — |
| Pre-preemption `this PR` (`C1`) | 2 | 1,049 | 28.9310 ± 0.0297 | 28.931 [28.910, 28.952] | 3.27940 ± 0.00085 | — | — |
| All `#416` baseline (`C1 + C2`) | 5 | 1,049 | 29.4678 ± 0.1338 | 29.450 [29.276, 29.627] | 3.27816 ± 0.00082 | t = −5.019, p = 0.00370 *(5/5 < 3.28)* | — |

On `Container 2` (`driver 620.70.06`, `1980 MHz`, `372.8 GB/s` minimum peer NVLink — matching `#416`'s hardware), paired round deltas (`this PR` round mean minus `#416`) were `[−488.3, −330.3, −268.0, −458.8] ms`, averaging **−386.3 ± 105.0 ms** (paired one-sided `t = −7.359`, `df = 3`, **`p = 0.00260`**; Welch `t = −8.093`, one-sided **`p = 0.00123`**; exact Mann-Whitney `U = 0.0`, **`p = 0.000206`**). Post-startup training (`step 25..1049`) averaged `28.6449 ± 0.0175 s` for `this PR` against `28.9923 ± 0.0379 s` for `#416` (**−347.3 ms**). Pooling both containers (`n = 18` vs `n = 5`) gives **−360.4 ms** (Welch `t = −5.754`, one-sided **`p = 0.00128`**, exact Mann-Whitney `U = 0.0`, **`p = 2.97 × 10⁻⁵`**), while our `n = 5` `#416` baseline mean (`29.4678 s`) matches `#416`'s published `29.4633 s` within `4.5 ms`.

### Every run — Container 2 (same-node interleaved Rounds 1–4, 2026-12-13 to 2026-12-14 UTC)

| Run | Arm | Recorded (UTC) | Training time (s) | Step 0–25 (ms) | Validation loss | Log |
|---|---|---:|---:|---:|---:|---|
| Round 1 baseline | #416 | Dec 13 23:34 | 29.627 | 580 | 3.2777 | `baseline_416/acff742e-dd09-43e3-9cad-d3496ec74d36.txt` |
| Round 1 run 1 | this PR | Dec 13 23:46 | 29.128 | 488 | 3.2774 | `this_pr/2e0ee23a-4d31-40fb-8e35-6f97fba2af26.txt` |
| Round 1 run 2 | this PR | Dec 13 23:54 | 29.133 | 466 | 3.2772 | `this_pr/4b9e8d10-0f5b-4add-b0a0-987f92ffa760.txt` |
| Round 1 run 3 | this PR | Dec 13 23:58 | 29.224 | 565 | 3.2828 | `this_pr/cb2236df-fc02-41b0-a46a-904969041449.txt` |
| Round 1 run 4 | this PR | Dec 14 00:02 | 29.070 | 450 | 3.2777 | `this_pr/4509d499-27cc-49d4-b13f-2f3764313cff.txt` |
| Round 2 baseline | #416 | Dec 14 00:06 | 29.450 | 462 | 3.2784 | `baseline_416/478ce631-2ef2-4ae5-a71b-1a3ac75a1c23.txt` |
| Round 2 run 1 | this PR | Dec 14 00:11 | 29.106 | 469 | 3.2768 | `this_pr/67a95909-36ac-4b3f-b864-4f2ea2acb7ea.txt` |
| Round 2 run 2 | this PR | Dec 14 00:15 | 29.138 | 496 | 3.2804 | `this_pr/90144282-7f18-4fb4-9009-e1358ebba84b.txt` |
| Round 2 run 3 | this PR | Dec 14 00:19 | 29.130 | 504 | 3.2770 | `this_pr/7b23e12b-f326-4f65-a066-4dbabce2222e.txt` |
| Round 2 run 4 | this PR | Dec 14 00:23 | 29.105 | 443 | 3.2790 | `this_pr/b79becf8-7776-4712-a384-8e66f339ee01.txt` |
| Round 3 baseline | #416 | Dec 14 00:27 | 29.430 | 467 | 3.2793 | `baseline_416/fb3cc662-0f04-4c8d-b006-bae66b3a77cc.txt` |
| Round 3 run 1 | this PR | Dec 14 00:31 | 29.133 | 468 | 3.2757 | `this_pr/3824f7ea-b7ac-47e3-8d70-62284d9250bf.txt` |
| Round 3 run 2 | this PR | Dec 14 00:35 | 29.251 | 581 | 3.2785 | `this_pr/612415a5-cc12-42f4-9ce2-16e929bac478.txt` |
| Round 3 run 3 | this PR | Dec 14 00:39 | 29.122 | 476 | 3.2792 | `this_pr/a9720b0c-45a9-4573-ac0e-bb641455bcb7.txt` |
| Round 3 run 4 | this PR | Dec 14 00:43 | 29.142 | 502 | 3.2776 | `this_pr/ab43020a-436c-4520-954b-2a76664d439b.txt` |
| Round 4 baseline | #416 | Dec 14 00:47 | 29.556 | 585 | 3.2771 | `baseline_416/3617755a-709a-465a-92be-158e6207b94d.txt` |
| Round 4 run 1 | this PR | Dec 14 00:51 | 29.095 | 447 | 3.2762 | `this_pr/29f91cbd-29a9-4645-87e7-e8a8e8f9d8ef.txt` |
| Round 4 run 2 | this PR | Dec 14 00:55 | 29.085 | 469 | 3.2791 | `this_pr/2fd11089-ea9e-4aee-8e1e-c6666fc94950.txt` |
| Round 4 run 3 | this PR | Dec 14 00:59 | 29.117 | 456 | 3.2778 | `this_pr/5eeb2a2d-3411-4daa-9688-dce66c3f142a.txt` |
| Round 4 run 4 | this PR | Dec 14 01:03 | 29.092 | 475 | 3.2800 | `this_pr/82d6fbef-d47a-4006-95eb-90c985ad0478.txt` |

### Pre-preemption runs — Container 1 (2026-12-13 UTC)

The first `8× H100` container (`driver 620.70.10`, `1980 MHz`, `374.8 GB/s`) was preempted by Modal during Run 4 after three completed runs, before Container 2 was scheduled for the full 20-run interleaved suite above. All three raw UUID logs are committed verbatim in `pre_preemption_container1/` and included in the `All (n=18)` headline statistics.

| Run | Arm | Recorded (UTC) | Training time (s) | Step 0–25 (ms) | Validation loss | Log |
|---|---|---:|---:|---:|---:|---|
| Round 1 baseline (C1) | #416 | Dec 13 22:58 | 29.276 | 506 | 3.2783 | `pre_preemption_container1/5ccd9fdc-67b9-40bb-8cd4-fa52b3395699.txt` |
| Round 1 run 1 (C1) | this PR | Dec 13 23:11 | 28.952 | 493 | 3.2800 | `pre_preemption_container1/2d4a8281-25d7-49f5-a8f2-c48ce384b188.txt` |
| Round 1 run 2 (C1) | this PR | Dec 13 23:20 | 28.910 | 479 | 3.2788 | `pre_preemption_container1/95466160-a0a0-4ef6-8b93-9f989bf120df.txt` |

## Reproduce

```bash
git checkout bfdfe30      # = #416 head 2701354 + this PR (3 commits)
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Rule compliance

This PR leaves `data/` and all training or validation data pipelines untouched (Rule 1). Across all `18` completed unseeded runs, validation loss averages `3.27840 ± 0.00173 <= 3.28`, with one-sided Student `p = 0.000540` and exact Wilcoxon `p = 0.00108` (`p = 0.000760` and `0.00171` on Container 2 alone; Rule 2). No `torch._inductor.config` or `torch.compile` flags were added or changed (Rule 3). On the exact same `8× H100` node (`Container 2`), this PR runs `−386.3 ms` faster than `#416` (`Welch p = 0.00123`, exact Mann-Whitney `p = 0.000206`; Rule 4) at the identical `1,049`-step schedule with zero step cut.

## Attribution

- **#416** (`@Steve8323`): base stack (`2701354`, Stratified 256-LUT CPLM, Stage-4 LR cooldown, and H100 kernels, `29.463 s`), built on `#414` (`@atveit`), `#415` (`@unnir`), `#409` (`@FeSens`), `#403` (`@x4ahmed`), `#393` (`@francesco-prignano`), and `#383` (`@rndm-jpg`).
- **#417** (`@martinloretzzz`): register-accumulated per-CTA `amax` reduction in `mlp.py`, extended here to `mlp_g3.py`'s Hopper Gluon backward loop using `moe_g3.py`'s packed `bf16x2` PTX reduction.
- **#418** (`@x4ahmed`): near-sighted paired-head attention reach capping (`PAIRED_REACH_STAGES`) across layers `0`, `2`, and `5`.

# Track 1 — Skip n-gram second-moment decay until the first update

On one 8×H100 node, skipping two no-op decay loops reduced mean training time from **25.9378 s to 25.8871 s** at the same 1,499 steps. All 16 matched seeds ran faster, with a mean saving of **50.69 ms (0.195%)**. Mean validation loss was **3.278231**. This measures the incremental change against [open PR #435](https://github.com/KellerJordan/modded-nanogpt/pull/435) at `dd61f53`.

## Change

This builds on [#435 at dd61f53](https://github.com/KellerJordan/modded-nanogpt/commit/dd61f53678df3d6a39c91cc226c2109e98e7def7). The n-gram table replays missing Adam second-moment decays when an owner merges gradients or a prefetch brings a row current. Before a row's first update, its FP32 second moment is positive zero. Every beta2 multiplier in this schedule is finite and positive. Replaying any number of those multiplications leaves that value unchanged.

[Two loop bounds](replay435.patch) now check the update count in the upper bits of the row metadata. Checking the timestamp alone would miss untouched rows that were already prefetched. The kernels still write the original timestamps and perform the first update. Previously trained rows replay all factors in the same order. The data stream, training schedule and timing boundary are unchanged.

## Primary experiment

The four sequential blocks ran in a single allocation. Each used a fresh eight-rank launch. Within a block, #435's screening driver reset training state for each seed. Each paired seed occupied the same position in both blocks. We fixed the schedule and reported every run, including runs above 3.28.

| Order | Seeds | Baseline ms | Patched ms | Mean saved | Faster pairs |
|---|---|---:|---:|---:|---:|
| Baseline then patch | 650–657 | 25940.125 | 25884.125 | 56.000 ms | 8/8 |
| Patch then baseline | 658–665 | 25935.500 | 25890.125 | 45.375 ms | 8/8 |
| Both | 650–665 | 25937.813 | 25887.125 | 50.688 ms | 16/16 |

Paired savings ranged from 41 to 76 ms. The descriptive 95% paired t interval is 45.63 to 55.75 ms. The later baseline block was 4.63 ms faster than the earlier one with different seeds. The direction held in both orders, but the shared blocks limit independence. Timing follows #435, including the final on-clock preparation and synchronization and excluding the validation forward. No warmup or diagnostic timings enter this table.

| Run | Mean NLL | Sample SD | Runs above 3.28 | One-sided p for mean below 3.28 |
|---|---:|---:|---:|---:|
| Baseline | 3.278186 | 0.001899 | 2/16 | 0.000832 |
| Patch | 3.278231 | 0.001847 | 3/16 | 0.000817 |

The candidate mean increased by 0.0000453. Its one-sample Student t statistic is −3.832 with 15 degrees of freedom. Candidate seeds 650, 658 and 659 exceeded 3.28 individually. The change targets runtime. We make no claim of better model quality.

## Matched pilots

Each row below summarizes comparisons within a single eight-H100 job. Both arms ran all 1,499 steps with 411,566,080 training targets. The reported metric is #435's training time. Both arms used the same locally staged FA3 binary with the upstream digest check. The loader substitution is confined to the experiment harness.

| Seeds and order | Baseline ms | Patched ms | Mean saved | Baseline NLL | Patched NLL | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| 612–615, baseline outside | 26035.75 | 25995.25 | 40.50 ms | 3.2795285 | 3.2783878 | 4/4 |
| 620–623, patched outside | 26040.50 | 25992.25 | 48.25 ms | 3.2769017 | 3.2770392 | 4/4 |

[Per-seed results and order effects](pairs.csv) include all trials. The pilot blocks share execution conditions, so the eight wins should not be treated as eight independent replications.

## Numerical validation

In a separate [instrumented 1,499-step run](diagnostics.json), both implementations received identical real inputs. Each rank compared the affected rows after 458 updates and 458 prefetches. All weight, second-moment and packed metadata checks passed, including the final full table. About 9.73% of merge entries and 9.66% of prefetch entries had no updates. These proportions count requests. They are not speedup estimates.

Independent trainings vary even at fixed seeds. Four repetitions of the unmodified baseline gave a mean absolute paired loss difference of 0.001216. The corresponding difference in the first pilot was 0.001246. Bit equality applies to the sparse state under matched inputs only. Diagnostic timings are excluded.

## Reproduction and attribution

[Prepare the exact comparison](reproduce_balance.sh) from a checkout containing commit dd61f53678df3d6a39c91cc226c2109e98e7def7. Use the [#435 environment](https://github.com/KellerJordan/modded-nanogpt/tree/dd61f53678df3d6a39c91cc226c2109e98e7def7/records/track_1_short/2026-12-21_WindowSchedule_PairedReach_1499), with polar-switch pinned at 6f382f1e4583804c62a2ebaa44917995bea8111f. Set DATA_PATH to the absolute root containing data/fineweb10B. The portable script uses the upstream FA3 loader with its binary digest check. Our offline cluster used the same pinned binary through a local import. Preparation and kernel identity have been checked locally. The portable launcher itself has not been run on a GPU. A fresh preparation of the diagnostic produced the same training files as the measured diagnostic apart from the FA3 import.

```sh
bash reproduce_balance.sh /path/to/modded-nanogpt /fresh/output --run
```

The script uses a single eight-H100 allocation and the same ABBA schedule as the full test, with two groups of eight paired seeds. With both optional flags omitted, the script only prepares the two trees. For a separate diagnostic run, substitute `--diagnose` for `--run` and choose a fresh output directory. The diagnostic generator accepts only the pinned upstream or offline FA3 loader and requires identical loaders on the two sides. Diagnostic output must stay out of the timing comparison. The step count and final validation window come from #435. The #433 baseline incorporates earlier work in #430, #422 and #416. The direct baseline is the open #435 branch. No absolute time comparison with the merged master record is implied.

For transparency, the candidate's one-sided Student t p-values for mean NLL below 3.28 were 0.0759 and 0.00895 for the two four-pair pilots respectively. They are reported separately, including every run. The [rules for systems changes](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md#rules) waive the significance requirement for purely computational improvements that do not change the ML. The 16-pair experiment above is the primary test.

## Who contributed what

[PR #435](https://github.com/KellerJordan/modded-nanogpt/pull/435) combines [#433](https://github.com/KellerJordan/modded-nanogpt/pull/433), the window schedule from [#421](https://github.com/KellerJordan/modded-nanogpt/pull/421), and the hit-scaled sparse Adam and paired reach work in [#423](https://github.com/KellerJordan/modded-nanogpt/pull/423) and [#418](https://github.com/KellerJordan/modded-nanogpt/pull/418). The hit count introduced by that work enables this fast path. This patch adds no new fields and changes only the two replay loop bounds and their comments.

## Verify the evidence

Run `python3 -B verify.py` in the standalone evidence directory with Python 3.10 or later. The verifier checks the archive manifest, each original log's embedded source, all 48 trial JSONs, seed order, timings, losses and the paired table, then recomputes each experiment's statistics independently. The ten original training logs match the SHA-256 digests on the training volume. Only the console excerpts replace hardware UUIDs with local device indices. The separate numerical diagnostic is excluded from those 48 runs.

The primary comparison used eight NVIDIA H100 80GB HBM3 GPUs with driver 595.58.03, PyTorch 2.10.0+cu128 and Triton 3.6.0. They used the original FineWeb streams, 411,566,080 training targets per trial and the standard 10,485,760 validation targets. The portable launch uses the upstream loader for FA3 revision `64c1e6d1f2780e7931839f41426ddcdb564a7cb9`. The local path used during measurement retained its binary SHA-256 check. No compiler or training-schedule flags were added by the patch.

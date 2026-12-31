# Track 2 · 761.834 s with fewer FA3 offsets and fast FP8 MLP gradients

This work is part of the final project for the **Convex and Nonlinear Optimization** course at **Shanghai Innovation Institute** (上海创智学院).

Eight matched seeds on one 8×H100 node saved **27.358 s (3.47%)** on average over [#460](https://github.com/KellerJordan/modded-nanogpt/pull/460) at [3eddb98](https://github.com/KellerJordan/modded-nanogpt/tree/3eddb98237217c1dfe83aa81ea1024f2885a249a). All runs used 4,150 updates. The candidate mean validation loss was **2.918704** with a one-sided p-value of **0.00729** against 2.92. This is a single-node result. Timing and loss can vary on other nodes.

| Arm | Runs | Training seconds, mean ± SD | Final loss, mean ± SD | Mean peak allocated GiB |
|---|---:|---:|---:|---:|
| A · #460 | 8 | 789.192 ± 0.206 | 2.918518 ± 0.001040 | 49.624 |
| B · this change | 8 | 761.834 ± 0.264 | 2.918704 ± 0.001137 | 49.624 |

[Paired results](pairs.csv) · [Full statistics](statistics.json) · [Training logs](logs/) · [Launch order and checksums](sessions.csv) · [Timing intervals](intervals.csv)

## What changed

1. **Trim unused training offsets.** FA3 work scales with the number of sequence slots, including repeated terminal offsets. After constructing the token buffers and bigram inputs, slice the training offset tensor to `32 + local_tokens // 512` entries if the leading zero and all document ends fit. Keep the original tensor when the smaller shape would overflow. The validation loader bypasses the slice. This adapts the [Track 1 observation in #246](https://github.com/KellerJordan/modded-nanogpt/pull/246) by @chrisjmccormick to Medium.
2. **Use fast accumulation for two FP8 products.** The existing MLP path for at least 32,768 local tokens uses `use_fast_accum=True` for dH and dX. Both weight-gradient matrix products still use BF16. dH affects dZ, so dW₁ can change too. This changes numerical precision during training. The 16,384-token MLP path, MLP forward operations and validation arithmetic are unchanged.

The two training files have 10 added and 2 removed lines. Token selection, optimizer, batch and window schedules, update count, compiler configuration and clocks are unchanged. See the [incremental patch](training.diff).

| Local tokens | Parent slots | New slots | Most used, including zero |
|---:|---:|---:|---:|
| 16,384 | 128 | 64 | 54 |
| 32,768 | 128 | 96 | 85 |
| 49,152 | 256 | 128 | 120 |
| 65,536 | 256 | 160 | 159 |

The [CPU audit](checks/v04-verified.json) replays the parent's document selection and schedule. It checks the trainer diff, hashes the common pre-slice token buffers, verifies every retained boundary and restores the original offsets byte for byte. Across 33,200 rank batches it removed 3,011,072 unused terminal entries. No training or warmup batch took the fallback. Four constructed overflow cases retained their original arrays. The sweep covers 1,905,262,592 training targets. Each validation uses the same 10,485,760 targets.

## Method and results

The [design](design.md) and [source hashes](plan.json) were fixed before the first confirmation run. Odd seeds ran AB, even seeds BA. Each arm launched a fresh eight-rank torchrun process on the same devices in one allocation. Both arms used the same compiler caches.

**Log privacy.** The [manifest](sessions.csv) lists the run order and checksums of the published logs. We verified the same eight devices and sequential execution against the private records before export. The public files omit device fingerprints and absolute times, so the physical allocation cannot be independently identified from them. In each of the 24 logs, only the startup header was redacted. It retains the software versions, GPU indices and model. The embedded source and all output from the seed line onward, including every timing and validation result, are byte-for-byte unchanged.

The score is the synchronized `train_time` on the final validation line. It excludes compilation, warmup and validation. Every pair matched at step 0 and passed the inherited warmup reset check. Per-run peak allocation is the maximum across eight ranks, then averaged over seeds. The sample unit is the seed pair.

| Seed | Order | A (s) | B (s) | Saved (s) | A loss | B loss |
|---:|:---:|---:|---:|---:|---:|---:|
| 911 | AB | 788.780 | 761.491 | 27.289 | 2.91692352 | 2.91671586 |
| 912 | BA | 789.228 | 761.386 | 27.842 | 2.91777992 | 2.91822982 |
| 913 | AB | 789.083 | 761.837 | 27.246 | 2.91950822 | 2.91914630 |
| 914 | BA | 789.259 | 762.154 | 27.105 | 2.91934443 | 2.91948414 |
| 915 | AB | 789.466 | 761.983 | 27.483 | 2.91770029 | 2.91837311 |
| 916 | BA | 789.361 | 761.898 | 27.463 | 2.91951227 | 2.91917968 |
| 917 | AB | 789.126 | 762.021 | 27.105 | 2.91943121 | 2.92050362 |
| 918 | BA | 789.231 | 761.899 | 27.332 | 2.91794395 | 2.91800022 |

- All eight pairs were faster. Mean saving was 27.358 s with sample SD 0.241 s and paired 95% Student interval [27.157, 27.560] s. Two-sided paired t(7) = 320.95, p = 7.53×10⁻¹⁶. The two-sided Welch check ignores pairing and gives p = 3.00×10⁻²⁵. The one-sided exact sign test gives p = 0.00390625.
- AB pairs saved 27.281 s on average and BA pairs saved 27.436 s. Omitting any one pair leaves at least 27.289 s mean savings. The lowest leave-one-out 95% lower endpoint is 27.105 s.
- The one-sided 99% upper bound for mean B loss is 2.919909. Seed 917 finished at 2.92050362 and is included. The one-sided test concerns the mean. The baseline p-value is 0.00250. Mean B − A loss is +0.000186 with paired 95% interval [−0.000242, +0.000614]. The data do not establish loss equivalence.
- The candidate keeps 0.001296 mean margin below 2.92. For scale, the parent improved from 2.929087 at 4,000 updates to 2.918518 at 4,150 over 33.409 s. Both arms completed all 150 of those updates. These observations do not measure a shortened schedule.

## Development and controls

The following [development runs](development/results.csv) used seeds 1001 and 1002. They share earlier baseline runs. The offset-only and combined runs alternated in ABBA order with respect to each other. Their [training logs](development/) are separate from confirmation. The second row isolates the offset change. The third measures the combined effect. We did not run a fast-accumulation-only training arm.

| Version | Seconds | Saving vs parent | Loss |
|---|---:|---:|---:|
| #460 | 789.301 | — | 2.918656 |
| Offsets only (`v03`) | 779.316 | 9.985 | 2.917988 |
| Both changes (`v04`) | 762.690 | 26.611 | 2.918663 |

Earlier output-head and projection prototypes on the same development seeds saved only 4.25–4.56 s. They are absent from the submitted code. Short communication experiments and isolated kernels were used for screening only.

The FA3 test uses synthetic Q/K/V on sampled FineWeb document lengths. For the selected `cap` mode, output, dK and dV matched byte for byte in 256/256 checks. dQ matched in 224/256, versus 225/256 when repeating the parent. The maximum relative L2 difference in dQ was 5.61×10⁻⁷, versus 9.89×10⁻⁷ on repeat. The other measured trimming modes are outside this patch.

The [MLP test](checks/mlp-check.txt) uses three shapes, eight GPUs and three inputs per device, including a zero second weight and a stress case. All 72 forward outputs and dW₂ values were byte-identical for the same inputs. The largest relative L2 differences were 0.00857 or less for dX and 0.00249 or less for dW₁. All values were finite. Neither component test implies a bitwise-identical training trajectory.

### Historical control

[Record 18](https://github.com/KellerJordan/modded-nanogpt/pull/188) is the published Medium reference. We separately ran [the compatibility copy from #460](../2026-12-29_FusedQKMedium/candidate-X/historical/source/) after the eight pairs on the same GPUs. It pins FA3, sets the seed and logs more digits. The historical trainer runs 4,740 updates. This two-seed comparison includes all intervening work and is descriptive only.

| Seed | Record 18 (s) | B (s) | Difference (s) | Record 18 loss | B loss |
|---:|---:|---:|---:|---:|---:|
| 911 | 1046.422 | 761.491 | 284.931 | 2.91710782 | 2.91671586 |
| 918 | 1046.428 | 761.899 | 284.529 | 2.91688037 | 2.91800022 |

## Reproduction

From this record directory in the checked-out branch, use Python 3.9+ with SciPy 1.13.1 or compatible and assertions enabled. The first command verifies the archived files. The second checks the 18 confirmation and historical logs, verifies the six development logs separately and recreates the tables. No GPU or network is needed for either.

```bash
sha256sum -c SHA256SUMS
python3 -B analyze.py
python3 -B checks/ragged.py --out checks/ragged-results --summarize
python3 -B checks/mlp_check.py src v04 checks/mlp-results --summarize
```

For fresh runs, use a checkout containing the #460 parent commit. The staging script retrieves parent and historical files from Git, copies the candidate from the repository root and checks all hashes. Omit `--run` to stage only. Each output directory must be new.

We used eight H100 80 GB HBM3 GPUs, Python 3.12.10, PyTorch 2.10.0+cu128, Triton 3.6.0, NCCL 2.27.5, cuBLAS 12.8.4.1, NumPy 2.6.0, kernels 0.16.1 and huggingface-hub 1.29.0. Use the repository [installation instructions](../../../README.md) with the CUDA 13 runtime and the [pinned FA3 revision](https://huggingface.co/devenpzak/flash-attn3-12864/tree/64c1e6d1f2780e7931839f41426ddcdb564a7cb9). Our node used the pre-cached offline build. Both trainers check the shared object digest. Use the original FineWeb10B files. From the repository root, `python data/cached_fineweb10B.py 40` prepares the 40 training shards plus validation.

```bash
# Start here in the record directory, in the training environment.
set -e
export DATA_PATH="$(cd ../../.. && pwd)"
export SCRATCH=/path/to/new/scratch
mkdir -p "$SCRATCH"
(cd "$DATA_PATH/data/fineweb10B" && sha256sum -c "$DATA_PATH/records/track_2_medium/2026-12-31_TrimFA3FastFP8/fineweb.sha256")
unset DISABLE_FP8 PYTHONOPTIMIZE
for seed in 911 912 913 914 915 916 917 918; do
  python3 -B reproduce.py --seed "$seed" --data-path "$DATA_PATH" --out "$SCRATCH/pair-$seed" --run
done
for seed in 911 918; do
  python3 -B reproduce.py --historical --seed "$seed" --data-path "$DATA_PATH" --out "$SCRATCH/history-$seed" --run
done
# Run in an environment with SciPy.
python3 -B analyze.py --reruns "$SCRATCH"
```

For the standalone checks, stage a pair first. `DATA_PATH` points to the directory containing `data/fineweb10B/`. Use the same training environment and eight GPUs for the final two commands.

```bash
python3 -B reproduce.py --seed 911 --out "$SCRATCH/staged"
python3 -B checks/padding.py --src "$SCRATCH/staged/src" --candidate "$SCRATCH/staged/v04" --tokens
torchrun --standalone --nproc_per_node=8 checks/ragged.py --lengths checks/lengths.json --out "$SCRATCH/fa3"
torchrun --standalone --nproc_per_node=8 checks/mlp_check.py "$SCRATCH/staged/src" "$SCRATCH/staged/v04" "$SCRATCH/mlp"
```

## Credits

This work builds directly on @WIZIHZKD's [#460](https://github.com/KellerJordan/modded-nanogpt/pull/460), @lglglang's [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457) and [#449](https://github.com/KellerJordan/modded-nanogpt/pull/449), @Recqvq's [#440](https://github.com/KellerJordan/modded-nanogpt/pull/440) and their predecessors. The FA3 slot-count idea has prior art in @chrisjmccormick's [#246](https://github.com/KellerJordan/modded-nanogpt/pull/246). Only the changes relative to #460 are attributed to this submission.

# Track 1: Near-sighted attention for paired layers (-0.44s, -1.09% same hardware, n=12)

## Summary

The paired-head layers 0, 2 and 5 now look back 64 tokens in stages 1-3 and 128 tokens after that. In record 92 ([#360](https://github.com/KellerJordan/modded-nanogpt/pull/360), the current record) their look-back grows to 384 tokens. Nothing else changes.

![Paired-layer look-back schedule: layers 0, 2, 5 reach 64 then 128 tokens instead of up to 384](paired_schedule.png)

## Result

12 runs of this PR, interleaved with 6 runs of record 92 on the same 8xH100 node in one session; every run counts.

| Run | N | Time (s) | Validation loss | p (mean ≤ 3.28) |
|---|---:|---:|---:|---:|
| Record 92, same node, interleaved | 6 | 40.443 ± 0.058 | 3.27558 ± 0.00117 | |
| This PR | 12 | 40.004 ± 0.059 | 3.27648 ± 0.00108 | 1.0e-7 |

**0.439 s faster (1.09%, Welch p = 1.3e-8)** at +0.89 millinats, which is within run-to-run noise.

This PR meets all record rules: the mean loss is below 3.28 (p = 1.0e-7), the time is measured against record 92 on the same hardware, and every run counts.

## How it works

Reading the diagram from left to right:

- **Paired layers 0, 2, 5:** these layers see every token twice, so a look-back of 64 tokens is 128 positions in the attention kernel.
- **Look-back chart, gray:** in record 92 these layers look back 64 → 192 → 320 → 384 tokens as training goes on.
- **Look-back chart, purple:** this PR uses 64 tokens up to step 1107 and 128 for the last 87 steps and the final validation.
- **Gray area:** the attention work this PR removes. All other layers, the data and the schedule stay as in record 92.
- **Less attention:** the attention kernel does less work in these three layers; the model and its parameters are unchanged.
- **Results:** 0.44 s faster on 8xH100, with loss within noise.
- **Code:** the window is a per-stage setting of its own and is part of each stage's CUDA-graph key, so every stage replays with its own window.

## How we found it

Steps 1-4 ran on our single-GPU RTX 5090 port of record 92, comparing each change with the record on the same seeds.

1. **Seeing further does not help.** In record 92 the short layers see at most 384 tokens, while the long layers 3 and 10 see 1,664 in training and 2,560 at validation. We let all 7 attention layers see 2,560 tokens. The loss did not improve (+1.6 millinats).
2. **These layers only look close.** We measured where attention lands in a trained model. Layers 0, 2 and 5 put 85-89% of it within 64 tokens and only ~2% beyond 256, although they can see 384.
3. **So we cut their window.** At 128 tokens the loss barely moved (+0.3 millinats) and training was 1.5% faster. At 64 tokens it was 2.5% faster but the loss rose by 1.5 millinats. Training at 64 and widening the window only for validation broke the model (+108 millinats): the layers must be scored with the window they were trained with.
4. **64 first, 128 at the end.** This schedule kept the loss of the 128 cut (+0.3 millinats) and was 1.8% faster (4 seeds).
5. **On 8xH100.** A 128 window everywhere saved 0.27 s. The schedule saved 0.44 s, so it is this PR.

## Size and files

51 changed lines in 6 files, plus a startup line that prints the schedule. Logs and scripts: `records/track_1_short/2026-12-06_PairedWindowScheduleOn92/`.

## Look-back by stage (tokens)

| | Stage 1 | Stage 2 | Stage 3 | Taper | Extension | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| Record 92 | 64 | 192 | 320 | 320 | 384 | 384 |
| This PR | 64 | 64 | 64 | 128 | 128 | 128 |

`PAIRED_REACH_STAGES` (default `64,64,64,128,128`) sets it; `0,0,0,0,0` restores record 92. At startup rank 0
prints `PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128 record=64,192,320,320,384 layers=0,2,5`.

## Files

- `this_pr/` (12 logs) and `baseline/` (6 logs of record 92 at `4ea6b93`); `pool.log` shows the interleaved order.
- `statistics.md`: the output of `pool_statistics.py` on these logs.
- `node.sh smoke | pool <this PR> <baseline>`: stack check, data, then `gpu_check.py` and one run, or the pool.
- `run_pool.sh`: interleaved runs, two of this PR per run of record 92.
- `pool_statistics.py`: counts every log (1194 steps each), checks the startup line, rule 2 (one-sided p < 0.01 under
  3.28) and the time difference (Welch).
- `gpu_check.py`: FA3 at these layers' shapes against an fp32 reference (output and gradients) at every capped window.
- `paired_schedule.png`: the figure above.

## Reference

This work is part of my master's lab rotation at Heinrich Heine University Düsseldorf (HHU), under the supervision of Prof. Paul Swoboda (@pawelswoboda). Special thanks to him for his supervision and support.

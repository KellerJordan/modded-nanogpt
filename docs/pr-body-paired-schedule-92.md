<!-- PR title: Track 1: Paired-layer look-back schedule (-0.44s, -1.09% same hardware, n=12) -->

## Summary

The paired-head layers 0, 2 and 5 now look back 64 tokens in stages 1-3 and 128 tokens after that. In record #92 their look-back grows to 384 tokens. Nothing else changes.

![Paired-layer look-back schedule: layers 0, 2, 5 reach 64 then 128 tokens instead of up to 384](https://raw.githubusercontent.com/x4ahmed/modded-nanogpt/0862a6b5b55f13a23c43883a782a232f18eae7cd/records/track_1_short/2026-12-06_PairedWindowScheduleOn92/paired_schedule.png)

## Result

12 runs of this PR, interleaved with 6 runs of record #92 on the same 8xH100 node in one session; every run counts.

| Run | N | Time (s) | Validation loss | p (mean ≤ 3.28) |
|---|---:|---:|---:|---:|
| #92, same node, interleaved | 6 | 40.443 ± 0.058 | 3.27558 ± 0.00117 | |
| This PR | 12 | 40.004 ± 0.059 | 3.27648 ± 0.00108 | 1.0e-7 |

**0.439 s faster (1.09%, Welch p = 1.3e-8)** at +0.89 millinats, which is within run-to-run noise.

This PR meets all record rules: the mean loss is below 3.28 (p = 1.0e-7), the time is measured against #92 on the same hardware, and every run counts.

## How it works

Reading the diagram from left to right:

- **Paired layers 0, 2, 5:** these layers see every token twice, so a look-back of 64 tokens is 128 positions in the attention kernel.
- **Look-back chart, gray:** in record #92 these layers look back 64 → 192 → 320 → 384 tokens as training goes on.
- **Look-back chart, purple:** this PR uses 64 tokens up to step 1107 and 128 for the last 87 steps and the final validation.
- **Gray area:** the attention work this PR removes. All other layers, the data and the schedule stay as in #92.
- **Less attention:** the attention kernel does less work in these three layers; the model and its parameters are unchanged.
- **Results:** 0.44 s faster on 8xH100, with loss within noise.
- **Code:** the window is a per-stage setting of its own and is part of each stage's CUDA-graph key, so every stage replays with its own window.

## How we found it

Steps 1-4: single RTX 5090, port of #92, paired seeds.

1. **More look-back:** all layers at 2,560 tokens gave no gain (+1.6 millinats).
2. **Where attention lands:** layers 0, 2, 5 put 85-89% within 64 tokens, ~2% beyond 256 (of 384).
3. **Cut the window:** 128 tokens: +0.3 millinats, -1.5% time. 64 tokens: +1.5 millinats, -2.5%. 64 in training, wide at validation: +108 millinats (train and validate alike).
4. **Schedule:** 64, then 128 in the last stages: +0.3 millinats, -1.8% (4 seeds).
5. **8xH100:** 128 everywhere: -0.27 s. Schedule: -0.44 s (this PR).

## Size and files

51 changed lines in 6 files, plus a startup line that prints the schedule. Logs and scripts: `records/track_1_short/2026-12-06_PairedWindowScheduleOn92/`.

## Reference

This work is part of my master's lab rotation at Heinrich Heine University Düsseldorf (HHU), under the supervision of Prof. Paul Swoboda (@pawelswoboda). Special thanks to him for his guidance and support.

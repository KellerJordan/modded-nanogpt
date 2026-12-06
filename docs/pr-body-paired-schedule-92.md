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

These layers attend over two interleaved copies of each token, so the FA3 window is twice the look-back. One window value per stage is passed through `ForwardScheduleConfig.ws_paired` and the CUDA-graph step key. Stage 3 and the taper share the other layers' windows, but not this one. Validation uses 128, the same as the end of training.

## Size and files

51 changed lines in 6 files, plus a startup line that prints the schedule. Logs and scripts: `records/track_1_short/2026-12-06_PairedWindowScheduleOn92/`.

## Reference

This work is part of my master's lab rotation at Heinrich Heine University Düsseldorf (HHU), under the supervision of Prof. Paul Swoboda (@pawelswoboda). Special thanks to him for his guidance and support.

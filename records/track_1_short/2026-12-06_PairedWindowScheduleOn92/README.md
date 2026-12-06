# Paired-layer reach schedule (64 tokens, then 128 late) on record #92: 8xH100 test kit

The node kit for the same-node test of this branch (`experiment/paired-schedule-92-h100`) against record #92
(`4ea6b93`, upstream master, about 40.2 s on our earlier Nebius pool). Target: a record PR on #92.

## The change
Layers 0, 2 and 5 use paired-head attention: two interleaved copies of the stream, so their FA3 window counts
doubled positions and they reach ws_short / 2 tokens back. A trained model puts 85-89% of these layers' attention
within 64 tokens. This branch caps their reach per stage: 64 tokens through stage 3, 128 in the taper, the extension
and the final validation (FA3's backward uses the same window). Rotary tables, attention scale and the other layers
keep record #92's windows.

| | Stage 1 | Stage 2 | Stage 3 | Taper | Extension | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| Record #92 reach (tokens) | 64 | 192 | 320 | 320 | 384 | 384 |
| This branch | 64 | 64 | 64 | 128 | 128 | 128 |

Stage 3 and the taper share ws_short but not the reach, so the paired window travels as its own value:
`ForwardScheduleConfig.ws_paired` (set by the training manager per stage) and a field of the CUDA step-graph key.
`PAIRED_REACH_STAGES` (default `64,64,64,128,128`) sets it; `0,0,0,0,0` restores record #92.

RTX 5090 port of #92 (seeds 1000-1003): +0.27 mnat, -1.80%, the best paired-window setting there (window 128:
+0.32 mnat, -1.46%; window 64: +1.53 mnat, -2.46%).

## Files
- `node.sh smoke | pool <candidate> <baseline>`: stack check (torch 2.10.0+cu128, 8x H100, driver >= 580), data,
  offline FA3 cache, then `gpu_check.py` + one run, or the pool.
- `run_pool.sh`: interleaved legs (2 candidate per baseline), this branch vs record #92 at `4ea6b93` from
  `../modded-nanogpt-record-92`; logs land in `this_pr/` and `baseline/`. Planned: `pool 12 6`.
- `pool_statistics.py`: every log counts (1194 steps each); checks the proof line
  (`PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128 ...`), rule 2 (one-sided
  p < 0.01 under 3.28) and rule 4 (Welch).
- `gpu_check.py`: the pinned FA3 at the paired layers' shapes against an fp32 reference (output, dq, dk, dv) at every
  capped stage window (128 vs 384 and 640; 256 vs 640 and 768), and that each differs from the uncapped output.

# Paired-layer window cap (reach 128 tokens) on record #92: 8xH100 test kit

Not a record write-up: the node kit for the same-node test of this branch (`experiment/paired-window-92-h100`)
against record #92 (`4ea6b93`, upstream master, about 40.2 s on our earlier Nebius pool). Supporting evidence for
the main test on PR #414 (`experiment/paired-window-h100`, kit `2026-12-06_PairedWindow128On414`).

## The change
Layers 0, 2 and 5 use paired-head attention: two interleaved copies of the stream, so their FA3 window counts
doubled positions and they reach ws_short / 2 tokens back. This branch caps their reach at 128 tokens: FA3 window
min(ws_short, 256), every stage and the final validation (FA3's backward uses the same window). Rotary tables,
attention scale and the other layers keep record #92's windows. Record #92 has no SSMax and no truncated backward,
so the window is the whole change.

| | Stage 1 | Stage 2 | Stage 3 | Taper | Extension | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| Record #92 reach (tokens) | 64 | 192 | 320 | 320 | 384 | 384 |
| This branch | 64 | 128 | 128 | 128 | 128 | 128 |

`PAIRED_REACH` (default 128 on this branch) sets the reach; `PAIRED_REACH=0` restores record #92.

RTX 5090 port of #92 (experiment/paired-window, seeds 1000-1003): +0.32 mnat, -1.46% (-12.5 s).

## Files
- `node.sh smoke | pool <candidate> <baseline>`: stack check (torch 2.10.0+cu128, 8x H100, driver >= 580), data,
  offline FA3 cache, then `gpu_check.py` + one run, or the pool.
- `run_pool.sh`: interleaved legs (2 candidate per baseline), this branch vs record #92 at `4ea6b93` from
  `../modded-nanogpt-record-92`; logs land in `this_pr/` and `baseline/`. Planned: `pool 12 6`.
- `pool_statistics.py`: every log counts (1194 steps each); checks the proof line
  (`PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 ...`), rule 2 (one-sided p < 0.01 under 3.28)
  and rule 4 (Welch).
- `gpu_check.py`: the pinned FA3 at the paired layers' shapes with window 256 against an fp32 reference (output,
  dq, dk, dv), and that the output differs from the uncapped window's, on every GPU.

# Paired-layer window cap on record #92, 8xH100 (branch experiment/paired-window-92-h100)

**Status (2026-12-06):** built, CPU-tested (7/7), not yet run on a GPU. Base: record #92 `4ea6b93` (upstream
master; same-node record runs in our 2026-11-16 pool: 40.235 +/- 0.017 s, val 3.27608 +/- 0.00136, n=9).
Setting: reach 128 on the paired layers 0, 2, 5, as in pool 1. Role: pool 4 of the plan, supporting evidence (user
2026-12-06: "yes, build it"); the main test is pool 1 on PR #414 (`experiment/paired-window-h100`).
Node kit: `records/track_1_short/2026-12-06_PairedWindow128On92/`.

## Evidence before the node (RTX 5090)
- #92 port (experiment/paired-window, seeds 1000-1003): R=128 +0.32 mnat, -1.46% (-12.5 s).
- #414 port (experiment/pr-paired-window, 8 pairs): +0.40 +/- 0.18 mnat, -1.91% (-14.4 s).

## What runs
- `track_1_short/config.py`: `PAIRED_REACH` (environment, default 128 on this branch; 0 = record #92; multiple of
  64), `paired_window_tokens(ws_short)` = min(ws_short, 2 * reach) in doubled positions, `paired_reach_proof_line()`.
- `model/gpt.py` forward: the paired layers' FA3 window = paired_window_tokens(ws_short), every stage and the final
  validation (128/256/256/256/256, validation 256, vs the record's 128/384/640/640/768). Record #92 has no SSMax
  and no truncated backward, so that is the whole change; CUDA-graph keys and warmup are the record's (the window is a
  function of ws_short).
- `train_gpt.py`: rank 0 prints `PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128
  record=64,192,320,320,384 layers=0,2,5`.

## Tests (CPU, `C:/Users/Ahmed/anaconda3/python.exe -m unittest discover -s tests -p 'test_*.py'`)
7 tests: default and windows, proof line, environment values (subprocess), gpt.py's window block run from its own
source on every stage and at validation (knob off = record #92's list, on = capped on 0/2/5 only), wiring,
pool_statistics (1194 steps, proof-line regexes vs the printed line and not the source), kit paths and refusal of
an inherited PAIRED_REACH.

## Pool plan (pre-registered)
- `node.sh smoke` (gpu_check + one run, not in the pool), then `node.sh pool 12 6`: 12 candidate + 6 record legs,
  interleaved, every leg counts.
- Why 12: record #92 sits 3.9 mnat under 3.28; at +0.3 mnat and SD 1.4 mnat per run, 12 legs give t of about 9
  (rule 2 near certain). Time: the record's run SD is about 0.02-0.04 s, so a 0.2 s saving shows at 12 vs 6.
- Forecast: time -0.2 to -0.6 s of ~40.2 s (the 5090's -1.46% times the 0.6-1.0 port-to-H100 ratio); loss +0 to
  +0.7 mnat.
- Reading: supporting evidence in the #414 PR ("the same cap on record #92: ..."); no PR of its own.

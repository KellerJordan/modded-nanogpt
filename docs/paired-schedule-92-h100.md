# Paired-layer reach schedule on record #92, 8xH100 (branch experiment/paired-schedule-92-h100)

**Status (2026-12-06):** pool 12+6 DONE on 8xH100: rule 2 passes, -0.439 s (-1.09%) vs record #92, Welch
p 1.3e-8. This is the #92 record PR. Base: record #92 `4ea6b93` (upstream master;
same-node record runs in our 2026-11-16 pool: 40.235 +/- 0.017 s, val 3.27608 +/- 0.00136, n=9). Setting: paired
layers 0, 2, 5 reach 64,64,64,128,128 tokens by stage (validation 128). User 2026-12-06: "build it for #92, I am trying
to open a new PR here" (the best #92 point on the 5090). Branched from experiment/paired-window-92-h100 (window 128,
pool 4), which stays as the comparison. Node kit: `records/track_1_short/2026-12-06_PairedWindowScheduleOn92/`.

## Evidence before the node (RTX 5090, #92 port, seeds 1000-1003)
| Setting | Loss | Time | Net (1.2 mnat per 1%) |
| --- | --- | --- | --- |
| 64,64,64,128,128 | +0.27 mnat | -1.80% | 1.58% |
| 128 | +0.32 mnat | -1.46% | 1.19% |
| 64 | +1.53 mnat | -2.46% | 1.19% |
On the #414 port the schedule fell behind (+1.30 mnat, net 0.67%), so the #414 PR keeps window 128.

## What runs
- `track_1_short/config.py`: `PAIRED_REACH_STAGES` (environment, default 64,64,64,128,128; 0 = the record in that
  stage; multiples of 64), `stage_paired_window(stage)` = min(ws_short, 2 * reach) in doubled positions,
  `paired_reach_proof_line()`.
- `training.py`: the manager sets `ws_paired` at reset and on every schedule advance; `get_forward_args` passes it in
  `ForwardScheduleConfig.ws_paired`. `model/gpt.py` sets the paired layers' FA3 window to it (backward exact).
- `perf/cuda_graphs`: `StepGraphKey.ws_paired` (from the stage in `step_graph_key`, from the config in `live_key`):
  stage 3 and the taper share ws_short but not the window. Keys per stage are unchanged in number (the stages already
  differ in batch), so the warmup plan is the record's.
- `train_gpt.py`: rank 0 prints `PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128
  record=64,192,320,320,384 layers=0,2,5`.

## Tests (CPU, `C:/Users/Ahmed/anaconda3/python.exe -m unittest discover -s tests -p 'test_*.py'`)
8 tests: default and per-stage windows (stage 3 vs taper), proof line, environment values (subprocess), gpt.py's
window block from its own source per stage and at validation (knob 0 = record #92's list), step-graph keys per step
follow the stage's window over the whole 1194-step schedule, wiring (manager, config, live key, proof print),
pool_statistics (1194 steps, proof-line regexes), kit.

## Pool plan (pre-registered)
- `node.sh smoke` (gpu_check at all 4 capped windows + one run, not in the pool), then `node.sh pool 12 6` in one
  command; the user watches it live and may stop for a bad trend (no-go), not for a good one.
- Why 12: #92 sits 3.9 mnat under 3.28; at +0.3 mnat and SD 1.4 mnat, t of about 9 (rule 2 near certain). Time SD
  about 0.02-0.04 s, so a 0.1 s saving shows at 12 vs 6.
- Forecast: time -0.15 to -0.5 s of ~40.2 s; loss +0 to +0.7 mnat. Compare with pool 4 (window 128) on the same node.
- Go: rule 2 passes and the candidate is faster (Welch p < 0.01) -> record PR on #92.

## Result (Nebius 8xH100, 2026-12-06, pool 12+6, logs `../h100-logs/paired-schedule-on-92`)
Smoke: GPU CHECK PASSED (all 4 capped windows), proof line present, 3.2761 / 40.129 s (not counted). Pool
20:03-21:06 UTC, legs ~3.3 min, POOL DONE candidate=12 baseline=6; all 18 logs pass pool_statistics' checks (1194
steps, proof line on candidates only, record commit on baselines).

| Arm | n | val_loss | train_time |
| --- | --- | --- | --- |
| Schedule 64,64,64,128,128 | 12 | 3.276475 +/- 0.001075 | 40.004 +/- 0.059 s |
| Record #92 (4ea6b93) | 6 | 3.275583 +/- 0.001165 | 40.443 +/- 0.058 s |

- Rule 2: mean val < 3.28, t = -11.35, one-sided p = 1.0e-7: PASS.
- Rule 4: -0.439 s (-1.09%), one-sided Welch p = 1.3e-8. Loss +0.89 mnat (inside noise, SD ~1.1 mnat per run).
- First candidate leg slow (40.187 s, first after the smoke); the other 11 sit at 39.967-40.006 s. All legs count.
- vs window 128 on #92 (pool 4, same node, 4+2): -0.265 s (-0.66%). The schedule saves ~0.17 s more: the #92 PR uses
  the schedule; no further window-128 legs.

# Track 3 Submission: 2,240 Steps via Strictly-Online `s40` Procrustes Shifted-PPMI Reset

Built directly on open **PR `#434`** (`train_gpt_v9_solo1.py` by `@fermionresearch`, `2,265` steps) and opened alongside [Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437) for transparent Track-3 rule review.

## Result (`n = 8` Consecutive Seeds `0..7`, Zero Dropped)

- **Claimed step:** **`2,240`** (`−25` steps below PR `#434`'s `2,265`; `−450` below Record `#46`'s `2,690`; `−1,010` below tuned Muon `#36`'s `3,250`)
- **Step `2,240` `val_ema_loss`:** **`3.278231 ± 0.000309`** (`SE = 0.000109`)
- **Track-3 margin `(3.28 - mean) * sqrt(8)`:** **`+0.005003 >= 0.004`** (`8/8` leave-one-out `min = +0.004449`)
- **One-sided Student-`t` vs `3.28`:** `t(7) = 16.20`, **`p = 4.15e-7`**
- **Exact multiple-of-25 step (`2,250`):** `3.277490 ± 0.000310`, `M = +0.007099` (`8/8` LOO `min = +0.006406`, `p = 3.87e-8`)
- **Matched PR `#434` step (`2,265`):** `3.276442 ± 0.000304`, `M = +0.010062` (`−0.002436 nats` vs PR `#434`'s `16`-seed `3.278878 ± 0.001360`, Welch `t(17.77) = 6.83`, two-sided `p = 2.31e-6`)
- **Hardware / Environment:** `8× NVIDIA H100 80GB SXM`, `PyTorch 2.8.0+cu129` (`CUDA 12.9`)

## Files

- `train_gpt_track3_pr.py` — Clean submission script on top of PR `#434` (`7/7` Track-3 architecture classes AST-identical to `records/track_3_optimization/train_gpt_simple.py`, `10/10` classes AST-identical to PR `#434`, zero-arg `track3_scorer` defaults `--online_ppmi_step 40 --stop_step 2240 --val_grid_start 2215`, zero extra dependencies).
- `H100_V9_seed{0..7}_ppmi_s40_sqrt_count_global.txt` — All 8 consecutive raw run logs (`swap_eval=off`, `dead_preserved=918`).
- `summary.tsv` — Per-seed validation losses (`s2225..s2265`) and `train_time`.
- `claim_stats.py` — Stdlib-only verification script (recomputes all statistics, LOO margins, exact Student-`t` `p`-values, embedded script SHA-256 identity across all 8 logs, and `7/7` AST architecture identity).

## Verification

```bash
python3 claim_stats.py
```

## Method Summary

1. During steps `0..39`, each DDP rank accumulates symmetric `w = 5` harmonic token co-occurrence counts strictly from the `20,971,520` (`40 × 524,288`) training tokens already passed to `model.forward()`.
2. At the end of step `39` (`step + 1 == 40`), counts are reduced to rank 0 (`dist.reduce`), converted in-place to Shifted-PPMI (`k = 1.0`), and factored via Halko–Martinsson–Tropp randomized SVD (`D = 768`, `p = 0.5`, local RNG seed `42`).
3. All `918` zero-count/dead rows (`dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)`) are preserved bit-identically; the `49,386` active rows are aligned separately onto current `model.embed.weight` and `model.proj.weight` via `sqrt(count)`-weighted Orthogonal Procrustes (global RMS matched) and broadcast from rank 0.
4. `AuxAdamW` `(m, v, step)` states on `embed` and `proj` owner ranks are reset, `EMANesterov` buffers are resynced, and a 10-step linear LR warm-in (`0.1 → 1.0`, steps `40..49`) is applied strictly to `optimizer1` (`embed` + `proj`). Full one-time swap compute (`~1.59s`) stays strictly inside `train_time`.

## Notes & Disclosures

- All 8 archived logs ran to `--stop_step 2265` on the fixed 5-step validation grid `2215..2265` (`train_steps = 2589` and `TAN_COOL_STOP = 2290` are independent of `stop_step`, identical to PR `#434`). Seeds `0..2` also ran an opt-in post-hoc frequency-bucket eval strictly after `step 2265` exited (`0` effect on `steps 0..2265`). `train_gpt_track3_pr.py` strips all diagnostic hooks and defaults to `--stop_step 2240`.
- Credit: Built directly on `@fermionresearch`'s open PR `#434` (`train_gpt_v9_solo1.py`).

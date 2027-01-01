# Track 3: Conservative clean P447 + long-side SOAP eigen-refresh gating — 2235 steps (n=16, val_ema; raw 2285)

## Result

Fresh, pre-registered consecutive seeds `2000..2015` (n=16), one NVIDIA H100 80GB per seed,
`STOP_STEP=2300`, schedule fixed at `TRAIN_STEPS=2566`; no seeds dropped or selected.
All 16 raw logs embed the submitted trainer byte-for-byte
(SHA-256 `1b590125bc7003740eb2087b86a144e65a51bd92769e32c2f9431828dc295856`).

| Metric | Headline step | Mean | SD | SE | Margin `(3.28−mean)·√16` | LOO | At 2300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tail-EMA readout `val_ema` (disclosed) | **2235** | 3.278602 | 0.001170 | 0.000293 | **+0.005591** | 16/16 (min +0.004793) | 3.273940 |
| Raw `val_loss` | **2285** | 3.278527 | 0.001156 | 0.000289 | **+0.005892** | 16/16 (min +0.005108) | 3.277231 |

- Earliest formal common-grid pass: **2230** for `val_ema` (mean 3.278996, margin +0.004017,
  LOO 6/16) and **2280** for raw (mean 3.278968, margin +0.004130, LOO 11/16). The headline
  steps above are the first steps with full 16/16 LOO and larger margin.
- Exact multiple-of-25 steps: 2250 `val_ema` mean 3.277442, margin +0.010230, 16/16 LOO;
  2300 raw mean 3.277231, margin +0.011076, 16/16 LOO.
- One-sided Student-t vs 3.28: at 2235 `val_ema` t(15)=4.78, p=0.000122; at 2285 raw t(15)=5.09,
  p=6.59e-5.
- Per-seed values are in `summary.tsv`; individual first `<3.28` crossings:
  - raw: `[2275, 2275, 2280, 2280, 2255, 2265, 2290, 2275, 2255, 2275, 2270, 2250, 2265, 2265, 2260, 2270]`
  - val_ema: `[2225, 2220, 2230, 2230, 2195, 2210, 2240, 2220, 2230, 2220, 2220, 2215, 2225, 2225, 2215, 2225]`

### Common-grid detail (n=16)

| Step | Raw mean | Raw margin | val_ema mean | val_ema margin |
|---:|---:|---:|---:|---:|
| 2225 | 3.284674 | −0.018695 | 3.279374 | +0.002505 |
| 2230 | 3.284151 | −0.016605 | 3.278996 | +0.004017 |
| 2235 | 3.283688 | −0.014753 | **3.278602** | **+0.005591** |
| 2240 | 3.283061 | −0.012243 | 3.278210 | +0.007161 |
| 2250 | 3.281951 | −0.007803 | 3.277442 | +0.010230 |
| 2275 | 3.279524 | +0.001905 | 3.275635 | +0.017460 |
| 2280 | **3.278968** | **+0.004130** | 3.275277 | +0.018892 |
| 2285 | **3.278527** | **+0.005892** | 3.274922 | +0.020311 |
| 2290 | 3.278027 | +0.007891 | 3.274575 | +0.021700 |
| 2300 | 3.277231 | +0.011076 | 3.273940 | +0.024239 |

### Pairwise heuristic
`(loss_diff + step_diff/100*0.0045)/sqrt(1/n1+1/n2)` (≥0.004 required), using our headline
`val_ema` at 2235 unless noted:

| Comparison | Other steps / mean (n) | Statistic | Pairwise pass? |
|---|---:|---:|---|
| Accepted #46 (val_ema) | 2690 / 3.278329 (8) | **+0.0467** | yes |
| Open #420 (val_ema) | 2310 / 3.278564 (16) | **+0.0094** | yes |
| Open #420 (raw, at 2285) | 2310 / 3.28208 (16) | **+0.0132** | yes |
| Open #424 (val_ema) | 2280 / 3.278913 (16) | **+0.0066** | yes |
| Open #434 (val_ema) | 2265 / 3.278878 (16) | **+0.0046** | yes |
| Open #438 (val_ema) | 2255 / 3.278974 (16) | +0.0036 | no (at 2235); at 2240: +0.0041 yes |
| Open #439 (val_ema) | 2240 / 3.278231 (8) | −0.0003 | no (5 steps earlier, slightly higher mean) |
| Open #447 (val_ema) | 2175 / 3.278859 (16) | −0.0069 | no (uses PPMI/K-FAC) |
| Open #458 (val_ema) | 2150 / 3.278526 (16) | −0.0110 | no (uses PPMI/K-FAC/teleport/ESWA) |

## Files
- `train_gpt_track3_submission.py` — frozen self-contained trainer (all optimizer code embedded;
  no third-party optimizer imports; default `--stop_step 2300`, `--val_grid_start 2140`).
- `logs/H100_conservative_clean_s2000.txt` … `s2015.txt` — 16 unedited logs, each embedding the
  trainer byte-for-byte and logging protocol/hyperparameters.
- `summary.tsv` — per-seed raw/val_ema at claimed steps and individual first crossings.
- `claim_stats.py` — stdlib-only verifier (seed set, embedded SHA-256, AST identity, common-step
  margins, LOO, claimed-step checks).
- `run_seeds.sh` — reproduction script for seeds 2000–2015.

## Method and provenance

The trainer is a rule-conservative derivative of the public Track 3 #420/#424/#425/#429/#434/
#438/#439/#447 lineage. It retains optimizer-internal bilinear residual state
`W = W_base + 0.28 A B` (single branch, rank 768), SOAP/KL-Shampoo with CANS roots,
coupled Neu-TMuon, MD row/column gains, cooldown PSGD whitening, ESS-adaptive KL beta,
EMA-Nesterov + anchor-gradient training-time lookahead, auxiliary AdamW with Nesterov and
2× cautious WD, FP32 embedding master and eigen-Adam/polar head/embed conditioning, and QR
reader initialization.

Changes vs public #447:
1. **Removed all gray/activation features**: no online PPMI/corpus co-occurrence statistics
   (`USE_PPMI=0`), no activation-hook K-FAC (`USE_KFAC=0`), no mid-training symmetry
   teleportation, no new eval-only transforms.
2. **Long-side SOAP eigen-refresh gating** (`SOAP_EXACT_EIGH_MAX_DIM=1024`): SOAP covariance
   factors with dimension >1024 use the existing QR power-iteration refresh every 10 steps
   instead of exact `eigh` every 2/4 steps; short-side factors (≤1024) keep exact `eigh`.
   This removes the dominant post-1200 step-time cost and is neutral at the crossing region.
3. **Validation readout**: standard Tail-EMA (`TAIL_START=1982`, `TAU=65`, group blends
   `(0.84, 0.6, 1.0, 0.55)`, embed 0.55) + RefX (`REFX_STEP=2022`, `gamma=-0.08`) + row-norm
   projection. This is eval-only and disclosed; raw `val_loss` is reported as the primary metric.

Not in the recipe: ELR_ETA/GLR cooldown tweaks (failed fresh confirmation), depth-tilted CWD
(mixed seeds), multi-branch BiRes (n=4 paired mean −0.001, not statistically significant),
N1 rank-dispersion noise conditioning, N2 cluster-Procrustes SOAP alignment, N4 rare-row
activity modulation, innovation-residual SOAP diagonal.

## Eligibility / contract inventory
- GPT architecture classes (`RMSNorm`, `Linear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block`,
  `GPT`) are 7/7 AST-identical to `records/track_3_optimization/train_gpt_simple.py`.
- FineWeb10B data, global batch 524,288 tokens, sequence length 1024, validation tokens
  10,485,760 unchanged; one forward-backward pass per optimizer step.
- No third-party optimizer imports; full trainer source is embedded in every log.
- Training-time EMA-Nesterov + anchor-gradient lookahead and validation Tail-EMA+RefX readout
  are disclosed. Raw `val_loss` is reported alongside `val_ema`.

## Hardware / software / cost
- 8× NVIDIA H100 80GB HBM3 SXM node; each seed run on 1 GPU; PyTorch 2.14.0a0+cu134, driver
  590.48.01, Python 3.12.
- Mean training time to step 2300: 7438 s per seed (~2.07 h; mean step_avg 3567 ms); 16 seeds
  ran in two parallel waves of 8 (~4.2 h wall, ~33 GPU-h).

## Reproduce
From the repository root with FineWeb10B shards at `data/fineweb10B/`:
```bash
torchrun --standalone --nproc_per_node=1 \
  records/track_3_optimization/results/20270101_conservative_clean_2235/train_gpt_track3_submission.py \
  --seed 2000
```
Or all 16 seeds:
```bash
bash records/track_3_optimization/results/20270101_conservative_clean_2235/run_seeds.sh
```
Verify all logs and statistics CPU-only:
```bash
python3 records/track_3_optimization/results/20270101_conservative_clean_2235/claim_stats.py
```

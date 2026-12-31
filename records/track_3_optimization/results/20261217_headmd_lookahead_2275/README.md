# Track 3: Contiguous Lookahead Handoff & Lighter-Cadence Cooldown K-FAC / Exact-`eigh` SOAP — 2,275 Steps (`n=16`)

> **中文摘要**：事前锁定的 `16` 个连续独立种子（`5..20`，排除开发种子 `2..4`）于 **`2,275` 步**（`91×25`）过线：`val_ema_loss = 3.27891607`（`sd=0.001404`），`+0.00433572 ≥ 0.004`（`p=0.003742`）；合并全部 19 次运行仍以 `3.27899623`（`+0.00437535`）过线。较 [PR #424]（`2,280`）少 5 步、较 [PR #420]（`2,310`）少 35 步、较 `#46`（`2,690`）少 415 步（`-15.43%`）。对 `#424` **未达** pairwise 显著（`+0.00063`），对 `#420` 在 `2,285`（`+0.00423`）与 `2,290`（`+0.00456`）通过 pairwise 显著。见 `claim_stats.py` 逐字节复核全部 26 份日志。

## 1. Result & Pairwise Comparisons

Sixteen consecutive runs (**`seeds 5..20`**, `1× H100 80GB HBM3`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `mbs=64`, `compiled=true`, `resume=false`) clear `(3.28 - mean)*sqrt(n) >= 0.004` at **`2,275` steps** (`91×25`, earliest passing step; `0.00008393` below `3.27900000`; `sem=0.000351`, `min=3.27627779`, `max=3.28109829`). Every run executes `0..2290` (fixed `stop_step=2290`, upfront `ValueError` guard) on `train_steps=2578` with the identical 32-point val grid (`%125==0`, `%25==0` for `>=2140`, every 5 in `2245..2290`). Reported metric: pre-declared eval-only `val_ema_loss`. Trainer `train_gpt_headmd_lookahead_2275.py` (`53,355` B, `1,244` lines, SHA-256 `5cfa3269d4075711761b26622a85eb6581691ebc1149c60c3bd05d8b143cdce0`) is embedded byte-for-byte in all 19 logs.

| Step | n | `val_ema` Mean | SD | `val_raw` Mean | `(3.28-μ)√n` | Pass | t (df=15) | 1-sided p | PW #420 | PW #424 |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| 2270 | 16 | 3.27927699 | 0.001402 | 3.28309141 | +0.00289203 | fail | -2.0633 | 0.02842 | +0.00307 | +0.00024 |
| **2275** | **16** | **3.27891607** | **0.001404** | **3.28262089** | **+0.00433572** | **PASS** | **-3.0890** | **0.003742** | +0.00346 | +0.00063 |
| 2280 | 16 | 3.27854963 | 0.001401 | 3.28211449 | +0.00580149 | PASS | -4.1413 | 0.0004352 | +0.00386 | +0.00103 |
| **2285** | **16** | **3.27819249** | **0.001401** | **3.28168609** | **+0.00723002** | **PASS** | **-5.1601** | **5.816e-5** | **+0.00423✓** | +0.00140 |
| **2290** | **16** | **3.27785134** | **0.001399** | **3.28122571** | **+0.00859462** | **PASS** | **-6.1433** | **9.403e-6** | **+0.00456✓** | +0.00173 |
| *Pool 2275* | *19* | *3.27899623* | *0.001354* | *3.28270817* | *+0.00437535* | *PASS* | — | — | *+0.00337* | *+0.00042* |

*50-digit `Decimal` via [claim_stats.py](claim_stats.py) (prints full `2245..2290`). Pooled `n=19` (`sem=0.000311`, `seeds 2..20`) also clears PW #420 at 2285 (`+0.00418`) and 2290 (`+0.00452`). Per-seed rows (`2..20`) are in [summary.tsv](summary.tsv).*

**Step-adjusted pairwise** `[(μ_ref - μ_new) + 0.0045*(S_ref - S_new)/100] / sqrt(1/n_ref + 1/n_new) >= 0.004` at step 2275:

| Ref | Step | Mean | n | Δ | PW@2275 | Note |
|---|---:|---:|---:|---:|---:|---|
| [PR #424] (open) | 2280 | 3.27891313 | 16 | -5 (-0.22%) | +0.00063 | 5-dec tsv avg 3.27891250; **not sig** |
| [PR #425] (ours) | 2300 | 3.27774918 | 4 | -25 (-1.09%) | -0.00007 | prior minimal PR; **not sig** |
| [PR #420] (open) | 2310 | 3.27856375 | 16 | -35 (-1.52%) | +0.00346 | **+0.00423✓ @2285**, **+0.00456✓ @2290** |
| PR #419 (open) | 2380 | 3.27834625 | 8 | -105 (-4.41%) | **+0.00960✓** | |
| PR #408 (open) | 2425 | 3.27875 | 16 | -150 (-6.19%) | **+0.01862✓** | |
| PR #395 (open) | 2450 | 3.27898 | 33 | -175 (-7.14%) | **+0.02606✓** | pooled n=39 (3.27888): +0.02640✓ |
| PR #384 (open) | 2540 | 3.27878571 | 14 | -265 (-10.43%) | **+0.03223✓** | @2280: +0.03262✓ |
| PR #398 (open) | 2635 | 3.27888 | 16 | -360 (-13.66%) | **+0.04572✓** | |
| Rec #46 (merged) | 2690 | 3.27832875 | 8 | -415 (-15.43%) | **+0.04177✓** | README 3.2783: +0.04171✓ |
| Rec #36 (Muon) | 3250 | 3.2787 | 10 | -975 (-30.00%) | **+0.10830✓** | README rounded |

- **Same-step (no slope extrapolation, `n=16` vs `16`):** vs #420 **raw** (note `train_steps` 2578 vs 2589): `@2000` `-0.00512748` (`+0.01450`), `@2125` `-0.00389423` (`+0.01101`), `@2250` `3.28504400` vs `3.288020625` (`-0.00297663`, `+0.00842`); raw parity at our `2280` (`3.28211449`) vs #420 `2310` (`3.28208375`, `+0.00003074`). EMA `@2250`: `3.28076057` vs `3.28355875` (`-0.00279818`, `+0.00791`; `TAIL_START` 2060 vs 2143). vs #424 EMA: `@2275` `-0.00037456` (`+0.00106`), `@2280` `3.27854963` vs `3.27891313` (`-0.00036350`, `+0.00103`), `@2285` `-0.00035939`, `@2290` `-0.00034990`; shared `5..15` (`n=11`): `7/11` lower @2275 (`-0.000152`, `sd=0.000960`), `6/11` @2280 (`-0.000140`).
- **Scope:** valid lower-step submission (`2,275`, exact `×25`), **not** pairwise-superior to #424 or #425; beats #420 pairwise at `2285/2290` (cf. #424's `+0.00283/+0.00321/+0.00357` at `2280/2285/2290`).

![Tail Validation EMA Loss and Per-Seed Distribution](figures/seed_distribution_2275.png)

## 2. Method & 7-Line Diff

Beyond the recipe name, `--stop-step` default/guard (`2300→2290`), and adding `2245` to the grid, the diff over `controls_headmd2300/kfac_eigh_headmd2300.py` is **7 algorithmic lines (`+8/-7`)**:

```diff
-SCHEDULE_STOP = 2300
+SCHEDULE_STOP = 2290
-EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END = 0.3, 0.99, 299, 1733
-ANCHOR, ANCHOR_TAU, ANCHOR_EMA_START, ANCHOR_RAMP = 0.45, 100.0, 1813, (1867, 1955)
-TAIL_START, TAIL_TAU, TAIL_MOD, TAIL_EMBED = 2134, 75.0, (0.8, 0.55, 1.0, 0.5), 0.5
-REFX_STEP, REFX_GAMMA = 2111, -0.05
+EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END = 0.3, 0.99, 299, 1840
+ANCHOR, ANCHOR_TAU, ANCHOR_EMA_START, ANCHOR_RAMP = 0.45, 100.0, 1780, (1840, 1940)
+TAIL_START, TAIL_TAU, TAIL_MOD, TAIL_EMBED = 2060, 65.0, (0.8, 0.55, 1.0, 0.5), 0.5
+REFX_STEP, REFX_GAMMA = 2110, -0.08
-p.copy_((p.float() + g_t * (p.float() - e)).to(p.dtype))
+base_p = _param_fp32(p)
+p.copy_((base_p + g_t * (base_p - e)).to(p.dtype))
-refx = [None if p is model.embed.weight else p.detach().float().clone() for p in params]
+refx = [None if p is model.embed.weight else e.clone() for p, e in zip(params, anchor_ema)]
```

1. **Contiguous handoff:** `EMANesterov` runs for `EMAN_PREFILL < it+1` and `it < EMAN_END`; anchor lookahead (#377) evaluates at `base_p + g_t*(base_p - anchor_ema)`, `g_t = 0.45*min(1, (t-lo)/(hi-lo))`, then restores `p`. Replacing `1733/1867` with `1840/(1840,1940)` collapses the **134-step open-interval gap** (`t ∈ [1733, 1866]`; `135` zero-gain steps incl. `g_1867=0`) to **0 open steps** (`1` zero-gain step `g_1840=0`, after `60` EMA `lerp_` updates / `61` snapshots `1780..1840`). Paired `s2..6` shows a `+0.00119` raw bump at `1750` then `-0.00097` at `1875` (Fig. 3A).
2. **`SCHEDULE_STOP = 2290` (`L49`):** `_tan_mult` (`L599`) computes `cool_lo = max(1, SCHEDULE_STOP - TAN_COOL)`, shifting `PRE_TAN`/`POST_SR` cooldown 10 steps earlier (`[1852,2300] → [1842,2290]`). Identical to `headmd2300` through `step 1732`.
3. **FP32-master anchor base:** from `step 996`, reading `_param_fp32(p)` avoids `1 + g_t = 1.45×` amplification of BF16 rounding error on `model.embed.weight` (`|w| ≈ 9`, ULP `≈ 0.0625`).
4. **Readout & smoothed-anchor `refx`:** `evaluate_readout` (`L1077-L1091`) sets `base = _param_fp32(p)`, `acc = base + λ(p)*(e - base) - γ*(r - base)` (`γ = -0.08 ⇒ +0.08*(r - base)`, pulling 8% toward `r`; `λ = 0.8/0.55/1.0/0.5/0.5`, `r=None` for `embed`), then row-norm projects `acc_i *= ||e_i||_2 / ||acc_i||_2` (#338). Because the EMA starts at `θ_start` (`α = 1/τ`), a late start puts heavy mass `w_init = (1-α)^(K-1)` on one snapshot (`K = eval-start+1`, `N_eff = 1/Σw_i²`, Fig. 3B):

| Buffer (start, τ) | Eval | K | w_init | w_last | CoM | N_eff |
|---|---:|---:|---:|---:|---:|---:|
| `headmd2300` tail (2134, 75) | 2275 | 142 | 15.07% | 1.33% | 2212.1 | 34.2 |
| **Ours tail (2060, 65)** | **2275** | **216** | **3.57%** | **1.54%** | **2213.3** | **110.9 (3.25×)** |
| #420 tail (2143, 75) | 2310 | 168 | 10.63% | 1.33% | 2243.9 | 55.8 |
| **Ours anchor (1780, 100)** | **2110** | **331** | **3.63%** | **1.00%** | **2014.6** | **157.9** |

Shifting `(2134,75)→(2060,65)` keeps CoM nearly unchanged (`2212.15→2213.28`, `+1.1` steps) while raising `N_eff` **`3.25×`** (`34.17→110.93`). Reading `refx` from `anchor_ema` at `2110` gives an `N_eff=157.9` anchor centered at `2014.6` instead of a single noisy step.

*Inherited stack (constants in §3):* `RowNorm-EmbedEig` (`L788-L792`) unit-normalizes active embed grad rows (`||g_i||_2 > 1e-12`) for the `768×768` eigenbasis (`eig_beta=0.95`, rotating `m←mR`, `v←(v(R⊙R))_+`). Cooldown K-FAC (`L446-L460`, `L512-L524`, `L930-L969`) binds `_kfac_linear_forward` via `types.MethodType` + identity `_TapBackward` (off in `eval()`/`no_grad()`), `all_reduce`-sums stride-4 (`131,072` tok/step) BF16-cast `A, S` in FP32, maps to `S_D = diag(g_r) S diag(g_r)` and `A_D = diag(g_c) A diag(g_c)`, trace-matches into SOAP/KL-Shampoo, and zeroes buffers every step (`L695-L697`). Exact-`eigh` SOAP (`L488-L499`, `L531-L539`; QR `L540-L545`) adds `1e-6*mean(diag)*I` (`float64` fallback) and transports `soap_v ← ((R_l⊙R_l)ᵀ soap_v (R_r⊙R_r))_+`. `lm_head` (`L719-L841`) factors `W = diag(g_r) D diag(g_c)` with softplus gains, blends `diag(g_c) A_head diag(g_c)`, and blends toward its `float64`-Gram right-polar factor.

## 3. Attribution & Parameter Comparison

Not a minimal optimizer from scratch (`1,244` lines). Built on [PR #420] (`MuonHMDKLS`, Neu-TMuon cf. [arXiv:2601.23000], `rsqrtlin` ELR, `ELR_DEPTH=0.3`) and [PR #424] (`2026-12-14`, predating our [PR #425] `2026-12-15`), which introduced the `(1200, 4, 0.70, 0.25, 0.95)` K-FAC/SOAP constants, `(0.020, 0.055, 0.70, 0.75)` `lm_head` MD decoupling + `diag(g_c) A diag(g_c)` K-FAC, FP32-master EMA reads, and `TAIL_START=2060, TAIL_TAU=65, REFX_GAMMA=-0.08`. Also reuses #273/#8, #294/#29, #308/#309, #312, #323/#324, #325, #328/#46, #338, #340, #377, #384, #388, #408, and MD decoupling ([arXiv:2606.25971]).

*File SHA-256s (with Git commits):* #420 (`7bd5f87ffbb9`) `4146ad6f49965bc9...`; #425 `4e68a39bb61c2855...`; #424 (`3f18d5110f99`) `fcc536afddf84bab...`; `headmd2300` `c8fd08a5951b594a...`; ours `5cfa3269d4075711...`.

| Setting | #420 (2310) | #425 (2300) | #424 (2280) | headmd2300 | **Ours (2275)** |
|---|---:|---:|---:|---:|---:|
| train_steps / SCHEDULE_STOP | 2589 / 2310 | 2578 / 2300 | 2589 / 2290 | 2578 / 2300 | 2578 / 2290 |
| ELR_TAU/END/LEN | 39.8571/2559.45/2643 | 39.6846/2548.37/2632 | =#420 | =#425 | =#425 |
| TAN_COOL / cool_lo / bmx | 450/1860/565 | 448/1852/563 | 450/1840/565 | 448/1852/563 | 448/**1842**/563 |
| FP32_EMBED / HEAD_EIG_FROM | 1000 / 1000 | 996 / 996 | 1000 / 1000 | 996 / 996 | 996 / 996 |
| Trunk K-FAC (s/str/soap/kls) | off | 1200/4/0.70/0.25 | 1200/4/0.70/0.25 | 1200/4/0.70/0.25 | 1200/4/0.70/0.25 |
| K-FAC tap dtype & step | off | BF16, 0 | FP32 addmm_, 1200 (reset) | BF16, 0 | BF16, 0 |
| curv_beta / SOAP_EIGH | 0.90 / QR@10 | 0.95 / **4** | 0.95 / 2 | 0.95 / **4** | 0.95 / **4** |
| lm_head MD (glr_r/c, t≥1200) | off | off | 0.020 / 0.055 | 0.020 / 0.055 | 0.020 / 0.055 |
| lm_head K-FAC/every/polar | off/8/off | off/8/off | diag(g_c) A diag(g_c)/1/0.75 | same/**2**/0.75 | same/**2**/0.75 |
| Embed eig (from/every/norm) | off | **996/8/row-norm** | 1200/2/unnorm | **996/8/row-norm** | **996/8/row-norm** |
| Embed right-polar blend | off | **off** | 0.75 (t≥1200) | **off** | **off** |
| EMAN_PREFILL / EMAN_END | 300 / 1741 | 299 / 1733 | 300 / 1741 | 299 / 1733 | 299 / **1840** |
| ANCHOR_EMA / RAMP | 1821/(1875,1964) | 1813/(1867,1955) | 1821/(1875,1964) | 1813/(1867,1955) | **1780/(1840,1940)** |
| anchor/tail_ema embed src | BF16 p.float() | BF16 p.float() | FP32 _src_fp32 | FP32 _param_fp32 | FP32 _param_fp32 |
| evaluate_readout embed base | BF16 p.float() | BF16 p.float() | BF16 p.float() | **FP32 _param_fp32** | **FP32 _param_fp32** |
| Anchor lookahead embed base | BF16 p.float() | BF16 p.float() | BF16 p.float() | BF16 p.float() | **FP32 _param_fp32** |
| TAIL_START / TAIL_TAU | 2143 / 75.0 | 2134 / 75.0 | 2060 / 65.0 | 2134 / 75.0 | **2060 / 65.0** |
| REFX step/gamma/src | 2120/-0.05/raw p | 2111/-0.05/raw p | 2040/-0.08/raw p | 2111/-0.05/raw p | **2110/-0.08/anchor_ema** |

*Horizon scaling:* `train_steps=2578` scales #420's `2589` schedule by `2300/2310 ≈ 0.995671` (from #425). #424's step-1200 attach calls `torch.compiler.reset()`.

## 4. Run Accounting & Ablations

`seeds 5..20` (`stop_step=2290`) were fixed in private lab notes after `seeds 2..4` and all 16 finished (even after crossing `0.004` at `n=12`); with no external timestamped artifact, we do **not** claim independently documented pre-registration. Lifetime runs for `5cfa3269...`: **19** launched (`2..20`), **19** completed (`RC=0`), **0** cancelled/failed/repeated/resumed/dropped. `0..1` were never run; `2..4` (dev screen vs `headmd2300`) are in `dev_ablation_logs/`. Hosts `c1, d2, b1` were all single-GPU Google Colab `H100 80GB HBM3` instances (`c1/d2` stopped cleanly after `s7/s8` before session/unit limits). Subsets `@2275`: formal `5..20` `3.27891607` (`sd 0.001404`); dev `2..4` `3.27942372` (`sd 0.001185`, `+0.00099814`); pooled `2..20` `3.27899623` (`sd 0.001354`); `c1 (5,7)` `3.27851332` (`sd 0.001517`); `d2 (6,8)` `3.28009416` (`sd 0.001420`); `b1 (9..20)` `3.27878684` (`sd 0.001412`).

**Paired control (`controls_headmd2300/`):** `kfac_eigh_headmd2300.py` (`SHA-256 c8fd08a5951b594ae458077206900dc7cc48102753e44c4795d41cb12dedc431`) + `H100_seed{0..6}.txt` (`n=7` means: `2275=3.27951823`, `2280=3.27911611`, `2290=3.27837949`, `2300=3.27770178`). Paired `Δ = ours - headmd2300` at 2275:

| Seeds | Role | headmd2300 EMA | ours EMA | Δ EMA | Δ raw |
|---|---|---:|---:|---:|---:|
| 2 / 3 / 4 | Dev | 3.28032435 / 3.27993071 / 3.27973298 | 3.28077063 / 3.27895822 / 3.27854232 | +0.000446 / -0.000972 / -0.001191 | +0.000781 / -0.000507 / -0.000988 |
| **s2..4 (n=3)** | Dev | — | — | **-0.000572** (sem 0.000513, t=-1.115) | -0.000238 (t=-0.450) |
| 5 / 6 | Formal | 3.27943247 / 3.27949262 | 3.27958622 / 3.27909004 | +0.000154 / -0.000403 | +0.000391 / -0.000306 |
| **s5..6 (n=2)** | **Held-out** | — | — | **-0.000124** (1/2) | +0.000043 (1/2) |
| **s2..6 (n=5)** | All | — | — | **-0.000393** (sem 0.000314, t=-1.251, 3/5) | -0.000126 (t=-0.396, 3/5) |

The `-0.000393` EMA delta (`-0.000126` raw + `-0.000268` readout @2275; `-0.000355` @2280; `-0.000316` @2290) comes mostly from excluded dev `s2..4`, is **not** individually significant (`t=-1.251`), and the 4 edits are not leave-one-out ablated. **Identical-prefix GPU jitter (`s2..6`, `step ≤ 1732`, `σ_run ≈ RMS/√2`):** `step 0` RMS `0`; `500` `0.001918` (`σ≈0.00136`); `1250` `0.001480` (`0.00105`); `1625` `0.001299` (`0.00092`); diverged `2000-2275` raw `0.00058-0.00065` (`0.00041-0.00046`).

![Same-Seed Paired Delta vs headmd2300 and Exact Tail-EMA Weight Profile](figures/ablation_and_jitter.png)

<details>
<summary>Exploratory 1× H100 screens (10 variants; logs excluded, archived & available on request)</summary>

| Variant | Base | Seeds | Δ `val_ema@2275` | Outcome |
|---|---|---|---|---|
| `headmd2300` | #425 | 0..4 | +0.00010, -0.00076, -0.00046, +0.00060, +0.00002 (mean -0.000100, t=-0.43) | Control |
| `headmd_v2_lookahead` (2/1/2+polar+7L) | headmd2300 | 1..3 | -0.00048, +0.00054, -0.00010 (mean -0.000016, t=-0.05) | Pruned (+27.9% cool) |
| `headmd_v2` (dense+tail 2060/65,refx 2040) | headmd2300 | 1 | +0.00005 | Pruned |
| `headmd_v2_riemann` (stride 2+spherical) | headmd2300 | 1 | +0.00127 | Pruned |
| `headmd_gn2300` (`(3+λ/λ̄)^-0.5`) | headmd2300 | 1 | +0.00005 (-0.00199 @1250, Fig. 3A) | Pruned |
| `kfac_eigh_tail2285` | #425 | 0 | -0.00009 | Exploratory |
| `fisher_head_kfac2300` | #425 | 0 | +0.00131 | Pruned |
| `kfac_eigh_early996` | #425 | 0 | +0.00120 | Pruned |
| `kfac_eigh_sym2300` (2/2/2+row-norm) | #425 | 0 | +0.00071 | Pruned |
| `kfac_eigh_h2465` (`train_steps=2465`) | #425 | 0 | +0.00148 | Pruned |

Earlier screens (eigh alone +0.00073, QR K-FAC -0.00047/+0.00023, act-only head +0.00162, vocab polar +0.00009) are in [PR #425].

</details>

## 5. Runtime & Known Quirks

![Track 3 World Record Progression and Single-GPU Step Cost](figures/pareto_steps_vs_speed.png)

`train_time` excludes `step:0` eval compile and validations, and **includes** lazy `torch.compile` train-graph warmup in `step 0..124` (mean `+19.2 s`, range `16.3-46.3 s`). Uniform `1250..2290` cooldown window:

| Config | Stack | Pre-1200 | Cool (1250..2290) | Avg s/step | Total `train_time` |
|---|---|---:|---:|---:|---:|
| **Ours (n=16)** | 1× H100, PT 2.14.1+cu130 | 1.832 | **2.525** | **2.161** | **4,915.7 s (81.93 min, sd 9.2 s) @2275** (4,954.3 @2290) |
| headmd2300 (n=7) | 1× H100, PT 2.14.1+cu130 | 1.841 | 2.527 | 2.166 | 4,927.6 s (82.13 min) @2275 (4,966.3 @2290) |
| v2_lookahead (n=3) | 1× H100, PT 2.14.1+cu130 | 1.838 | 3.229 | 2.497 | 5,681.1 s (94.69 min) @2275 (5,728.1 @2290) |
| PR #424 (seed 0)* | 1× H200, PT 2.11.0+cu128 | 1.564 | 4.408 | 2.920 | 6,656.8 s (110.95 min) @2280 (6,700.8 @2290) |

*Rows 1-3 are same-GPU controlled: ours is **21.8% faster** in cooldown and **13.5% faster** total to 2275 vs `v2_lookahead` (Fig. 2B rounds to 0.1 min). \*Row 4 is a different GPU/PyTorch stack (transparency only). Wall-clock per seed on 1× H100 (incl. eval compile + 32 vals): `~89 min`.*

**Compliance & quirks:** FineWeb10B, `batch_size=524,288` (`8×64×1024`), `val_tokens=10,485,760`, `GPT(50304, 12, 768)` with all 7 classes (`RMSNorm, Linear, Rotary, CausalSelfAttention, MLP, Block, GPT`) **AST-identical** to #420; single `.backward()` (`L1212`); stdlib+`torch` only. Supports `world_size ∈ {1,2,4,8}`, auto `--mbs` (`8/32/64`), `FINEWEB_ROOT`. Uses `torch.backends.cuda.enable_cudnn_sdp(False)` (`L26`; absent in #420/#424; no cross-stack parity run vs #424's `H200/PT 2.11.0/cudnn_sdp=True`) and `float64` val accumulation (`L1048`). K-FAC hooks accumulate FP32 buffers from step 0 and zero every step (`L695-L697`), blending for `t≥1200`. Latent `--resume-ckpt` bug in `[2060,2109]` (`TAIL_START < REFX_STEP` leaves `refx=None`); all 26 runs are fresh (`resume=false`), trainer kept frozen. Verified only on 124M GPT / FineWeb10B; AI-assisted research & write-up, reviewed by submitter.

## 6. Verify & Reproduce

From repo root (`python data/cached_fineweb10B.py 20` — 100M tok/shard; 13 train + 1 val suffice for `2,290` steps `≈ 1.201B` tokens):

```bash
DIR=records/track_3_optimization/results/20261217_headmd_lookahead_2275
python3 $DIR/claim_stats.py                                              # audit all 26 logs, AST, summary.tsv (CPU-only)
NPROC_PER_NODE=1 bash $DIR/run.sh 5                                      # or: torchrun --standalone --nproc_per_node=1 $DIR/train_gpt_headmd_lookahead_2275.py --seed 5 --mbs 64
python3 $DIR/reproduce_log.py $DIR/H100_seed5.txt /tmp/repro-s5 && bash /tmp/repro-s5/run.sh
python3 $DIR/figures/make_figures.py                                     # requires matplotlib + numpy
```

## 7. Files & Credits

`train_gpt_headmd_lookahead_2275.py` (frozen trainer), `expected_config.json`, `claim_stats.py`, `reproduce_log.py` (refuses overwrite), `run.sh`, `summary.tsv` (19 rows, `2245..2290`, `completed_utc` = local save mtime, 64-hex SHA-256s), `H100_seed{5..20}.txt` (16 formal), `dev_ablation_logs/H100_seed{2..4}.txt` (3 dev), `controls_headmd2300/` (`kfac_eigh_headmd2300.py` + `H100_seed{0..6}.txt`), `figures/` (3 PNGs + `make_figures.py`).

**Credits:** @zhangguanwei (#420), @jn2clark (#424, #419, #384, #377, #325), @congxie1108 (#388), @dudongsu (#408), @ypwang61 (#328), @OscarYau525 (#308, #309), @orange4664 (#340), @kaiyue-wen (#273, #324).

[PR #420]: https://github.com/KellerJordan/modded-nanogpt/pull/420
[PR #424]: https://github.com/KellerJordan/modded-nanogpt/pull/424
[PR #425]: https://github.com/KellerJordan/modded-nanogpt/pull/425
[arXiv:2606.25971]: https://arxiv.org/abs/2606.25971
[arXiv:2601.23000]: https://arxiv.org/abs/2601.23000

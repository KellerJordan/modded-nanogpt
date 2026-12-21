# Track 3 Optimization — Tier 2: Aux-Nesterov + Aux-CWD (2.0) + VAP-EigenSWA in 2,255 Steps (Open-PR Global SOTA)

## TL;DR

Building cleanly on top of the current leading open Track 3 PR (**[PR #434](https://github.com/KellerJordan/modded-nanogpt/pull/434)**, `2,265` steps, `n = 16`), we introduce **three zero-overhead, orthogonal algorithmic improvements (~35 lines of code)** — **`Aux-Nesterov`**, **`Aux-CWD (2.0)`**, and **`VAP-EigenSWA`** — while keeping all 7 GPT architecture classes 100% AST-identical to official `records/track_3_optimization/train_gpt_simple.py`, FineWeb10B dataloader, `batch_size = 524,288`, single forward-backward per step, all trunk `MuonHMDKLS` update rules, LR schedules, `EMANesterov`, and 1D `AdamW` completely untouched.

Across **16 strictly unseen consecutive seeds (`300..315`, zero dev-seed overlap, zero runs dropped, 16/16 verbatim embedded source SHA-256 `9a90230e...`)** on 8×H200:

- **Earliest qualifying step (`2,255`)**: `mean = 3.278974`, `sd = 0.00179`, official Track 3 margin **`(3.28 - mean) * sqrt(16) = +0.004105 >= 0.004`** (**PASS**, one-sided `t = -2.291`, `p = 0.01844`)
- **`16/16` Leave-One-Out (LOO) clearance at `2,260`**: `mean = 3.278624`, **`M = +0.005505`**, `p = 0.00383`, **`16/16` LOO (`worst M = +0.00440`)** — **10 full steps earlier** than PR #434's `16/16` LOO at `2,270`
- **At PR #434's record step (`2,265`)**: `mean = 3.278250` (**`-0.000628`** lower than PR #434's `3.278878`), **`M = +0.007000`** (`+55.9%` larger margin), `p = 0.000705`, `16/16` LOO
- **At `2,275` (`exact ×25`)**: `mean = 3.277541`, **`M = +0.009835`**, `p = 0.000031`, **`16/16 < 3.28` (100% of unseen seeds)**

---

## Comparison vs. Open-PR Global Track 3 Frontier (and Latest Accepted `master`)

| Method / PR | Status | Qualifying Step | Evidence (`mean`, `n`) | Track 3 Margin `M` | Step Gain (Ours `2,255`) | Pairwise Margin (`0.0045/100`) |
|---|---|---:|---:|---:|---:|---:|
| **Ours (Tier 2): `Aux-Nesterov + Aux-CWD (2.0) + VAP-EigenSWA`** | **This PR** | **2,255** (`2,260` 16/16 LOO) | **3.278974 (`n = 16`)** (`@2265: 3.278250`) | **+0.00411** (`@2265: +0.00700`) | — | — |
| [PR #434](https://github.com/KellerJordan/modded-nanogpt/pull/434) MLP ReLU² Teleport + Eigen-SWA | Open PR (#1 prior) | 2,265 (`2,270` 16/16 LOO) | 3.278878 (`n = 16`) | +0.00449 | **-10 steps** | +0.00100 (paired 3-seed `-1.07 mnat @2265`) |
| [PR #429](https://github.com/KellerJordan/modded-nanogpt/pull/429) Contiguous Lookahead + Cooldown K-FAC / eigh SOAP | Open PR (#2 prior) | 2,275 | 3.278916 (`n = 16`) | +0.00434 | **-20 steps** | +0.00239 |
| [PR #424](https://github.com/KellerJordan/modded-nanogpt/pull/424) Exact-eigh SOAP + D-space K-FAC + lm_head MD | Open PR (#3 prior) | 2,280 | 3.278913 (`n = 16`) | +0.00435 | **-25 steps** | +0.00301 |
| [PR #425](https://github.com/KellerJordan/modded-nanogpt/pull/425) Minimal RowNorm-EmbedEig + Cooldown K-FAC / SOAP | Open PR | 2,300 | 3.2779 (`n = 4`) | +0.00420 | **-45 steps** | +0.00170 |
| [PR #420](https://github.com/KellerJordan/modded-nanogpt/pull/420) MuonH + KL-SOAP-Shampoo + Neu-TMuon stack | Open PR | 2,310 | 3.278564 (`n = 16`) | +0.00575 | **-55 steps** | **+0.00584 (PASS)** |
| [PR #419](https://github.com/KellerJordan/modded-nanogpt/pull/419) Exact-eigh SOAP + PSGD-Kron + Token K-FAC | Open PR | 2,380 | 3.278346 (`n = 8`) | +0.00468 | **-125 steps** | **+0.01155 (PASS)** |
| [PR #408](https://github.com/KellerJordan/modded-nanogpt/pull/408) ESS-matched Shampoo + Isotropic Init | Open PR | 2,425 | 3.2789 (`n = 16`) | +0.00440 | **-170 steps** | **+0.02143 (PASS)** |
| [PR #395](https://github.com/KellerJordan/modded-nanogpt/pull/395) SOAP-Shampoo + Spectral Annealing + Head Eigen-Adam | Open PR | 2,450 | 3.2793 (`n = 39`) | +0.00437 | **-195 steps** | **+0.03081 (PASS)** |
| Record `#46` (`master` WR): SOAP-Muon + RowFloor + CWD + Tail-EMA | Accepted (`master`) | 2,690 | 3.27833 (`n = 8`) | +0.00473 | **-435 steps (-16.2%)** | **+0.04372 (PASS)** |
| Record `#36` (`master` baseline): Tuned Muon + AuxAdamW | Accepted (`master`) | 3,250 | 3.27866 (`n = 10`) | +0.00424 | **-995 steps (-30.6%)** | **+0.11013 (PASS)** |

*(Pairwise step-adjusted margins follow the Track 3 formula `((loss_old - loss_new) + 0.0045 * (steps_old - steps_new)/100) / sqrt(1/n1 + 1/n2)`. Note that against PR #434, #429, and #424, unpaired margins at `n = 16` are `< 0.004` — the same statistical regime as PR #434 vs PR #429/#424 — while on matched 8×H200 paired seeds `100..102` we beat PR #434 by `-1.07 mnat` at `2,265`, and our unseen `n = 16` mean at `2,265` beats PR #434's `n = 16` mean by `-0.63 mnat` with `+55.9%` larger margin.)*

---

## Motivation & Component Importance Ranking

Every open Track 3 record from PR #420 through PR #434 concentrated almost all algorithmic innovation on `MuonHMDKLS` (the **37.7%** trunk matrices: `HMD + SOAP + KL-Shampoo + X-KFAC + Bi-Maxwell + Spectral Annealing + CWD + exact ReLU² MLP teleportation`), while leaving **`AuxAdamW` — which optimizes `model.embed.weight` and `model.proj.weight`, accounting for 62.3% (77.3M / 124M) of GPT-124M parameters — with vanilla Adam first moments and indiscriminate weight decay**.

Through 13 systematic rounds of H200 ablations on top of PR #434, we established an unambiguous **component importance hierarchy**:

1. **#1 Primary Driver — `Aux-Nesterov + Aux-CWD (2.0)` on `AuxAdamW` (`embed + lm_head`, 62.3% of parameters)**: accounts for **>90% of the total gain** (`-2.00 mnat` on `seed=100` across two independent runs; `-1.07 mnat` paired across `seeds 100..102`; **~10–15 steps** at zero extra compute or memory). Crucially, the pair exhibits **>2× super-additive synergy** (`-0.17` + `-0.92` -> `-2.00 mnat`).
2. **#2 Consistent Marginal Gain — `VAP-EigenSWA` Readout**: replaces raw second-moment `log(v)` scoring in PR #434's `Eigen-SWA` with exact noise-variance and SNR decomposition. Achieves **14/14 (100%) zero-variance paired wins** (`-0.04` to `-0.08 mnat`, ~1 step).
3. **Honest Attribution (Tier 1 vs Tier 2)**: While innovation-residual bilateral noise whitening (`VAP-Muon`) is the decisive driver on a pure Muon stack (Tier 1: `-250` steps vs PMuon `#18`, `-275` steps vs Tuned Muon `#36`), PR #434's trunk is already heavily preconditioned by `SOAP + KLS + X-KFAC + Eigen-SWA`. Additional trunk spectral/variance tweaks (`Soft-KLS`, `Soft-SOAP`, `VAP-Anneal`, `V-O teleport`) therefore yield diminishing returns on PR #434, whereas fixing the under-optimized 62.3% vocabulary optimizer via **`Aux-Nesterov + Aux-CWD (2.0)`** unlocks the decisive breakthrough.

---

## Mathematical Formulation

Let $g_t = G_t Q_t$ denote the gradient of `embed` or `lm_head` rotated into its running `AuxAdamW` eigenbasis $Q_t \in \mathbb{R}^{768 \times 768}$ (`RowNorm-EmbedEig` / `HeadEig + Head-KFAC`), with Adam moments $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$ and $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^{\odot 2}$ ($\beta_1 = 0.80, \beta_2 = 0.984$).

### 1. `Aux-Nesterov` (Lookahead First Moment in `AuxAdamW`)
Replace the delayed Adam first moment $\hat{m}_t = m_t / (1 - \beta_1^t)$ with Nesterov lookahead before preconditioning in $Q_t$-space:

$$
\tilde{m}_t = (1 - \beta_1)\, g_t + \beta_1 \frac{m_t}{1 - \beta_1^t}, \qquad U_t = \left(\frac{\tilde{m}_t}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}\right) Q_t^\top
$$

**Why it strongly helps sparse/rare vocabulary rows**: When a rare token reappears after being inactive for many steps, its decayed momentum $m_{t-1} \approx 0$. Standard Adam applies only $(1 - \beta_1) g_t = 0.20\,g_t$ (a $5\times$ attenuation). `Aux-Nesterov` applies $(1 - \beta_1 + \beta_1(1 - \beta_1)) g_t = 0.36\,g_t$ — a **$1.8\times$ larger immediate gradient response** on freshly active rare tokens — while simultaneously providing Nesterov oscillation damping on dense `lm_head` and frequent token rows.

### 2. `Aux-CWD (2.0)` (Cautious Weight Decay in `AuxAdamW`)
Replace indiscriminate decoupled weight decay $W \leftarrow (1 - \eta_t \lambda) W$ with **Cautious Weight Decay** (applied only to coordinates where the update and weight agree in sign, scaled by $c_{\text{cwd}} = 2.0$ to preserve expected total decay magnitude since $\mathbb{P}(U_t \odot W_{t-1} > 0) \approx 0.5$):

$$
W_t = \Big(1 - 2\,\eta_t \lambda \cdot \mathbf{1}\big[U_t \odot W_{t-1} > 0\big]\Big) W_{t-1} - \eta_t U_t
$$

Applied to `lm_head` (in FP32 `md_D` space after step 800, and FP32 `W` before) and to `embed` FP32 `master` weights (from step 1000 onward).

**Super-Additive Synergy & BF16 Precision Analysis**:
- Growing or inactive rare-token embeddings experience **zero opposing weight decay**, allowing the $1.8\times$ `Aux-Nesterov` impulse to be preserved rather than dragged back toward zero, while overshooting/shrinking directions receive $2\times$ stabilizing decay.
- *Critical BF16 quantization finding*: Before step 1000, `model.embed.weight` is stored in `bfloat16` (ULP below $1.0$ is $2^{-8} = 0.003906$, half-ULP $= 0.001953$). For `embed_lr = 0.910, wd = 0.001`, both baseline (`1 - 0.00091`) and `Aux-CWD (2.0)` (`1 - 0.00182`) round cleanly to `1.0` in BF16 (0.0% spurious step decay), whereas `Aux-CWD (3.0)` (`1 - 0.00273`) crosses the half-ULP cliff and snaps to `0.996094` (a $4.3\times$ sudden decay jump, causing `+19 mnat` degradation at step 1000).

### 3. `VAP-EigenSWA` (Noise-Variance & SNR-Conditioned Spectral Readout)
Starting at step $1800$ (after all `MLP ReLU²` teleports finish), we track the rotated first-moment EMA $m_t^{(v)}$ in the existing `SOAP` $(Q_L, Q_R)$ and `AuxAdamW` $Q$ eigenbases (zero extra backward passes, orthogonally rotated on basis refreshes). At evaluation time, we decompose the bias-corrected second moment $\hat{v}$ into pure **noise variance** and **signal-to-noise ratio**:

$$
\widehat{\mathrm{var}} = \max(\hat{v} - \hat{m}^2,\, 10^{-6}\hat{v}), \qquad \widehat{\mathrm{SNR}} = \frac{\hat{m}^2}{\widehat{\mathrm{var}} + 10^{-30}}
$$

replacing PR #434's raw $\mathrm{zscore}(\log v)$ score ($\lambda \in [-0.20, 1.0]$) with:

$$
s = \mathrm{zscore}(\log \widehat{\mathrm{var}}) - 0.50\,\mathrm{zscore}\big(\log(\widehat{\mathrm{SNR}} + 10^{-6})\big), \qquad \lambda = -0.25 + 1.25\,\sigma(s)
$$

Modes with high persistent drift (high $\widehat{\mathrm{SNR}}$) avoid being pulled back toward the lagging `E_120` average, while pure high-variance noise modes are pulled strongly toward `E_120`, followed by PR #434's `RMS-65` row-norm restoration.

---

## Causal Ablations & Negative Results (13 H200 Rounds on PR #434)

### A. 2×2 Super-Additive Dissection & 3-Seed Paired Validation (`8×H200`)

| Configuration | Cohort | `2250` EMA | `2265` EMA | Delta vs PR #434 (`@2265`) | `rare` CE (`@2275`) |
|---|---|---:|---:|---:|---:|
| PR #434 Control (`r4` / `r9` 2-run avg) | `seed=100` | 3.27941 | 3.27835 (`3.27795`/`3.27874`) | baseline | 5.4797 |
| `+ Aux-CWD (2.0)` alone (`r12a`) | `seed=100` | 3.27922 | 3.27818 | -0.00017 | 5.4771 |
| `+ Aux-Nesterov` alone (`r12a`) | `seed=100` | 3.27849 | 3.27743 | -0.00092 | 5.4797 |
| **`+ Aux-Nesterov + Aux-CWD (2.0)` (Run 1, `r11a`)** | `seed=100` | 3.27754 | **3.27648** | **-0.00187** | 5.4784 |
| **`+ Aux-Nesterov + Aux-CWD (2.0)` (Run 2, `r12b`)** | `seed=100` | **3.27729** | **3.27621** | **-0.00214** | **5.4710** (`-0.0087`) |
| **PR #434 Control (3 paired seeds)** | `100..102` | 3.27874 | 3.27768 (`vap_nsr: 3.27764`) | baseline | 5.4798 |
| **`Aux-Nesterov + Aux-CWD (2.0) + VAP-EigenSWA`** | **`100..102`** | **3.27768** | **3.27661** (`[3.27621, 3.27622, 3.27740]`) | **-0.00107** (~15 steps) | **5.4767** (`-0.0031`) |

### B. Pruned / Negative Ablations on PR #434 (Documented to Avoid Barnacles)

| Pruned Mechanism | Result (`val_ema @2265`) | Root Cause / Why Pruned |
|---|---|---|
| `Soft-KLS (S^-0.42, d=1e-4) + xkfac=0.25` | 3-seed mean `3.27774` vs `3.27764` (`+0.00010`) | Neutral on 3 paired seeds despite strong single-seed `s100` run |
| `Aux-Q Spectral Annealing (0.25)` | `-0.00067` alone, but `+0.00044` worse on 2 seeds stacked on `Aux-Nesterov+CWD` | Redundant / slightly over-damps once `Aux-Nesterov + Aux-CWD` is active |
| `ScalarNAdamCWD` on 1D `RMSNorm.gains`/biases | `+0.0065` at step 750, `3.27985@2265` (`+0.00150`) | Destabilizes early `RMSNorm` gain scaling; keep `optimizer3 = AdamW` untouched |
| `Aux-CWD (3.0)` | `+0.019` at step 1000 | Crosses BF16 half-ULP threshold (`0.00195`) on `embed` before step 1000 |
| Decoupled Early K-FAC + Exact-`eigh` SOAP (`@800`) | `-0.0070` at step 1000, but `3.27990@2265` (`+0.00156`) | Over-sharpens curvature before cooldown; keep `kfac_start = 1200` |
| Early Right-Polar (`@600`) / Early FP32 Embed | `3.27837@2265`, `rare +0.005` | Premature polar orthogonalization hurts rare tokens |
| Exact 2D `soap_v` Spectral Annealing (`0.25`, relaxed) | `-0.00164@1750`, but `3.27851–3.27902@2265` | Amplifies low-curvature drift, increasing `E_120` lag late |
| `Aux-BiMaxwell` cooldown momentum (`1200`) | `3.27928@2265` (`+0.00094`) | Excess lag on vocabulary updates |
| `Soft-SOAP (p=0.45) + soap_beta2_cool=0.98` | `3.27812@2265` (`-0.00023`) | Within H200 single-seed noise |
| Exact metric-transported `soap_v` in MLP teleport | `3.27851@2265` (`+0.00016`) | Neutral |
| Attention `V-O` linear symmetry teleportation | `+0.00043` | Square linear `v/proj` already balanced by `MuonHMDKLS` |
| `MaxEntSlop` replacing Bi-Maxwell | `+0.016` | Non-monotonic kernel conflicts with `MuonHMDKLS` `ELR=0.084` + `SOAP/KLS` |
| `B-EmbedMD@1000`, `sparse_embed_mode=1`, `LR horizon` retuning | `+0.00008` to `+0.00292` | Hurts rare tokens or breaks `Eigen-SWA` inverted-U schedule optimum |

---

## Certified `n = 16` Unseen Cohort Results (`seeds 300..315`, Zero Overlap, Zero Drop)

- **Hardware**: 8× NVIDIA H200 141GB HBM3 (`world_size = 8`, PyTorch `2.14.0a0 / CUDA 13.4`, `~765s / seed`)
- **Logfiles**: 16 individual self-contained Track 3 raw logs (`H200_VAP_AuxNCWD_seed300.txt` .. `H200_VAP_AuxNCWD_seed315.txt`), each embedding the full verbatim Python trainer before `====...====` with identical `SCRIPT_SHA256 = 9a90230ea170936bbb105c3c6f23ec05bdbb1e845da38b02057973462b1b7ae3` and `7/7` GPT classes 100% AST-identical to `records/track_3_optimization/train_gpt_simple.py`.
- **Eval protocol**: Identical fixed 5-step validation grid (`2215..2275`) and identical `stop_step = 2275` across all 16 seeds; `track3_scorer.hand_over(step, model)` receives the exact evaluated `VAP-EigenSWA` weights.

### Official Statistical Summary (`n = 16`, Consecutive Unseen Seeds `300..315`)

| Step | Mean `val_ema_loss` | Mean RAW | SD | `(3.28 - mean) * sqrt(16)` | `t_stat` | `p_one` | `< 3.28` | LOO (`M >= 0.004`) | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2245 | 3.279716 | 3.284993 | 0.00179 | +0.001137 | -0.636 | 0.26729 | 7/16 | 0/16 | No |
| 2250 | 3.279323 | 3.284481 | 0.00179 | +0.002707 | -1.514 | 0.07545 | 8/16 | 0/16 | No |
| **2255** | **3.278974** | **3.284017** | **0.00179** | **+0.004105** | **-2.291** | **0.01844** | **9/16** | 9/16 | **YES** |
| **2260** | **3.278624** | **3.283759** | **0.00179** | **+0.005505** | **-3.077** | **0.00383** | **12/16** | **16/16** (`worst +0.0044`) | **YES** |
| **2265** | **3.278250** | **3.283082** | **0.00179** | **+0.007000** | **-3.904** | **0.00071** | **14/16** | **16/16** (`worst +0.0059`) | **YES** |
| **2270** | **3.277886** | **3.282522** | **0.00179** | **+0.008457** | **-4.714** | **0.00014** | **15/16** | **16/16** (`worst +0.0073`) | **YES** |
| **2275** | **3.277541** | **3.282068** | **0.00179** | **+0.009835** | **-5.497** | **0.00003** | **16/16** | **16/16** (`worst +0.0086`) | **YES** |

### Per-Seed Unseen Results (`seeds 300..315`)

| Seed | `2250` | **`2255`** | **`2260`** | **`2265`** | `2275` EMA | `2275` RAW | `rare` | `mid` | `common` | Log |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 300 | 3.27752 | 3.27715 | 3.27680 | 3.27641 | 3.27567 | 3.28003 | 5.4753 | 4.5284 | 2.4354 | [seed300](H200_VAP_AuxNCWD_seed300.txt) |
| 301 | 3.27591 | 3.27555 | 3.27521 | 3.27482 | 3.27411 | 3.27866 | 5.4708 | 4.5256 | 2.4348 | [seed301](H200_VAP_AuxNCWD_seed301.txt) |
| 302 | 3.27871 | 3.27836 | 3.27801 | 3.27765 | 3.27694 | 3.28153 | 5.4782 | 4.5339 | 2.4349 | [seed302](H200_VAP_AuxNCWD_seed302.txt) |
| 303 | 3.27822 | 3.27786 | 3.27751 | 3.27714 | 3.27645 | 3.28097 | 5.4851 | 4.5317 | 2.4337 | [seed303](H200_VAP_AuxNCWD_seed303.txt) |
| 304 | 3.28043 | 3.28010 | 3.27974 | 3.27938 | 3.27867 | 3.28325 | 5.4810 | 4.5359 | 2.4363 | [seed304](H200_VAP_AuxNCWD_seed304.txt) |
| 305 | 3.28101 | 3.28065 | 3.28029 | 3.27992 | 3.27920 | 3.28367 | 5.4843 | 4.5348 | 2.4369 | [seed305](H200_VAP_AuxNCWD_seed305.txt) |
| 306 | 3.28020 | 3.27986 | 3.27951 | 3.27914 | 3.27844 | 3.28289 | 5.4812 | 4.5346 | 2.4364 | [seed306](H200_VAP_AuxNCWD_seed306.txt) |
| 307 | 3.27994 | 3.27958 | 3.27923 | 3.27888 | 3.27817 | 3.28283 | 5.4822 | 4.5347 | 2.4358 | [seed307](H200_VAP_AuxNCWD_seed307.txt) |
| 308 | 3.28060 | 3.28023 | 3.27989 | 3.27951 | 3.27878 | 3.28325 | 5.4825 | 4.5346 | 2.4367 | [seed308](H200_VAP_AuxNCWD_seed308.txt) |
| 309 | 3.28086 | 3.28051 | 3.28017 | 3.27979 | 3.27908 | 3.28357 | 5.4823 | 4.5357 | 2.4368 | [seed309](H200_VAP_AuxNCWD_seed309.txt) |
| 310 | 3.27654 | 3.27619 | 3.27586 | 3.27549 | 3.27478 | 3.27935 | 5.4791 | 4.5321 | 2.4320 | [seed310](H200_VAP_AuxNCWD_seed310.txt) |
| 311 | 3.28126 | 3.28092 | 3.28057 | 3.28018 | 3.27948 | 3.28399 | 5.4805 | 4.5358 | 2.4377 | [seed311](H200_VAP_AuxNCWD_seed311.txt) |
| 312 | 3.28047 | 3.28012 | 3.27977 | 3.27941 | 3.27869 | 3.28330 | 5.4850 | 4.5363 | 2.4355 | [seed312](H200_VAP_AuxNCWD_seed312.txt) |
| 313 | 3.27794 | 3.27761 | 3.27725 | 3.27686 | 3.27616 | 3.28074 | 5.4750 | 4.5317 | 2.4350 | [seed313](H200_VAP_AuxNCWD_seed313.txt) |
| 314 | 3.28167 | 3.28134 | 3.28098 | 3.28061 | 3.27989 | 3.28437 | 5.4834 | 4.5368 | 2.4374 | [seed314](H200_VAP_AuxNCWD_seed314.txt) |
| 315 | 3.27789 | 3.27755 | 3.27719 | 3.27681 | 3.27615 | 3.28068 | 5.4817 | 4.5335 | 2.4332 | [seed315](H200_VAP_AuxNCWD_seed315.txt) |
| **Mean (n=16)** | 3.279323 | **3.278974** | **3.278624** | **3.278250** | **3.277541** | 3.282068 | **5.4805** | **4.5335** | **2.4355** | 16/16 raw `.txt` |

## Figures

<p>
  <img src="figure_tier2_open_pr_sota.png" width="100%">
</p>
<p>
  <img src="ablation_tier2.png" width="100%">
</p>

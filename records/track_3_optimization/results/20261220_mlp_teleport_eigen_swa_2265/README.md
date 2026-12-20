# 2,265 steps: MLP ReLU² symmetry teleportation + curvature-conditioned Eigen-SWA

`val_ema_loss < 3.28` at **2,265 steps** (`n = 16` consecutive seeds `0..15`, zero runs dropped).

- **425 fewer steps** than the latest accepted record `#46` (`2,690`, `-15.8%`)
- **985 fewer steps** than the tuned Muon baseline `#36` (`3,250`, `-30.3%`)
- **3,360 fewer steps** than AdamW `#2` (`5,625`, `2.48×` fewer)
- **10 fewer steps** than the lowest open submission `#429` (`2,275`)

## Summary (`n = 16`, consecutive seeds `0..15`)

| Step | Mean `val_ema_loss` | SD | `(3.28 - mean) * sqrt(16)` | `p_one` vs `3.28` | `< 3.28` | LOO (`M >= 0.004` / `p < 0.01`) | Pass (`>= 0.004`) |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2255 | 3.279577 | 0.00135 | +0.001690 | 0.11570 | 9/16 | 0/16 / 0/16 | no |
| 2260 | 3.279232 | 0.00136 | +0.003070 | 0.01952 | 11/16 | 0/16 / 1/16 | no |
| **2265** | **3.278878** | **0.00136** | **+0.004490** | **0.00240** | **14/16** | **13/16 / 16/16** | **yes** |
| **2270** | **3.278523** | **0.00136** | **+0.005910** | **0.00029** | **15/16** | **16/16 / 16/16** | **yes** |
| **2275** | **3.278175** | **0.00136** | **+0.007300** | **0.00004** | **15/16** | **16/16 / 16/16** | **yes** |

Every seed evaluates on the identical fixed 5-step validation grid (`2245..2275`) and stops at the identical step (`2275`). `2,265` is the earliest grid step passing `(3.28 - mean) * sqrt(n) >= 0.004` (Rule 5); `2,270` clears `16/16` leave-one-out (`worst M = +0.005050`); and `2,275` (`exact ×25`) reaches `M = +0.007300`.

### Strictly held-out subset (`n = 13`, seeds `3..15`, zero dev-seed overlap)

| Step | Mean `val_ema_loss` | SD | `(3.28 - mean) * sqrt(13)` | `p_one` vs `3.28` | LOO (`M >= 0.004`) | Pass |
|---:|---:|---:|---:|---:|---:|:---:|
| **2265** | **3.278854** | 0.00138 | **+0.004133** | 0.00558 | 8/13 | **yes** |
| **2270** | **3.278499** | 0.00138 | **+0.005411** | 0.00102 | **13/13** | **yes** |

## Verification & reproduction

Recompute all tables, `16/16` byte-for-byte embedded script SHA-256 checks (`c8238478...`), and `7/7` GPT AST identity against `../../train_gpt_simple.py`:

```bash
python3 claim_stats.py
```

Reproduce one seed (`4×H100`, `PyTorch 2.9.1+cu129` in our runs; also supports `1, 2, 4, 8` GPUs):

```bash
torchrun --standalone --nproc_per_node=4 train_gpt_v9_solo1.py --seed 0 --val_sparse
```

All 7 architecture classes (`RMSNorm`, `Linear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`), FineWeb10B dataloader, `batch_size = 524,288`, `val_tokens = 10,485,760`, and single forward+backward per step are 100% untouched from `train_gpt_simple.py`. Zero val-set feedback enters training or readout, and `track3_scorer.hand_over(step, model)` receives the exact evaluated `Eigen-SWA` weights.

## Lineage & what is new

Built on the open Track 3 `#424` stack (`@jn2clark`, on `#420` by `@zhangguanwei`) with `RowNorm-EmbedEig` from `#425` (`@zabr1314`), early bounded log-gain `B-HeadMD` (step 800), and cooldown cross-coupled per-token `X-KFAC` (`alpha = 0.5, stride = 2`). Two orthogonal mechanisms break past the `2,275` plateau:

1. **Exact `ReLU²` MLP symmetry teleportation.** Scaling row `k` of `W_fc` and `b_fc` by `c_k > 0` and column `k` of `W_proj` by `c_k^-2` leaves `W_proj @ ReLU(W_fc x + b_fc)^2` mathematically invariant (`FP64 max |Δy| = 8.33e-16`), while rescaling gradients asymmetrically (`G_fc -> c_k^-1 G_fc`, `G_proj -> c_k^2 G_proj`). Every 25 steps across `[50, 1800]` (71 teleports), we compute the damped per-unit gradient-balancing factor `c_k` (`alpha = 0.25`, geometric mean scale preserved) across all `36,864` MLP units and transport optimizer states across (Zhao et al., *Symmetry Teleportation for Accelerated Optimization*, 2022).
   - *Transport scope:* Weights, biases, `momentum`, `slow`, `AdamW(b_fc)` moments, `EMANesterov`/`anchor_ema`/`eswa_ema` buffers, HMD gauge-invariant `gr/gc` states, and gauge-facing SOAP factors (`soap_l` of `fc`, `soap_r` of `proj`) are transported exactly. `soap_v` is re-rotated orthogonally into the refreshed eigenbasis (omitting the diagonal metric factor inside `Q_old^T Q_new`); opposite-side SOAP factors (`soap_r` of `fc`, `soap_l` of `proj`) and `_tp_grad_ema` are left untransported; KL-Shampoo `sa`/`sb` receive diagonal rescaling.
2. **Curvature-conditioned `Eigen-SWA` + trajectory `RMS-65` row-norm restoration.** Starting at step `1750`, we maintain an FP32 `tau = 120` EMA `E_120`. At evaluation time, rather than applying a scalar blend, we project `(E_120 - theta_T)` into each matrix's existing optimizer eigenbasis (`SOAP` `(Q_L, Q_R)` for all 72 trunk matrices; `AuxAdamW` `Q` for `lm_head` and `embed`) and blend each mode by its standardized log second moment `v_ij`:
   $$\lambda_{ij} = -0.2 + 1.2\,\sigma\big(\mathrm{zscore}(\log v_{ij})\big)$$
   sending high-variance noisy eigenmodes toward `1.0` (`E_120`) and low-variance drifting ravine modes toward `-0.2` (mild forward extrapolation), followed by smooth trajectory RMS row-norm restoration `sqrt(EMA_65(||theta_t||^2))` from step `2060`. Uses 2 universal scalar parameters (`-0.2, 1.0`) and zero extra forward/backward passes.

## Disclosures

- **Dev-seed overlap:** Seeds `0..2` were used during development. As shown above, strictly held-out `seeds 3..15` (`n = 13`) independently clear the `>= 0.004` bar at **both** `2,265` (`M = +0.004133`) and `2,270` (`M = +0.005411`, `13/13` LOO).
- **Eval cadence:** Uses a fixed 5-step validation grid (`2245..2275`, identical across all 16 seeds), matching open PRs `#420`, `#424`, and `#429`. At the exact multiple-of-25 step `2,275`, mean is `3.278175` (`M = +0.007300`).
- **Pairwise step-adjusted significance (`0.0045` per 100 steps, bar `>= 0.004`):** At `2,265` (`2,270`), clears pairwise significance vs Record `#46` (`+0.04290` / `+0.04320`), `PR #419` (`+0.01073` / `+0.01103`), and `PR #420` (`+0.00484` / `+0.00521`), while vs `PR #424` (`+0.00201` / `+0.00238`) and `PR #429` (`+0.00138` / `+0.00175`) it is not unpaired pairwise-significant at `n = 16`. On the same `4×H100` stack paired across seeds `0..15` against our `2,275` baseline (`G3`), the gain is `-0.000620` at `2,265` (`p = 0.00483`) and `-0.000602` at `2,270` (`p = 0.00570`).
- **Hardware:** All 16 runs executed on `4× NVIDIA H100 80GB HBM3` (`world_size = 4`, `PyTorch 2.9.1+cu129`). Multi-rank ownership and collectives have been verified for `world_size ∈ {1, 2, 4, 8}` by static audit and mock-distributed simulation, though live `8×H100` execution has not yet been run.

## Files

- `train_gpt_v9_solo1.py` — standalone training script (`SHA-256: c82384789a0990131afdd6b928f78e6c894949bed2ae0a7a517e744bbedfee63`, also embedded verbatim in all 16 logs)
- `H100_V9_seed0.txt` .. `H100_V9_seed15.txt` — all 16 consecutive raw training logs
- `summary.tsv` — per-seed validation loss table & SHA-256 manifest
- `claim_stats.py` — stdlib-only verifier recomputing every statistic and AST/SHA check directly from the logs

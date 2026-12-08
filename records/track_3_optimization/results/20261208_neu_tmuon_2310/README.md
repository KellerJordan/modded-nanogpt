## Summary

Adds a Track 3 result for a hidden-matrix optimizer stack built on record [#37](https://github.com/KellerJordan/modded-nanogpt/pull/324) (MuonH with aux-Adam hyperparameters grafted from [#36](https://github.com/KellerJordan/modded-nanogpt/pull/323)). It reaches val_loss 3.28 in **2310 steps** (n=16), **380 steps below the current record `#46` (2690)** and **70 steps below the lowest open submission**, PR [#419](https://github.com/KellerJordan/modded-nanogpt/pull/419) (2380, n=8).

This is not a single lever on the current record but a parallel branch to the `#44` → `#45` → `#46` SOAP-Muon lineage: architecture, data and batch size are `#37`'s and unchanged, and everything on the hidden matrices is replaced. Init and the aux AdamW groups keep `#37`'s structure with a few changes, listed in the last row of the table below. The base of the stack is existing Track 3 work; of the directions below, only two are new here: the momentum and the schedule.

| direction | new here | reimplemented from an accepted record | adapted from an open PR or the literature |
| - | - | - | - |
| core and preconditioner | — | NorMuonH ([#8](https://github.com/KellerJordan/modded-nanogpt/pull/273)) | row/col gain decomposition (MD Decoupling, [arXiv:2606.25971](https://arxiv.org/abs/2606.25971)), KL-SOAP-Shampoo ([#388](https://github.com/KellerJordan/modded-nanogpt/pull/388)) |
| momentum | Neu-TMuon | — | bi-Maxwell ([#340](https://github.com/KellerJordan/modded-nanogpt/pull/340)) |
| shaping the update | — | RowFloor, CWD ([#46](https://github.com/KellerJordan/modded-nanogpt/pull/328)), radial brake ([#29](https://github.com/KellerJordan/modded-nanogpt/pull/294)), EMA-Nesterov ([#39](https://github.com/KellerJordan/modded-nanogpt/pull/308), [#40](https://github.com/KellerJordan/modded-nanogpt/pull/309)) | spectral annealing ([#384](https://github.com/KellerJordan/modded-nanogpt/pull/384), [#408](https://github.com/KellerJordan/modded-nanogpt/pull/408)), anchor ([#377](https://github.com/KellerJordan/modded-nanogpt/pull/377)) |
| schedule | rsqrtlin ELR | — | — |
| eval readout | — | tail-EMA ([#45](https://github.com/KellerJordan/modded-nanogpt/pull/325)), reference extrapolation ([#42](https://github.com/KellerJordan/modded-nanogpt/pull/312)) | row-norm projection ([#338](https://github.com/KellerJordan/modded-nanogpt/pull/338)) |
| init and aux | — | `mlp.fc` depth scaling `1 - 0.3·l/(L-1)` and paired norm gains `1 ∓ 0.125` ([#46](https://github.com/KellerJordan/modded-nanogpt/pull/328)) | from step 1000, an FP32 master copy of the token embedding ([#377](https://github.com/KellerJordan/modded-nanogpt/pull/377), [#384](https://github.com/KellerJordan/modded-nanogpt/pull/384)) and eigenbasis Adam on `lm_head` ([#384](https://github.com/KellerJordan/modded-nanogpt/pull/384)); aux Adam `β2=0.984`, head and scalar LRs `1.5×` `#37`'s |

**The core.** The optimizer steps `D` in `W = diag(g_r) D diag(g_c)` (two-sided MD Decoupling; the softplus gains take Adam at `GLR=0.055`). The direction is the Newton–Schulz polar factor for the first 45 steps, then `P_a SOAP(M) P_b`, with `P_a`, `P_b` the inverse square roots of the two coupled KL-Shampoo factors, recomputed every step. Each neuron slice is RMS-normalized (NorMuon-style, stateless) and the step has size `lr·‖D‖`. The norm is not retracted to its initial value: under the radial brake (`RADIAL=0.5`) it is re-pinned each step to its first-order radial target, so `‖D‖` grows over training.

**Momentum.** bi-Maxwell: one fast and one slow EMA in place of Muon's single one, here `0.82` / `0.98` mixed at weight `0.45`, engaged at step 565, once the matrix LR has decayed past `0.55` of peak. **Neu-TMuon** then damps, per neuron and only where the step would grow the neuron's norm, the component along the direction matrix `D`, with exact slice-norm restoration, on the momentum before the core and the update after it (`PRE_TAN=0.05`, `POST_SR=0.05`, `CAUT_TAN=2.0`, `NEU_SPLIT=0.65`, `TAN_DEPTH=-0.30`); see [On Neu-TMuon](#on-neu-tmuon).

**Shaping the update.** Spectral annealing `ANNEAL=0.15` shrinks the update more along the top spectral directions as the LR decays. **RowFloor** `0.9`, **radial brake** `0.5` and **Cautious Weight Decay** `0.035477` sit under an **EMA-Nesterov** + **anchor-extrapolated gradient** `0.45` outer wrapper.

**The schedule.** **rsqrtlin**, closed form `eta·(1 + t/tau)^-alpha·(1 - t/T)` with `alpha=0.5`, `tau=39.86`, `eta=0.084`, `T=2559.45`, depth-tilted by `ELR_DEPTH=0.3`; see [On the ELR schedule](#on-the-elr-schedule) for where the form comes from. It sets only the tangential step of `D`; the radial step, gain LR, CWD and the bi-Maxwell switch-on stay on the base schedule (`lr=0.03`, `1 - sqrt(progress)` over 2589 steps, which crosses `0.55` of peak at step 565).

**Eval readout**, on the weights used for the validation forward pass only; training is untouched. Pre-declared: tail-EMA `tau=75` accumulated from step 2143, blended per parameter group (`0.8` block-0 matrices, `0.55` matrices of blocks 1–11, `1.0` scalars, `0.5` `lm_head`, `0.5` token embedding), row-norm projection, and reference extrapolation with the reference stashed at step 2120 and `gamma=-0.05`.

---

## Statistical result

16 seeded runs (seeds 9300..9315), eight NVIDIA H20 GPUs per run, standard 524,288-token global batch, one forward/backward per update. Every run stops at step 2310, a stop step declared beforehand, and is validated there and at the preceding points; none was stopped early, dropped or selected on validation loss. The reported quantity is `val_ema`, the pre-declared readout.

| batch | n | mean val_ema | std | sem | min | (3.28 − mean) · √n | pass ≥ 0.004? |
| - | -: | -: | -: | -: | -: | -: | :-: |
| **seeds 9300..9315 @ 2310** | **16** | **3.278564** | **0.00107** | **0.00027** | **3.27663** | **0.00574** | **✅** |
| seeds 9300..9315 @ 2300 | 16 | 3.279339 | 0.00107 | 0.00027 | 3.27739 | 0.00264 | ❌ |

Against published results, each at its own step, by the README's rule (0.0045 loss per 100 steps):

| Result | Steps | Our step count is | Pairwise statistic (must be at least 0.004) |
| - | -: | -: | -: |
| [#46](https://github.com/KellerJordan/modded-nanogpt/pull/328), accepted record (n=8) | 2690 | 380 fewer | 0.0389 |
| [#408](https://github.com/KellerJordan/modded-nanogpt/pull/408), open (n=16) | 2425 | 115 fewer | 0.0152 |
| [#419](https://github.com/KellerJordan/modded-nanogpt/pull/419), lowest open submission (n=8) | 2380 | 70 fewer | 0.0068 |

This is a single batch: trainer, seeds, stop step and readout were fixed before any run, and no run in it doubled as a control for another experiment, so there is nothing pooled or selected to account for. An independent batch on seeds 9200..9215, run with the longer trainer this file was condensed from (its optimizer is bitwise identical to this one on identical gradients), gives mean 3.278668 at 2310 (statistic 0.00533, also passing). `claim_stats.py`, included next to the logs, recomputes both tables from the logs on a CPU with the standard library, checks that every logfile embeds the submitted trainer byte for byte and that the seed set is exactly 9300–9315, and exits with an error if any part of the claim fails.

![val_ema descent against #46 and #419](figure.png)

## Reproduce

```bash
torchrun --standalone --nproc_per_node=8 \
  records/track_3_optimization/results/20261208_neu_tmuon_2310/train_gpt_neu_tmuon_2310.py --seed <seed>
```

The submitted trainer produced every log, with all hyperparameters hardcoded and `--seed` its only argument, on 8× NVIDIA H20 GPUs with PyTorch 2.9.1 (CUDA 12.9); each log records its version in the header.

---

## Ablation (on the 2320-step configuration)

All ablations below were run on the 2320-step configuration this PR originally submitted, not re-run on the 2310-step trainer. Leave-one-out, each component disabled in isolation, paired against the full 2320-step stack on the same four seeds (eight for the first row) and converted to a step delta the way `#46` reports (0.00007 val_ema per step near 2320). That configuration differs from the submitted one only in the schedule length (2583 instead of 2589 steps), the Newton–Schulz warm start (100 instead of 45 steps), the bi-Maxwell constants (`0.84` / `0.98` at `0.418`, from `0.523` of peak) and the ELR constants (`tau=39.77`, `eta=0.0822`, `T=2553.95`). `sem of Δ` is the standard error of the per-seed difference, so a row is only meaningful when the delta is a few times larger than it:

| direction | component disabled | Δ mean val_ema | sem of Δ | ≈ Δ steps |
| - | - | -: | -: | -: |
| core and preconditioner | row/col gain decomposition | +0.0128 † | 0.0008 | +183 † |
| core and preconditioner | KL-SOAP-Shampoo | +0.0027 | 0.0004 | +39 |
| momentum | Neu-TMuon (`PRE_TAN`, `POST_SR`) | +0.0031 | 0.0007 | +44 |
| shaping the update | EMA-Nesterov | +0.0025 | 0.0005 | +35 |
| shaping the update | spectral annealing | +0.0016 | 0.0004 | +23 |
| shaping the update | Cautious Weight Decay | +0.0004 | 0.0004 | +6 |
| shaping the update | RowFloor | −0.0004 | 0.0005 | −5 |
| schedule | rsqrtlin ELR (→ the `1 - sqrt(progress)` decay it replaces) | +0.0090 | 0.0005 | +129 |
| eval readout | tail-EMA | +0.0034 | 0.0002 | +48 |

Not every component has a row: bi-Maxwell, the radial brake and the anchor were screened on the stack this one descends from and were not re-measured at 2320.

† Run on eight seeds rather than four. Six completed normally (+0.0097 / +0.0123 / +0.0124 / +0.0129 / +0.0144 / +0.0151, mean +0.0128) and two diverged, to 3.3166 and 5.8636; a mean over all eight (+0.34) says nothing, so the table reports the six. The two divergences are worth knowing about — no other component in this table destabilizes training when removed — but they are not in the step figure.

Two of the shaping rows are not doing measurable work. A four-seed paired screen on this setup has a run-to-run spread of roughly 0.0005, so Cautious Weight Decay and RowFloor are both indistinguishable from zero; RowFloor in particular comes from `#46`, where the core is different. We left them in because the submitted runs were made with them and neither costs anything, but nothing here depends on either.

---

## On Neu-TMuon

The core re-pins each matrix's norm every step to its first-order radial target, so the radial part of a step is decided by the radial brake and only shape and direction changes are free. Neu-TMuon, as an extension to the Mano optimizer ([arXiv:2601.23000](https://arxiv.org/abs/2601.23000)), applies that one level down, on the **functional neuron axis** — the axis along which one slice is one neuron (`dim=1` for q/k/v/mlp.fc, `dim=0` for attn.proj/mlp.proj), the axis NorMuon and RowFloor already use. Like the rest of the core it acts on the direction matrix `D`, not on the physical weight `W`. Per neuron slice `i`, remove part of the component along `D_i`, then rescale the slice back to its original length. For the momentum `M` before the core (`PRE_TAN`):

```
a    = alpha * depth(l) * time(t)                # alpha = 0.05, scaled per layer and per step
c_i  = <M_i, D_i> / |D_i|^2                      # radial coefficient of this neuron
w_i  = 2 * a if c_i < 0 else 0                   # one-sided: only steps that would grow |D_i|
M~_i = M_i - w_i * c_i * D_i                     # partial radial removal
M^_i = M~_i * |M_i| / |M~_i|                     # exact slice-norm restoration
```

and identically for the update after the core (`POST_SR`), with the same `alpha = 0.05` and the same scaling. The damping is one-sided (`CAUT_TAN=2.0`): under `D <- D - step·u`, a slice with `c_i < 0` is about to grow and loses `2a` of its radial component, while a slice with `c_i >= 0` is left alone. `depth(l) = 1 + TAN_DEPTH·(2l/(L-1) - 1)` with `TAN_DEPTH=-0.30`, i.e. `1.30` at layer 0 down to `0.70` at layer 11 (below). `time(t)` (`TAN_COOL=450`) is `1.30` until 450 steps before the stop step (step 1860), then falls linearly to `0.50` at step 2310. The outward weight `2a` is therefore `0.091`–`0.169` across layers for most of training and `0.035`–`0.065` at the stop step; `w_i = 1` would be an exact per-neuron tangent projection, so this is a light damp, not a constraint. (`NEU_SPLIT=0.65` is a separate knob: it measures 65% of the radial brake's radial component per neuron slice rather than on the matrix as a whole, with half of `TAN_DEPTH`'s depth tilt.)

The restoration is what makes it survive: since `|M^_i| = |M_i|` exactly, the map is a pure rotation of each slice in the plane spanned by `M_i` and `D_i`, so no norm moves and the radius pin preserves the change instead of undoing it.

Two variants of the same rotation are on in the submitted configuration. For `attn.q` and `attn.k` the slice is a whole attention head (a `128 × 768` block) rather than one neuron. The slow branch of the bi-Maxwell momentum gets the same one-sided slice rotation, with head fibers, before the two branches are mixed, at a fixed `alpha = 0.04` (`SLOW_TAN=0.04`, outward weight `0.08`) with no depth or time scaling.

It also wants the **opposite depth tilt to the ELR**. `TAN_DEPTH=-0.30` is the `depth(l)` factor above, the mirror image of `ELR_DEPTH=+0.30`: shallow blocks take the smaller tangential step, so that is where tangential motion is weakest against radial drift and per-neuron protection is worth most. The counter-tilt alone measured `-0.00045` on a three-seed screen of the 2380 stack (all three seeds negative), inside the noise of screens that size; together with the head fibers and the slow-branch rotation, the geometry block was worth 25 steps on the stack as it stood then (2405 → 2380).

---

## On the ELR schedule

This started as an early experiment with no schedule in mind: we re-logged PR [#408](https://github.com/KellerJordan/modded-nanogpt/pull/408)'s per-step effective learning rate (ELR) just to see [what shape the learning rate traces over training](https://hy.tencent.ai/research/elr). It fits `eta·(1 + t/tau)^-alpha·(1 - t/T)` closely, and we call the `alpha=1/2` member **rsqrtlin**.

The closed form made the sweep cheap, and one knob dominated it: the time-scale `tau`, which sets how much of the learning rate is spent in the first few hundred steps. It does not transfer. This stack wants `tau ≈ 40`; a plain MuonH base wants `tau ≈ 1400` (4 seeds at 3250 steps, `tau` = 50 / 500 / 1400 / 5000 → 3.29120 / 3.27801 / 3.27653 / 3.27705), and there `tau ≈ 40` is *worse* than linear decay by +0.011 to +0.017. The two stacks sit a factor of 35 apart under the same hyperball constraint, so we treat `tau` as a per-stack hyperparameter rather than part of the schedule, and hope future work will show what decides it.

The second axis is depth. `ELR_DEPTH=0.3` scales layer `l`'s tangential ELR by `exp(d·(l/(L-1) - 1/2))` — `0.861` at layer 0, `1.162` at layer 11, log-mean unchanged: deep layers want the larger relative step. The sign matters far more than the size: on a 4-seed paired screen `d=+0.3` was worth `-0.00178` while `d=-0.3` cost `+0.00371` and `d=0.6` was no better than `d=+0.3` (`-0.00155`), and `d=+0.3` then passed on 16 fresh seeds at 2410 (mean 3.278771, statistic 0.00491). That asymmetry is our best evidence that the depth profile is real rather than a tuning artifact, and it is what motivated the opposite tilt on the Neu-TMuon side.

---

## Acknowledgement

Co-authored with [@Yufei-Gu-451](https://github.com/Yufei-Gu-451) and [@Juqiu-Wang](https://github.com/Juqiu-Wang). Many thanks to the Tencent Hunyuan team for providing the computational resources.
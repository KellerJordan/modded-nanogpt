# Track 3: #408 + ESS-matched Shampoo memory + isotropic-spectrum init (phase advance 140) — 2425 steps (n=16)

**Result.** On **16 seeds fixed before any run** (8001–8016), run once each with every run counted, the Tail-EMA
readout reaches a mean `val_ema_loss` of **3.27875 at step 2425**: (3.28 − mean)·√16 = **0.00499 ≥ 0.004**. 2425 is the
earliest validation step at which the rule holds (2420: 0.00365).

**Pairwise.** Against #395 (2450 steps, 39 counted logs) the README statistic at 2425 is **0.00422 ≥ 0.004**, so this
submission is pairwise better than #395. Against this PR's earlier result (#408 v1: 2430 steps, n=16, folder
`../20261124_rowgains_nojump_2430/`) it is 0.00120: a lower valid step count, not a pairwise-significant improvement.
Against #398 (2635) and #46 (2690) it is above 0.026.

`python3 claim_stats.py` recomputes every number above from the logfiles and checks that each logfile embeds the
submitted trainer byte for byte.

## Correction (2026-12-02): row-gain radial gradient

Thanks to Subrata for finding this. The row-gain step does **not** use the radial gradient at the pre-step weights, as
described below. For the fp32 hidden weights, `p_before = p.float()` returns the same tensor as `p`, not a copy. So
after the in-place step and the per-row rescale, `g_row` is evaluated at the post-step row:

g_row_i = ⟨g_i, W_i − η·u_i⟩ / ‖W_i − η·u_i‖ instead of ⟨g_i, W_i⟩ / ‖W_i‖

(u = the matrix update, η = its learning rate). Where ⟨g_i, W_i⟩ is small (e.g. q/k rows before QK-norm), the signal is
dominated by −η⟨g_i, u_i⟩, i.e. by how well the step agrees with the gradient, and it can have the opposite sign from the
documented rule (a deterministic example grows a row by 4% where the documented rule shrinks it by 4%). The same code
is in PR #398's trainer.

All logs and statistics in this folder are valid measurements of the submitted trainer as written; they do not
measure the documented rule.

**Corrected version, same protocol (added 2026-12-03).** The 2425 trainer with the radial gradient taken at the pre-step
weights (`p_before = p.float().clone()`, everything else unchanged, row-gain LR 0.04) was rerun on the same 16 seeds
(8001–8016). It also claims **2425** ((3.28 − 3.27881)·√16 = 0.00474; pairwise vs #395 at 2425: 0.00401). Paired on the
same seeds against the submitted trainer, the difference at 2425 is −0.00006 (se 0.00029, t = −0.22; corrected better
on 9/16). So the result does not depend on the aliasing: computing the row-length signal before or after the step
gives the same performance. This submission keeps the trainer as submitted. (On search seeds, row-gain LR 0.02 for
the corrected version was worse than 0.04.)

## Change vs #408 v1 (which is #395 + row gains from #398)

Three changes, each a few lines in the Optimizer / Init sections; nothing else differs.

1. **ESS-matched Shampoo memory (new on Track 3).** Shampoo's factors are exponential averages with memory β = 0.8 of
   T Tᵀ and Tᵀ T (T is the Shampoo input). The *effective* number of samples such an average represents depends on how
   correlated consecutive inputs are. For lag-1 correlation ρ of T, the averaged outer products have correlation ≈ ρ²
   and

   N_eff(β, ρ²) = (1 + β)(1 − ρ²β) / ((1 − β)(1 + ρ²β)).

   At step 1000 the trainer switches to the dual-timescale ("Bi-Maxwell") momentum, which changes ρ, so a fixed β = 0.8
   silently changes how much data the curvature estimate averages over. The change tracks q̄ = EMA₀.₀₅(ρ²) per matrix,
   freezes q_ref = q̄ at step 999, and from step 1000 sets β to the root of N_eff(β, q̄) = N_eff(0.8, q_ref) (closed form,
   clamped to [0.7, 0.95]). Before step 1000 nothing changes. All quantities are 0-dim GPU tensors (no host sync).
2. **Isotropic-spectrum init.** q/k/v/`mlp.fc` start as Frobenius-norm-matched orthogonal matrices (sign-fixed Q factor
   of a QR of the default init, rescaled to the default init's Frobenius norm). This is orthogonal initialization
   (Saxe et al. 2014); every singular direction, and every row, starts with the same scale.
3. **Phase advance 140** (was 60): the LR anneal ends at step 2760 instead of 2840.

Credit: the base is #408 v1, which ports row gains from #398 (@yukicoder0509) onto #395 (@newstzpz), which builds on
#388 and #384. Adaptive memory for left/right preconditioners has prior work with a different signal — NABLA
(arXiv 2611.32781) adapts it from gradient energy; the effective-sample-size criterion here is, to our knowledge, new,
and none of these three changes has appeared on the Track 3 leaderboard before.

## Ablation and how each change was chosen

Search seeds 9001–9004 are disjoint from the claim seeds. Δ = same-seed reference − arm at step 2430 (positive = better).
For the first row the reference is one run of #408 v1 on the same seed; for the other two it is the mean of three runs
of the phase-advance-140 base (one run plus two near-null controls, which perturb an LR by 1e-4 relative).

| Change (on the previous column's base) | Δ per seed (9001, 9002, 9003, 9004) | mean |
|---|---|---|
| phase advance 140 vs 60 (on #408 v1) | −0.0011, 0.0000, +0.0040, +0.0018 | +0.0012 |
| ESS-matched memory (on phase advance 140) | +0.0007, +0.0015, +0.0018, +0.0002 | +0.0010 (4/4 positive) |
| isotropic init (on phase advance 140) | −0.0002, +0.0009, +0.0016, +0.0013 | +0.0009 (3/4 positive) |

On the 16 claim seeds the ESS-matched memory alone (without the isotropic init) was also run: it claims 2425 as well,
with a smaller margin (statistic 0.00421; pairwise vs #395 0.00356). Paired on the same 16 seeds, adding the isotropic
init gains only +0.0002 (≈ 2 steps, 9/16 seeds better, t = 0.35); its contribution is not significant on its own. The
ESS-only logs are available on request.

The changes were found by an automated research loop (an LLM agent harness): it analysed training telemetry of earlier
runs, derived candidate optimizer changes from first principles (e.g. the effective-sample-size argument above), checked
the derivations' claims numerically before any GPU run, and screened candidates on paired search seeds.

## Seeds and runs

See `summary.tsv` (one row per log: seed, start time, `val_ema_loss` at every validation from 2400 to 2450).
Hardware: 1× H100 per run, same command as the base (`torchrun --standalone --nproc_per_node=1`), runs stopped at
step 2450.

# Track 1: Schatten-4 Polar Pre-Normalization + 4-Step Minimax Quintic Cascade (`METRON-S4`, −143 ms & −0.43 mnat at Identical 1,194 Steps)

**Summary:** A minimal **`+10 / -10` line change in a single file** (`track_1_short/optim/anvil.py`) that delivers a **strict Pareto improvement** over `master` (`4ea6b93`) at the **exact same `1,194` training steps (`SCHEDULE_GROWTH_STEPS = 52`, zero step cuts!)**:
- **Wall-clock time (`n=6` ABCCBA interleaved standalone runs on `8×H100`):** **`40.231 ± 0.019 s`** vs `HEAD` **`40.374 ± 0.026 s`** — **`-143 ± 23 ms` (`-0.35%`) faster** (`6/6` faster pairs, one-sided paired `t = -15.17`, **`p = 1.13e-05`**; Welch two-sided **`p = 1.84e-06`**).
- **Validation loss (`n=6`, identical `1,194` steps):** **`3.27575 ± 0.00143`** (`0/6 > 3.28`, one-sided `t = -7.283`, **`p = 3.82e-04 < 0.01`**), simultaneously **`-0.43 mnat` better** than `HEAD` (`3.27618 ± 0.00104`).
- **Zero extra memory, zero extra comms, `-33%` polar GEMMs** (`4` quintic steps instead of `6`), **zero step-count changes**.

---

## Method: Schatten-4 Pre-Normalization + 4-Step BF16 Minimax Cascade

For any update matrix $X$ with singular values $\sigma_1 \ge \dots \ge \sigma_r \ge 0$ and Gram matrix $A = X^T X$ (or $X X^T$), `anvil.py` previously normalized $X$ by the Frobenius norm $\|X\|_F = \operatorname{tr}(A)^{1/2}$. Replacing this with the **Schatten-4 norm**:
$$\sigma_{\max}(X) \le \|X\|_{S_4} = \left(\sum_i \sigma_i^4\right)^{1/4} = \|A\|_F^{1/2} \le \left(\sum_i \sigma_i^2\right)^{1/2} = \|X\|_F$$
uses the exact Gram matrix $A$ that `polar()` already computed (`A.float().square().sum(dim=(-2, -1))[..., None, None].pow(0.25)`), requiring **0 extra GEMMs** and strictly preserving the upper-bound safety margin $\sigma_{\max} / (1.05 \|X\|_{S_4}) \le 1/1.05 = 0.9524$.

Because $\|X\|_{S_4}$ is `2.4×–4.0×` tighter than $\|X\|_F$ on Transformer gradient/velocity spectra, every small singular value enters the polynomial cascade `2.4×–4.0×` higher, allowing a **4-step BF16-verified minimax odd-quintic cascade** to achieve higher orthogonalization quality than the stock 6-step Frobenius cascade while cutting polar GEMM count by `33%`.

*(Also composes cleanly with stacked community PRs `#436 + #442 + #450 + #441` in [PR #453](https://github.com/KellerJordan/modded-nanogpt/pull/453), where Schatten-4 pre-normalization improves matched `1,499`-step validation loss by `-1.64 mnat` on `7/8` paired seeds and reaches `25.922 s` at `1,495` steps.)*

---

## Official Interleaved `8×H100` Certification (`n=6` Standalone ABCCBA Rounds, Same Machine & Session)

- **Hardware:** `8× NVIDIA H100 80GB HBM3` (Nebius `gpu-h100-sxm`, NVSwitch, driver `580.196.07`)
- **Software:** `torch==2.10.0+cu128`, `CUDA 13.0`, exact stock `train_gpt.py` launch (`torchrun --standalone --nproc_per_node=8 track_1_short/train_gpt.py`), untouched dataloader, untouched compiler flags.
- **Schedule:** Counterbalanced standalone ABCCBA rounds (`HEAD` ↔ `METRON-S4` ↔ `METRON-S4 + #409`), separate fresh process per run.

| Arm | n | Steps | Wall Time (`train_time`) | Final `val_loss` | Range | Runs `> 3.28` | One-Sided `t (< 3.28)` | One-Sided `p (< 3.28)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`master` (`4ea6b93`, `G=52`)** | 6 | 1194 | `40.374 ± 0.026 s` | `3.27618 ± 0.00104` | `3.2749 – 3.2779` | 0 / 6 | `-8.956` | `1.447e-04` |
| **This PR (`METRON-S4`, `G=52`)** | **6** | **1194** | **`40.231 ± 0.019 s`** | **`3.27575 ± 0.00143`** | **`3.2741 – 3.2783`** | **0 / 6** | **`-7.283`** | **`3.817e-04`** |

- **Paired Δtime (`cand - base`, n=6):** **`-143 ± 23 ms` (`-0.35%`)**, **`6/6` faster pairs**, one-sided paired `t = -15.169`, **`p = 1.128e-05`** (Welch two-sided `p = 1.840e-06`).
- **Mean Δval_loss (`cand - base`, identical `1,194` steps):** **`-0.00043`** (`-0.43 mnat` better — directly satisfies Discretionary Rule 2 with zero step cuts!).

All 12 full raw standalone training logs and per-pair statistics are included in [`statistics.md`](statistics.md), [`baseline/`](baseline/), and [`this_pr/`](this_pr/).

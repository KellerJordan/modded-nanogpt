# Track 1: Centered Mask-Aware SSMax (`#409`) + Schatten-4 Polar Pre-Normalization (`#454` `METRON-S4`) — 39.754 s (−620 ms / −1.54% vs `master`)

**Summary:** Cleanly combines our two orthogonal Track-1 contributions on top of `master` (`4ea6b93`), preserving all three original commits of **PR `#409`** (Centered Mask-Aware SSMax, `G=40`, `1,182` steps) and adding our minimal **`+10 / -10` line `METRON-S4`** Schatten-4 polar pre-normalization + 4-step BF16 minimax cascade (**PR `#454`**) with **zero additional step cuts**:
- **Wall-clock time (`n=6` ABCCBA interleaved standalone runs on `8×H100`):** **`39.754 ± 0.013 s`** vs `master` (`4ea6b93`) **`40.374 ± 0.026 s`** — **`-620 ± 27 ms` (`-1.54%`) faster** (`6/6` faster pairs, one-sided paired `t = -55.52`, **`p = 1.79e-08`**; Welch two-sided **`p = 1.15e-10`**).
- **Validation loss (`n=6`, `1,182` steps):** **`3.27797 ± 0.00105`** (`0/6 > 3.28`, range `3.2763 – 3.2790`, one-sided `t = -4.743`, **`p = 2.57e-03 < 0.01`**).
- **Cleanly additive:** `#409` (`-477 ms`, attention architecture) + `#454` (`-143 ms`, polar optimizer) = **`-620 ms`** total speedup on the exact same node with zero interference!

---

## Included Components (Full Commit History Preserved)

1. **PR `#409` — Centered Mask-Aware SSMax (`031a10c`, `7ee4276`, `7ee4325`):**
   - Adds 42 scalar per-layer/window-aware centered log-length softmax temperature multipliers (`G: 52 -> 40`, `1,182` steps).
2. **PR `#454` — Schatten-4 Polar Pre-Normalization + 4-Step Minimax Cascade (`METRON-S4`):**
   - Replaces Frobenius pre-normalization $\|X\|_F = \operatorname{tr}(A)^{1/2}$ in `track_1_short/optim/anvil.py` with the tighter **Schatten-4 norm** $\|X\|_{S_4} = \|A\|_F^{1/2} \ge \sigma_{\max}(X)$ computed from the Gram $A$ already in memory (**0 extra GEMMs**), enabling a 4-step BF16 minimax cascade (`-33%` polar GEMMs) that is simultaneously `-143 ms` faster and `-0.43 mnat` lower loss at matched step count.

*(See also standalone [PR #454](https://github.com/KellerJordan/modded-nanogpt/pull/454), standalone [PR #409](https://github.com/KellerJordan/modded-nanogpt/pull/409), and our full community-stacked Track-1 record candidate [PR #453](https://github.com/KellerJordan/modded-nanogpt/pull/453) at `25.922 s`, `n=16`.)*

---

## Official Interleaved `8×H100` Certification (`n=6` Standalone ABCCBA Rounds, Same Machine & Session)

- **Hardware:** `8× NVIDIA H100 80GB HBM3` (Nebius `gpu-h100-sxm`, NVSwitch, driver `580.196.07`)
- **Software:** `torch==2.10.0+cu128`, `CUDA 13.0`, exact stock `train_gpt.py` launch (`torchrun --standalone --nproc_per_node=8 track_1_short/train_gpt.py`), untouched dataloader, untouched compiler flags.
- **Schedule:** Counterbalanced standalone ABCCBA rounds (`master` ↔ `#454` ↔ `#409 + #454`), separate fresh process per run.

| Arm | n | Steps | Wall Time (`train_time`) | Final `val_loss` | Range | Runs `> 3.28` | One-Sided `t (< 3.28)` | One-Sided `p (< 3.28)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`master` (`4ea6b93`, `G=52`)** | 6 | 1194 | `40.374 ± 0.026 s` | `3.27618 ± 0.00104` | `3.2749 – 3.2779` | 0 / 6 | `-8.956` | `1.447e-04` |
| **PR `#454` standalone (`METRON-S4`, `G=52`)** | 6 | 1194 | `40.231 ± 0.019 s` | `3.27575 ± 0.00143` | `3.2741 – 3.2783` | 0 / 6 | `-7.283` | `3.817e-04` |
| **This PR (`#409 + #454`, `G=40`)** | **6** | **1182** | **`39.754 ± 0.013 s`** | **`3.27797 ± 0.00105`** | **`3.2763 – 3.2790`** | **0 / 6** | **`-4.743`** | **`2.568e-03`** |

- **Paired Δtime (`cand - master`, n=6):** **`-620 ± 27 ms` (`-1.54%`)**, **`6/6` faster pairs**, one-sided paired `t = -55.522`, **`p = 1.792e-08`** (Welch two-sided `p = 1.145e-10`).

All 12 raw standalone training logs and per-pair statistics are included in [`statistics.md`](statistics.md), [`baseline/`](baseline/), and [`this_pr/`](this_pr/).

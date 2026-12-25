# NanoGPT Speedrun Track 1 Record Candidate: Stacked Community PRs (`#436 + #442 + #450 + #441`) + Schatten-4 Polar Pre-Normalization (`METRON-S4`, 1,495 steps — 25.922 s, n=16)

**Summary:** Stacks the reigning open Track-1 record chain (**PR `#436`**, which already incorporates `#393…#409 [FeSens Centered Mask-Aware SSMax]…#414…#416…#421…#422…#423…#430…#433…#435…#436`) together with three clean exact-speedup open PRs (**PR `#442`**, **PR `#450`**, **PR `#441`** — cherry-picked preserving **100% original git authorship**), and adds **Schatten-4 Polar Pre-Normalization (`METRON-S4`)** (`+4 / -4` lines in `track_1_short/perf/kernels/anvil_opt.py`).

Replacing the Frobenius pre-normalization (`tr(A)^{1/2} = ||X||_F`) in `gram_norm` / `gram_norm_dup` with the **Schatten-4 norm** (`||A||_F^{1/2} = ||X||_{S_4} >= sigma_max(X)`, computed from the Gram `A` already in memory with **0 extra GEMMs**) tightens the 3-step `THREE_MAPS` input spectrum by `2.4×–4.0×` (`-23%` to `-38%` polar RMSE in BF16). On matched `1,499`-step seeds (`650–657`), this improves validation loss by **`-1.64 mnat` (`7/8` paired seeds)**, allowing us to trim 4 growth steps (`SCHEDULE_GROWTH_STEPS: 24 -> 20`, `1,495` total steps, preserving exact mod-4 n-gram/Adam boundary parity).

In a counterbalanced `16 vs 16` ABBA paired-seed benchmark on `8× NVIDIA H100 80GB HBM3` (seeds `650–665`, exact `PR #436` `replay_trial` protocol):
- **Wall-clock time:** **`25.922 ± 0.030 s`** vs `PR #436`'s **`26.002 ± 0.029 s`** — **`-79.25 ± 12.88 ms` faster (`16/16` faster pairs, one-sided paired `t = -24.61`, `p = 7.67e-14`; Welch `p = 1.88e-8`)**.
- **Validation loss:** **`3.27840 ± 0.00200`** (`4/16 > 3.28`, one-sided `t = -3.197`, **`p = 0.00300 < 0.01`**), simultaneously **`-0.34 mnat` lower** than same-node `PR #436` (`3.27874 ± 0.00236`, `6/16 > 3.28`) even with 4 fewer steps!

---

## Certification Pool (`16 vs 16` Counterbalanced ABBA, Seeds `650–665`, Same Machine, Same Session)

- **Hardware:** `8× NVIDIA H100 80GB HBM3` (Nebius `gpu-h100-sxm`, NVSwitch, driver `580.196.07`)
- **Pinned Stack:** `torch==2.10.0+cu128`, `CUDA 13.0`, `kernels==0.16.1`, `huggingface-hub==1.29.0`, `quack-kernels==0.6.5`, `nvidia-cutlass-dsl==4.8.0`, `polar-switch@6f382f1e`, FA3 `devenpzak/flash-attn3-12864@64c1e6d`
- **Schedule:** Exact ABBA counterbalancing (`base 650–657` → `cand 650–657` → `cand 658–665` → `base 658–665`), matching `PR #436`'s `replay_trial.py` protocol verbatim.

| Arm | n | Steps | Wall Time (`train_time`) | Final `val_loss` | Range | Runs `> 3.28` | One-Sided `t (< 3.28)` | One-Sided `p (< 3.28)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`PR #436` (baseline, ABBA interleaved)** | 16 | 1499 | `26.002 ± 0.029 s` | `3.27874 ± 0.00236` | `3.2750 – 3.2822` | 6 / 16 | `-2.143` | `2.446e-02` |
| **This PR (`#436+#442+#450+#441+METRON-S4`, `G=20`)** | **16** | **1495** | **`25.922 ± 0.030 s`** | **`3.27840 ± 0.00200`** | **`3.2741 – 3.2816`** | **4 / 16** | **`-3.197`** | **`3.003e-03`** |

- **Paired Δtime (`cand - base`, n=16):** **`-79.25 ± 12.88 ms` (`-0.30%`)**, **`16/16` faster pairs**, one-sided paired `t = -24.609`, **`p = 7.672e-14`** (Welch two-sided `p = 1.876e-08`).
- **Matched-step `1,499`-step ablation (seeds `650–657`, `n=8`):** At identical `1,499` steps, `METRON-S4` lowered `val_loss` from `3.27979 ± 0.00274` (`5/8 > 3.28`) to **`3.27815 ± 0.00237`** (`2/8 > 3.28`, **`-1.64 mnat`**, `7/8` paired seeds lower), directly proving Discretionary Rule 2 (not a simple step-count decrease).

Full per-seed paired results live in [`statistics.md`](statistics.md) and [`pairs.csv`](pairs.csv), with all 32 per-seed JSONs and 4 block console logs in [`baseline/`](baseline/) and [`this_pr/`](this_pr/).

---

## Method: Schatten-4 Polar Pre-Normalization (`METRON-S4`)

For any matrix $X$ with singular values $\sigma_1 \ge \dots \ge \sigma_r \ge 0$ and Gram matrix $A = X^T X$ (or $X X^T$), the Schatten-4 norm satisfies the exact spectral inequality:
$$\sigma_{\max}(X) \le \|X\|_{S_4} = \left(\sum_i \sigma_i^4\right)^{1/4} = \|A\|_F^{1/2} \le \left(\sum_i \sigma_i^2\right)^{1/2} = \|X\|_F.$$

Because `anvil_opt.polar()` already computes the unnormalized Gram $A$ before calling `gram_norm(X, A, margin)`, replacing `A.diagonal().sum().sqrt()` with `A.float().square().sum(dim=(-2, -1)).pow(0.25)` requires **zero extra GEMMs**, **zero extra memory**, and **zero extra communication**, while strictly preserving the safety ceiling $\sigma_{\max} / (1.05 \|X\|_{S_4}) \le 1 / 1.05 = 0.9524$ and lifting small singular values by `2.4×–4.0×` entering `THREE_MAPS`.

---

## Authorship & Attribution (All Upstream Commits Preserved)

This PR intentionally preserves the full commit history and original git authorship of every stacked open community PR:
- **PR `#436`** (`@Recqvq` — skip cold n-gram Adam decay replay) and its full open Track-1 lineage including **PR `#435`** (`@maximilian-kornstein`), **PR `#433`** (`@yigitkucuk`), **PR `#430`** (`@kimmichtank`), **PR `#423`**, **PR `#422`**, **PR `#421`**, **PR `#416`**, **PR `#414`**, and **PR `#409`** (`@FeSens` — Centered Mask-Aware SSMax).
- **PR `#442`** (`@PUYU1002` — avoid widening int32 row IDs during Track 1 training pulls, commit `80e29b0`).
- **PR `#450`** (`@SchumiDing` — avoid materializing engram peer row IDs, commit `9cfb1b9`).
- **PR `#441`** (`@PUYU1002` — pack adjacent documents in contiguous spans, commit `a05f504`).
- **This work (`@FeSens`)**: Schatten-4 polar pre-normalization (`METRON-S4`) + `SCHEDULE_GROWTH_STEPS: 24 -> 20` (`1,495` steps) + `16×16` ABBA certification on `8×H100`.

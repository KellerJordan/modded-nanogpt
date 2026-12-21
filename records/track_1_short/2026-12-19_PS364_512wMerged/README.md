# Track 1: `PS3_64` on `moe_bank` + generalized PR #422 kernels on PR #430

Combines the two independent Track 1 open PRs stacked on **#416** — **#430** (`512`-wide model + `vo_bank` momentum spectral filter, `27.604 s`) and **#422** (pure H100 kernels, generalized here from `768`-wide to `512`-wide) — adds **512-wide kernel optimizations** (`flat_vjp` `H=4`, `mlp_g3` forward ping-pong `QN=8`, `selected_lt` `512/256` `o_proj`/`split`/`sampled_head`/`17 long_cfg wgrad`, `512`-wide Gram tiles), and switches **`moe_bank`** orthogonalization from the 3-map cascade to two-pass **`PS3_64` (`[6, 4]`, `margin=1.0`, native CuTeDSL `quack-kernels==0.6.5`)**.

## Summary (same 8×H100 node, local NVMe `FineWeb10B`, 1,523 steps / 421,003,264 tokens)

| Arm | Runs | `train_time` (incl. final val) | `val_loss` | `≤ 3.28` |
| --- | ---: | ---: | ---: | ---: |
| **Candidate (`PS3_64` `moe_bank` + merged 512w kernels)** | **16** (`500..515`) | **`26,967.9 ± 23.1 ms`** (median `26,969.5 ms`) | **`3.2761235 ± 0.0019933`** | 15/16 (`p = 6.07 × 10⁻⁷`) |
| Unmodified **PR #430** (`a332fe7`) | 1 (`seed=500`) | `27,916 ms` (`27,768 ms` excl. val) | `3.2750840` | 1/1 |

- **Rule 1 (mean `val_loss ≤ 3.28`, one-sided `p < 0.01`, all runs count):** `t = -7.7789`, **`p = 6.07 × 10⁻⁷`** (seed `511` = `3.2803333` is included).
- **Rule 2:** Full **1,523 steps** (`421,003,264` tokens), identical to PR #430 (no step cut).
- **Rule 3:** Zero extra `torch._inductor.config` or `torch.compile` flags.
- **Rule 4 (same-node delta vs unmodified PR #430):** **`-948.1 ms` (`-3.40%`)** mean (`-946.5 ms` median). On paired `seed=500`: `27,916 → 26,945 ms` (**`-971 ms`**), `val_loss` `3.2750840 → 3.2746363` (**`-0.0004478` nats lower**). Scaled proportionally to PR #430's published `27.604 s` node: **`26.667 s`** (`-0.937 s` vs #430, `-1.17 s` vs #422, `-2.41 s` vs #416).

## Main Changes vs PR #430

- **Merged PR #422 into PR #430 & generalized `768`/`2816`/`6`-head constants to `512`-wide:** `strided_bank.py`, `mix_op.py` (added `None`-lane filter), `signscatter.py`, `ngram_embed.py`, `ngram_table.py`, `attention.py`, `moe_mlp.py`. Fixed `mlp_g3.py` `AUX_AT` deadlock on `K=512` (`KT=8 < 9`) and enabled `(512, 2048)` backward ping-pong (`qn=8`, `128/132` SMs).
- **`PS3_64` on `moe_bank` (`ozl_polar.py`, `anvil.py`, `moe.py`):** native CuTeDSL (`quack-kernels==0.6.5`) two-pass `[6, 4]` polar iteration at `margin=1.0` (coefficients from `zhehangdu/polar-switch`). `ozl_polar.py` also includes optional `Polar-Ozaki-Lite` modes (`S=65536`, fused-Y, `BF16 G0_l`).
- **`flat_vjp.py` + `attention.py`:** unlocked `H=4` (`dv=64, 128`, `err ≤ 0.005` vs FA3) on winning `(M, dv)` shapes (up to `3.60×` faster forward at `M=16384, dv=64`).
- **`mlp_g3.py` forward ping-pong:** `qn = max(1, min(_G3_NUM_SMS[0] // nblk, M // BM))` (`128/132` SMs instead of `96/132` on `N=2048`, byte-exact).
- **`selected_lt.py` + `sampled_head.py`:** added 24 `fast=1` IDs (`512`-wide `lm_head`/`qkv`/`mlp`), 10 `sampled_head` IDs (up to `-323.7 μs` on `(40960, 24576, 512)`), 13 `512/256` `o_proj` `projection_choices`, 5 generalized `_split_choices`, wired `selected_mm` into `sampled_head.py`, and added 17 `long_cfg` `wgrad` `fast=0` wins (incl. `out=bank_grad` when `swap=0`, verified `err = 0.00000` on `1×H100` and `≤ 5.8e-5` on `8×H100`).
- **`anvil_opt.py`:** 4 tuned `512`-wide Gram tiles (`(128,128,64,8,4)` / `(128,128,64,4,4)`).
- **`train_gpt.py`:** optional per-trial `"seed"` key inside `SCREEN_SETTINGS` for single-process `n=16` runs.

## Notes & Transparency

- All 16 candidate seeds (`500..515`) ran inside one compiled process with fresh per-seed parameter and `ngram_sign_pool` initialization (`GPT(..., device=env.device)` for `Yarn` Triton init), zeroed `ngram_table`, zeroed optimizer states, re-bootstrapped FP8 scales, and verified unchanged CUDA-graph addresses. Fresh-process bare-metal H100 verification is welcome.
- Same-node unmodified PR #430 baseline is `n=1` (`seed=500`); timing SD on the candidate was `23.1 ms`, so `-948.1 ms` is `~41σ`.
- `selected_lt.py` cuBLASLt heuristic IDs are CUDA-12/H100 indices; every shape is self-checked during warmup and automatically falls back to PyTorch if it does not match.

## Reproduce & Verify

```sh
pip install -r requirements.txt
pip install torch==2.10 --index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.0
git clone --depth 1 https://github.com/zhehangdu/polar-switch.git /tmp/polar-switch && pip install --no-deps -e /tmp/polar-switch
python data/cached_fineweb10B.py 8
TRAIN_SEED=500 DATA_PATH=. sh run.sh

# Verify archived logs and statistics (stdlib only):
python records/track_1_short/2026-12-19_PS364_512wMerged/verify.py
```

Credits: builds directly on **PR #430**, **PR #422**, **PR #416**, `devenpzak/flash-attn3-12864`, `quack-kernels`, and `zhehangdu/polar-switch`.

# Track 2 · 742.19 s (−22.63 s / −2.96% paired 4v4; −22.43 s / −2.93% overall 8v4 vs PR #463) via Heterogeneous Temporal Heads (`2F/2R/4N`) + Narrow `64d` Middle Attention

Stacked cleanly on top of open Track 2 contender [PR #463](https://github.com/KellerJordan/modded-nanogpt/pull/463) (`LLyyyyl/modded-nanogpt@8a320e6ae2d55c5d6e8f28c63cdf58d4ceaa5085`) with **only 2 modified files** ([training.diff](training.diff): `train_gpt_medium.py` and `shifted_rope.py`; `shape_aware_fp8_mlp.py`, `selective_fp8_mlp.py`, and `triton_kernels.py` are byte-identical to PR #463).

## Headline Confirmation Results (Single 8× NVIDIA H100 80GB HBM3 SXM5 Node)

Pre-registered, fixed-N, thermal-interleaved 12-run confirmation on virgin seeds `2101..2108` (`4` alternating AB/BA matched pairs on `2101..2104` + `4` additional fresh trial seeds `2105..2108`):

| Arm | Runs | Steps | Training time, mean ± SD | Step time | Final `val_loss`, mean ± SD | One-sided `p` vs `2.92` | Peak alloc GiB | Non-emb params (`ws=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base · unmodified PR #463 | 4 | 4,150 | 764.625 ± 0.482 s | 184.25 ms | 2.918756 ± 0.000401 | 0.004218 | 49.624 | 201,463,240 |
| **Trial · Narrow `64d` + `2F/2R/4N`** | **8** | **4,250** | **742.191 ± 0.418 s** | **174.63 ms (-5.22%)** | **2.918425 ± 0.000990** | **`0.001398`** | **46.922 (`-2.702`)** | **188,880,328 (`-6.25%`)** |

- **Primary Track 2 target (`val_loss < 2.9200` on exact `10,485,760` FineWeb validation tokens):** **`7/8`** trial runs `< 2.9200`, mean **`2.918425 ± 0.000990`**, one-sided `t = -4.5005` (`df = 7`), **`p = 0.001398 < 0.01`** (all 8 pre-registered seeds included, including `s2107_trial = 2.920037`).
- **Matched paired speedup (`n = 4` alternating AB/BA pairs `2101..2104`):** **`-22.633 ± 0.882 s`** (**`-2.960%`**), 95% CI **`[-24.036, -21.230] s`** (`p = 1.62784e-05`). Across all runs (`n=8` trial vs `n=4` base), the unpaired mean delta is **`-22.433 s`** (**`-2.934%`**).
- **Loss comparison vs PR #463 Base:** Unpaired Welch `Δloss` (`trial - base`, preferred because `attn_bank` partitioning shifts downstream init RNG draws) = `-0.000331` (`df = 9.87`, `p = 0.4313`); matched-pair `Δloss` (`2101..2104`) = `-0.000839 ± 0.000669` (`p = 0.0873`). Observed mean validation loss is nearly identical to unmodified PR #463 (note: a nonsignificant difference does not prove formal loss equivalence).
- **Independent prior validation on PR #457:** The same architectural change was independently confirmed on an earlier 8× H100 SXM5 node against PR #457 (`n=6` trial vs `n=3` base, `p = 0.001598`, `-26.182 ± 0.177 s` / `-3.214%`, `-2.702 GiB` / `-2.90 GB` peak allocated VRAM).

### Matched Alternating AB/BA Pairs (`pairs.csv`)

| Seed | Order | Base Time | Trial Time | Time Saved | Base `val_loss` | Trial `val_loss` | `Δloss` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2101 | AB | 764.418 s | 741.772 s | **-22.646 s (-2.96%)** | 2.918931 | 2.918056 | -0.000875 |
| 2102 | BA | 764.546 s | 741.950 s | **-22.596 s (-2.96%)** | 2.918179 | 2.918272 | +0.000093 |
| 2103 | AB | 765.318 s | 741.594 s | **-23.724 s (-3.10%)** | 2.919096 | 2.917615 | -0.001481 |
| 2104 | BA | 764.217 s | 742.652 s | **-21.565 s (-2.82%)** | 2.918818 | 2.917726 | -0.001092 |

### Complete 12-Run Execution Table (`results.csv`)

| # | Run | Arm | Seed | Pair Tag | Steps | Final `val_loss` | Train Time | Step Avg | Peak GiB | Raw Log |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `s2101_base` | base | 2101 | pair1_AB | 4150 | 2.918931 | 764.418 s | 184.20 ms | 49.624 | [log](logs/s2101_base__2eb8da36-5d8a-4b49-9117-241030fb2883.txt) |
| 2 | `s2101_trial` | trial | 2101 | pair1_AB | 4250 | 2.918056 | 741.772 s | 174.53 ms | 46.922 | [log](logs/s2101_trial__e0f90b6a-24ef-4885-a4f2-e792399c060c.txt) |
| 3 | `s2102_trial` | trial | 2102 | pair2_BA | 4250 | 2.918272 | 741.950 s | 174.58 ms | 46.922 | [log](logs/s2102_trial__19fd4bad-7232-4fe2-86d0-ad11d08d09aa.txt) |
| 4 | `s2102_base` | base | 2102 | pair2_BA | 4150 | 2.918179 | 764.546 s | 184.23 ms | 49.624 | [log](logs/s2102_base__b8f94065-348f-4a87-b03f-739daeb7ed6c.txt) |
| 5 | `s2105_trial` | trial | 2105 | extra_trial | 4250 | 2.918406 | 742.041 s | 174.60 ms | 46.922 | [log](logs/s2105_trial__3de2efb8-6a63-46ba-b360-f76569267c3f.txt) |
| 6 | `s2103_base` | base | 2103 | pair3_AB | 4150 | 2.919096 | 765.318 s | 184.41 ms | 49.624 | [log](logs/s2103_base__986a3259-2f8a-40b7-9769-4ef960e4a259.txt) |
| 7 | `s2103_trial` | trial | 2103 | pair3_AB | 4250 | 2.917615 | 741.594 s | 174.49 ms | 46.922 | [log](logs/s2103_trial__6abb4b6b-a930-480a-92fb-d10dfe744e9e.txt) |
| 8 | `s2106_trial` | trial | 2106 | extra_trial | 4250 | 2.917447 | 742.303 s | 174.66 ms | 46.922 | [log](logs/s2106_trial__65022ee8-c9c7-46cf-8ca2-479af0781b5d.txt) |
| 9 | `s2104_trial` | trial | 2104 | pair4_BA | 4250 | 2.917726 | 742.652 s | 174.74 ms | 46.922 | [log](logs/s2104_trial__7daa4154-82c6-4c1b-a5f9-26c05136e396.txt) |
| 10 | `s2104_base` | base | 2104 | pair4_BA | 4150 | 2.918818 | 764.217 s | 184.15 ms | 49.624 | [log](logs/s2104_base__aade67a2-1abc-43eb-a14f-f637514f631c.txt) |
| 11 | `s2107_trial` | trial | 2107 | extra_trial | 4250 | 2.920037 | 742.481 s | 174.70 ms | 46.922 | [log](logs/s2107_trial__49bf9517-73f4-4edd-a6d6-dbd859666e47.txt) |
| 12 | `s2108_trial` | trial | 2108 | extra_trial | 4250 | 2.919839 | 742.738 s | 174.76 ms | 46.922 | [log](logs/s2108_trial__b35fa659-480d-4da7-a842-f88e909da65d.txt) |

## What Changed Architecturally

1. **Heterogeneous Temporal Retrieval Heads (`2F / 2R / 4N`) on Long-Window Layers (`L0, L4, L11, L15`):**
   - Replaces uniform 8-head forward key-offset (`PR #169` / `PR #335`) with specialized retrieval roles inside each 8-head long-window attention block:
     - **2 Forward-Induction heads (`0..1`):** Stationary NoPE key dims shifted forward by 1 (`K[t-1]`, `V[t]`) in `shifted_rope.py` (`K_SHIFT_HEADS=2`).
     - **2 Causal Reverse-Association heads (`2..3`):** Unshifted keys (`K[t]`) paired with 1-token past-shifted complete values (`(V + v_mudd + ve_gate * VE)[t-1]`, with `t=0` duplicating `t=0`).
     - **4 Normal unshifted heads (`4..7`):** Ordinary content retrieval (`K[t], V[t]`).
2. **Bandwidth-Narrowed Middle Attention (`head_dim = 64` on Non-VE Short-Window Layers `L5..L10`):**
   - Halves Q/K/V/O head width (`128 → 64`) across the 6 non-VE short-window middle layers, eliminating `12.58M` non-embedding parameters (`-6.25%`) and `~2.70 GiB` peak VRAM.
   - Compensates QK-norm logit scale via `attn_scale *= sqrt(128 / 64)` (`1.4142×`) so softmax sharpness matches the `128d` layers, uses native Hopper FA3 `head_dim=64` (already supported by pinned `devenpzak/flash-attn3-12864`), `BLOCK=32` tiling in `shifted_rope.py`, contiguous zero-transpose `y @ o_weight_t`, and 8-way sharded `attn_bank_narrow` (`24/8 = 3` matrices/GPU) scheduled ahead of `mlp_bank` in `scatter_order`/`work_order`.
   - Paired with `+100` training updates (`4,150 → 4,250`, `+2.41%` steps) that are offset by `-5.22%` faster step times for net **`-2.96%` (`-22.63 s`)** wall-clock savings.

## Isolated Hopper Kernel Roofline (Same Physical H100 SXM5, Post-Run-12)

Measured strictly after Run 12 on GPU 0 (`T=65,536`, pinned `devenpzak/flash-attn3-12864`, [checks/kernel_roofline_h100.json](checks/kernel_roofline_h100.json)):

| FA3 Varlen Fwd+Bwd Window | `head_dim=128` | `head_dim=64` | Delta |
|---|---:|---:|---:|
| `ws=384` | 1.393 ms | 1.015 ms | **-27.12%** |
| `ws=640` | 1.456 ms | 1.062 ms | **-27.07%** |
| `ws=896` | 1.465 ms | 1.055 ms | **-27.97%** |
| `ws=1408` | 1.464 ms | 1.056 ms | **-27.84%** |
| `ws=3456` | 1.468 ms | 1.056 ms | **-28.03%** |

- **Fused `HeadTransform` (fwd+bwd):** `D=128, ksh=8`: 0.563 ms · `D=128, ksh=2`: 0.564 ms · `D=128, ksh=0`: 0.563 ms · `D=64, ksh=0`: 0.287 ms
- **QKV projection (fwd+bwd):** `wide_3072_fp8`: 1.457 ms · `narrow_1536_fp8`: 0.843 ms · `narrow_1536_bf16`: 0.851 ms
- **Eager `2R` V-shift (fwd+bwd, prior to `torch.compile` fusion):** `1.085 ms`/layer (`4.338 ms` across 4 layers)

## Hardware & Thermal Stability Verification

- **Idle pre/post-run GPU telemetry (`192` snapshots across all 12 runs, no active mid-run polling; [telemetry/per_run_gpu_telemetry.csv](telemetry/per_run_gpu_telemetry.csv)):** idle pre/post temperature range `26–55 °C`, `nvidia-smi` volatile uncorrectable ECC errors = `0`, correctable ECC errors = `0`. (Note: host Ubuntu 22.04 enforces `kernel.dmesg_restrict=1`, so non-root `dmesg` was unreadable and is not cited for XID verification; full 8×8 `NV18` topology is verified in [environment.txt](environment.txt), though the raw `lscpu`/`nvlink` dumps in `environment.txt` were head-truncated.)
- **Thermal-equilibrium drift transparency:** Across the 3h49m session, trial runtime drifted uniformly by `+0.966 s` (`+0.13%`, from `741.772 s` in Run 2 to `742.738 s` in Run 12) with zero step-time outlier spikes. Because the 4 extra trial runs (`2105..2108`) executed later in the session (averaging `742.391 s` vs `741.992 s` on paired trials), this drift slightly penalizes the overall unpaired speedup (`-22.433 s`) relative to the AB/BA matched-pair speedup (`-22.633 s`).

## Disclosures, Attribution & Engineering Notes

- **Causality vs packed document boundaries:** Both `k_shift` and `v_shift` are strictly causal (`0.000000` future-token leakage verified through real FA3 in [checks/preflight_8xh100.txt](checks/preflight_8xh100.txt)). Following upstream `k_shift` (`PR #335`), `smear_gate`, and `bigram_embed`, the 1-token past shift operates on the flattened packed stream without resetting at `BOS_ID`.
- **Rejected prototype disclosed:** We also prototyped a custom Triton `HeadTransformVE` kernel fusing `V + VE + 2R shift` + `dV` packing; fixed-window iso-H100 benchmarking showed it regressed runtime (`+0.3%` to `+0.9%`) and VRAM (`+0.67 GB`) relative to `torch.compile`'s native fusion of the simple Python `2R` shift, so it was discarded and is absent from the submitted code.
- **Step-0 initial loss & RNG coupling:** Both arms have identical mean step-0 `initial_val_loss` (`10.831769` base, range `10.8302–10.8337`; `10.831769` trial, range `10.8306–10.8336`). Because partitioning `attn_bank` into `(10, 4096, 1024)` + `attn_bank_narrow (6, 4, 512, 1024)` alters the RNG draw count prior to `mlp_bank`/`lm_head`/`embed2` init, same-seed runs share identical data order and adjacent AB/BA hardware pairing rather than identical downstream init weights. Every run verified exact `warmup_reset_verified` (`17/36` base, `18/39` trial) before `t0`.
- **Warmup/compile overhead & `NorMuon` narrow-O note:** Outside the official `t0` training timer (per Track 2 rules), Trial adds `~+6.6 s` cached warmup+eval overhead (`~255 s` vs `~248 s`) and `~+6.9 s` cold compile overhead, still finishing `~16 s` faster end-to-end wall clock (`~997 s` vs `~1,013 s`). In `NorMuon`, `attn_bank_narrow.reshape = (24, 512, 1024)` uses `shape_mult = max(1, 512/1024)**0.5 = 1.0` and routes cleanly through the wide `XXT` branch (`(3, 512, 1024)` per rank).
- **Environment & pre-registered manifest disclosure:** Both Base and Trial ran inside the identical `nvidia/cuda:13.0.1-devel-ubuntu24.04` + apt Python `3.12.3` + `cuda-compat-13-0` container (required for Lambda host driver `570.148.08 < 580`; upstream PR #463's Dockerfile uses `nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04` + Python `3.12.7`). Pre-registered [plan.json](plan.json) (preserved untouched) contains a stale `"nvidia-cuda-runtime": "13.0.96"` string; actual installed packages (`nvidia-cuda-runtime-cu12==12.8.90` + Docker image `libcudart.so.13`) are recorded verbatim in [environment.txt](environment.txt).
- **Stopping rule:** Pre-registered fixed-N schedule (`plan.json`) with futility-only circuit breakers (never fired; never auto-extended).
- **Attribution & AI assistance:** Built directly atop [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) Track 2 Medium, incorporating [PR #463](https://github.com/KellerJordan/modded-nanogpt/pull/463) (`LLyyyyl`), [PR #460](https://github.com/KellerJordan/modded-nanogpt/pull/460) (`WIZIHZKD`), [PR #457](https://github.com/KellerJordan/modded-nanogpt/pull/457), and prior key-offset records (`PR #169`, `PR #335`). Architectural ideation, implementation, statistical verification, and experiment automation were conducted with AI-agent assistance (Antigravity / Gemini and ChatGPT).
- **Evidence & verification:** Run `python3 analyze.py` to perform bijective `SHA256SUMS` verification, verify `plan.json == results.csv == sessions.csv`, re-parse all 12 raw embedded-source `logs/*.txt` (including byte-exact embedded `train_gpt_medium.py` & `shifted_rope.py` on all 8 trial logs, `216/216` intervals, and `4/4` pairs), and recompute every statistic in [statistics.json](statistics.json).

## Files

- [training.diff](training.diff) · [train_gpt_medium.py](train_gpt_medium.py) · [shifted_rope.py](shifted_rope.py)
- [results.csv](results.csv) · [pairs.csv](pairs.csv) · [intervals.csv](intervals.csv) · [sessions.csv](sessions.csv) · [statistics.json](statistics.json) · [plan.json](plan.json)
- [analyze.py](analyze.py) · [reproduce.py](reproduce.py) · [environment.txt](environment.txt) · [SHA256SUMS](SHA256SUMS)
- [checks/](checks/) · [telemetry/](telemetry/) · [logs/](logs/)

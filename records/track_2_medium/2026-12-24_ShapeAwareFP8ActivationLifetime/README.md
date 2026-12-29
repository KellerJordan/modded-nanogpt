# Shape-aware FP8 and just-in-time MLP activations

The candidate saves **27.192 s (3.278%)** against matched PR #449, and **7.938 GiB (13.78%)** of peak allocated memory. Four fresh paired seeds were run on one 8×H100 80GB host.

Developed for the Convex and Nonlinear Optimization (凸优化与非线性优化)
course at **Shanghai Innovation Institute (SII, 上海创智学院)**.
Built on our [PR #449](https://github.com/KellerJordan/modded-nanogpt/pull/449)
(`759d97e`), which includes Recqvq's [PR #440](https://github.com/KellerJordan/modded-nanogpt/pull/440).
MUDD, key offsets, delayed windows, and earlier FP8 ideas belong to their
credited authors (#261, #335, #427, #440; FP8 #306, #342, #344).

The 184-line operator module chooses the Medium MLP/QKV precision boundary by
matrix shape, retains BF16 weight-gradient contractions, and reconstructs
the squared BF16 activation in the required backward/quantization kernel.
This removes its forward-to-backward lifetime without another activation
GEMM. All 16 layers remain active. See [implementation and development](DEVELOPMENT.md)
and [incremental training diff](incremental-from-449.patch).

## Independent confirmation

| Seed | PR449 seconds | Candidate seconds | PR449 loss | Candidate loss |
| --- | ---: | ---: | ---: | ---: |
| 861 | 829.472 | 802.166 | 2.91751885 | 2.91743016 |
| 862 | 829.303 | 802.764 | 2.91670990 | 2.91741729 |
| 863 | 829.269 | 801.851 | 2.91905284 | 2.91897750 |
| 864 | 829.673 | 802.166 | 2.91796732 | 2.91802526 |

Mean candidate/control training seconds: 802.2368 /
829.4293; mean loss:
2.91796255 / 2.91781223.
Mean loss delta: +0.00015032.
One-sided loss test against2.92: p=0.00575564843;
99% upper bound=2.91962824.
Paired95% CI for seconds saved: [26.487015, 27.897985].

The protocol/source/seeds861–864 were fixed before these outcomes. Odd seeds
run candidate first and even seeds control first; all eight runs are present.
Each run starts from random initialization, trains4,150 steps over
1,905,262,592 targets and validates10,485,760 targets. Data streams,
optimizer, schedules, and BF16 full-vocabulary evaluation match PR449.
Initial validation matches within every pair after warmup reset. No compiler
tuning flags were added. Timing follows the parent training timer and
excludes validation. Peak memory is the maximum PyTorch allocated memory
across all ranks during formal training plus validation; it excludes warmup
and is not NVML total process memory.

The precision changes are approximate and alter the training trajectory.
Conditional bitwise derivative checks do not imply full-model equivalence.
The raw evidence and [recomputed statistics](confirmation/confirmation/statistics.json)
are the basis for the result. These are matched Inspire-host measurements;
official record recognition and merge remain subject to maintainer review.

## Reproduction

Use one8×H100 host with native driver580+, Python3.10, PyTorch2.10.0+cu128,
Triton3.6, a CUDA13 runtime, kernels0.16.1 and huggingface-hub1.29.0.
The exact patched FA3 revision and binary hash are checked by reproduce.py;
no trained model or optimizer state is loaded. The platform used offline
copies of these public dependencies, and the public entry below was the
entry actually executed for every confirmation pair.

From this repository, download the original public GPT-2 tokenized shards:

```sh
python data/cached_fineweb10B.py 40
python records/track_2_medium/2026-12-24_ShapeAwareFP8ActivationLifetime/confirmation/verify_architecture.py --check
python records/track_2_medium/2026-12-24_ShapeAwareFP8ActivationLifetime/confirmation/run_confirmation.py --data-root data/fineweb10B --output /tmp/medium-confirmation-new --cache-root /tmp/medium-confirmation-cache --execute
```

Use fresh output/cache paths. Raw data are hash-checked before training.
If matching the R570 runtime amendment, extract the exact official NVIDIA
cuda-compat-13-0 package identified in confirmation/compat-package.json into
a user directory and prepend its usr/local/cuda-13.0/compat directory to
LD_LIBRARY_PATH. This does not install or replace the host driver. Keep
libcudart.so.13 available from the pinned nvidia-cuda-runtime13.0.96 package
or the CUDA13 runtime image. The pre-outcome amendment, six-case synthetic
runtime probe, effective driver receipt and eight-rank production checks are
included in the frozen evidence. Native driver580+ needs no compatibility
library. Do not change the training sources, seeds, or protocol.
For one pair use confirmation/reproduce.py with --seed861 (or862–864),
the same --data-root/--output/--cache-root arguments and --execute.
Without --execute, both entries only print a dry-run protocol.

Recompute all source/raw-log checks and statistics without a GPU:

```sh
python -m pip install scipy==1.16.3
python records/track_2_medium/2026-12-24_ShapeAwareFP8ActivationLifetime/confirmation/analyze_confirmation.py records/track_2_medium/2026-12-24_ShapeAwareFP8ActivationLifetime/confirmation/confirmation
```

The frozen confirmation contains every full raw log, runtime receipt,
production numerical check, dataset/source manifest, and exact executed
source. The complete development seed853 includes both rejected layer-drop
arms and is excluded from confirmation statistics. An earlier aborted
seed852 protocol mistake is disclosed in DEVELOPMENT.md; no result from it
supports this record. Codex assisted with implementation and analysis.

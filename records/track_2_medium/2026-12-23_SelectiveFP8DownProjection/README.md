# Selective FP8 Medium MLP down projection

On one Inspire node with 8 H100 80GB GPUs, four preselected paired seeds gave
**834.6345 s** mean candidate training time versus **848.2050 s** for the
matched PR #440 control: **13.5705 s (1.5999%) less training time**. All four
pairs improved. Mean candidate loss was **2.91725594**, versus **2.91683936**
for the control, an increase of **0.00041658**.

The candidate's one-sided mean-loss test against 2.92 gives **p=0.0016186623**;
the 99% upper confidence bound is **2.91869443**. The paired 95% confidence
interval for seconds saved is **[12.697507, 14.443493]**. These are measured
same-node comparisons; upstream review and validation remain pending.

## Implementation and lineage

The control is [PR #440](https://github.com/KellerJordan/modded-nanogpt/pull/440),
commit `54f33f63bcf466c06389392f5b4f083fa480dff9`. This branch is stacked on
that open contribution. Its MUDD, key-offset and delayed-window improvements
come from PRs #261, #335, #427 and #440. Earlier FP8 work in PRs #306, #342 and
#344 supplies the broader approach.

This contribution applies FP8 to the Medium MLP down projection's forward
and input-gradient GEMMs. The up projection and both weight-gradient GEMMs
remain BF16. It preserves the original BF16 ReLU-squared activation for the
down-projection weight-gradient contraction, fuses activation quantization,
and emits both FP8 weight layouts. Scales are computed from current inputs;
there is no learned or delayed scaling state. Validation uses the original
BF16 path. Full-model gradients and training trajectories are approximate.

## Fixed four-seed confirmation

Seeds 841–844 were fixed before this confirmation. Candidate ran first on odd
seeds, control first on even seeds. Both arms ran from scratch on the same
node, with identical input bytes, initialization, optimizer, schedules and
validation. Every run used 4,150 steps, 1,905,262,592 training targets and
10,485,760 validation targets. The upstream training timer excludes validation.
Model and optimizer state are restored after kernel warmup. No compiler tuning
flags were added. All eight complete runs and all four pairs are included.

| Seed | Control s | Candidate s | Control loss | Candidate loss | Seconds saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 841 | 847.972 | 834.660 | 2.91665649 | 2.91680551 | 13.312 |
| 842 | 848.281 | 834.396 | 2.91775560 | 2.91811848 | 13.885 |
| 843 | 847.976 | 835.040 | 2.91631508 | 2.91675615 | 12.936 |
| 844 | 848.591 | 834.442 | 2.91663027 | 2.91734362 | 14.149 |

The raw logs are under `confirmation-841-844/seed-*/{control,candidate}/logs/`.
Each log embeds its trainer, the candidate also embeds its added module, and
the Triton source hash is logged. `source/` contains the exact frozen sources;
`source/manifest.json` and `statistics.json` identify them. The analyzer checks
all raw-log hashes, embedded sources, seed/arm markers, initial validation
matching, hardware, counts and final metrics before computing statistics.

## Reproduce

Use the root README's pinned Torch 2.10 cu128 / FA3 runtime, including the CUDA
13 runtime. Measured runs used Python 3.10.12, Torch 2.10.0+cu128 and Triton 3.6.0;
FA3 revision and binary digest are checked by the frozen trainer. From the
repository root, after installing its requirements:

```bash
python data/cached_fineweb10B.py 40
python records/track_2_medium/2026-12-23_SelectiveFP8DownProjection/reproduce.py --data-root data/fineweb10B --output /tmp/selective-fp8-confirmation --execute
```

Omit `--execute` for a CPU-only plan check. Use a fresh output directory. The
portable launcher performs the same eight launches with the exact measured
training sources, shared compiler caches and balanced order; it was checked
in dry-run mode. The measured platform driver additionally staged its offline
runtime before those launches. No additional GPU reproduction of this wrapper
is claimed.

Analysis can run independently of the GPU runtime. It was checked with Python
3.12, NumPy 2.5.5 and SciPy 1.16.3:

```bash
python -m pip install scipy==1.16.3
python records/track_2_medium/2026-12-23_SelectiveFP8DownProjection/analyze_confirmation.py records/track_2_medium/2026-12-23_SelectiveFP8DownProjection/confirmation-841-844
```

To analyze a new reproduction, replace the final directory with its output.
`data-sha256.json` lists all 41 original GPT-2 FineWeb file hashes from
`kjj0/fineweb10B-gpt2`; the measured host's full upstream LFS comparison is in
`public-dataset-identity.json`. No learned weights were transferred.

## Separate four-GPU discovery

The earlier seed-820 discovery used four H100s: control 1675.610 s / 2.91791368,
candidate 1648.619 s / 2.91696191. Its two raw logs and `discovery.json` remain
here for provenance and are excluded from the four-seed confirmation statistics.
The compiled component screen found about 3–4% output/input-gradient RMS error;
the down-projection weight-gradient GEMM matched bitwise only for fixed original
BF16 activation and incoming gradient. This is not whole-model equivalence.

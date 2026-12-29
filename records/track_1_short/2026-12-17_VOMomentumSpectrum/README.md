# Track 1 · 1523-step V/O momentum spectrum update

This record is stacked on [PR #416](https://github.com/KellerJordan/modded-nanogpt/pull/416) at commit `270135475e3c8d55fe441ef89ba1e3ea906018e4`. The candidate reached mean validation NLL **3.2754977** in **27.6038 s** versus **29.0791 s** for the original #416 configuration on the same eight H100s. The mean paired saving was **1.4753 s (5.07%)**.

## Configuration

The candidate uses model width 512, four attention heads, 512-dimensional n-gram embeddings, 2048-unit dense MLPs, and a 256-unit ReLU² parallel branch in layer 8. It uses three fitted ANVIL polar maps for all four matrix banks. The training-only attention backward windows are shortened. The penultimate batch stage occupies 2.5% of the scheduled steps. The fixed budget is 1455 scheduled steps plus 48 growth and 20 extension steps. The training and validation token streams follow #416. The architecture, training schedule, and optimizer all differ from #416, so the same-hardware timing measures the complete configuration.

The spectral update applies only to the attention value and output projection bank. Let $D$ be the actual FP32 master-weight update that ANVIL would write, including the learning rate, lane scaling, and decay. Take the pre-polar Nesterov momentum $X$ and form its Gram matrix on the smaller side, normalized by $\|X\|_F^2$. Along a singular direction with normalized singular value $s=\sigma/\|X\|_F$, the update gains are

$$
g(s)=0.25+0.75(1-s^2)^{1024}.
$$

The code applies this function with ten matrix-polynomial steps, then rescales each matrix update to preserve $\|D\|_F$ before writing the master weight and its BF16 high bits. After normalization, directions with larger singular values receive smaller multipliers than directions with smaller singular values. The measured run includes the in-loop sampling of master and BF16 updates. Final spectral auditing runs after the clock stops.

## Same-hardware protocol

- The candidate budget was selected on seeds 100–107 and locked before the benchmark. That screening group had mean NLL 3.2761130 and one-sided $p=0.00034345$. The table below uses seeds 500–515 only.
- Every seed was run once per arm, using a fresh eight-rank process for each run on the same node allocation. Even seeds ran #416 first and odd seeds ran the candidate first.
- Both arms used the same FineWeb data and the full 10,485,760-token final validation. Time is the trainer's terminal `train_time`. Compilation, warmup, and the validation forward pass are outside the clock. The trainers include the relevant final validation preparation before stopping the clock.
- Hardware was eight NVIDIA H100 80GB HBM3 GPUs with a 700 W power limit. Software was Python 3.12.3, PyTorch 2.10.0+cu128, Triton 3.6.0, NCCL 2.27.5, and NVIDIA driver 595.58.03. The experiment used the CUDA 13 runtime for the patched FlashAttention-3 kernel. Both arms used the same CUDA and library setup.

| Arm | Steps | Runs | Train time (s), mean ± sample SD | Final NLL, mean ± sample SD | NLL ≤ 3.28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512-wide V/O momentum spectrum | 1523 | 16 | 27.6038 ± 0.0125 | 3.2754977 ± 0.0015034 | 16/16 |
| PR #416 original | 1049 | 16 | 29.0791 ± 0.0176 | 3.2777438 ± 0.0013155 | 16/16 |

The candidate's single-sample, one-sided Student's t-test against 3.28 yields $p=2.21\times10^{-9}$. All sixteen paired times favor the candidate. The 95% confidence interval for the mean paired difference (baseline minus candidate) is [1.4640, 1.4865] s. The candidate records the unrounded validation value in the console JSON after the official validation. The #416 NLL statistics use the precision printed by the original trainer.

## Reproduce

Use the dependency, dataset, and FlashAttention-3 setup in the [repository instructions](../../../README.md). Both checkouts should read the same FineWeb shards. Set `DATA_PATH` to the directory that contains `data/fineweb10B/`. Use the same Python and CUDA environment throughout. With the candidate checkout as the current directory:

```sh
# Candidate only, using the first benchmark seed.
TRAIN_SEED=500 DATA_PATH=/path/to/data-root sh run.sh --out /path/to/results-candidate

# Check out the original baseline beside the candidate.
git fetch https://github.com/Steve8323/modded-nanogpt.git 270135475e3c8d55fe441ef89ba1e3ea906018e4
git worktree add --detach ../modded-nanogpt-pr416 FETCH_HEAD

# Reproduce all sixteen pairs serially on one eight-H100 node.
python records/track_1_short/2026-12-17_VOMomentumSpectrum/reproduce.py \
  --baseline ../modded-nanogpt-pr416 --all-pairs \
  --data-path /path/to/data-root --out /path/to/results-paired
```

The paired launcher supports `--seed 500` for one pair and `--dry-run` to print the exact commands. Use a fresh output directory for each rerun. The launcher writes the console log, the trainer's original UUID log, the command and configuration, and the exit status for each run. The candidate also writes its final-result JSON and sampled spectral audits. The baseline checkout must be clean and at the pinned commit.

For portability, the draft's launcher sets the locked runtime configuration and uses a caller-chosen output directory instead of the original machine's result directory and TensorBoard hook. The timed training loop, optimizer, spectral sampling, and validation match the measured implementation. The logs embed the training sources used for the measurements.

## Evidence

- [All run records](runs.csv), [paired differences](paired_differences.csv), and [summary statistics](result.json)
- [Candidate original and console logs](raw_logs/candidate) and [#416 original and console logs](raw_logs/pr416), with [SHA-256 checksums](SHA256SUMS)
- [Original launch commands](commands/), [locked configuration](locked.json), and [GPU inventory](hardware.initial)

Run `python records/track_1_short/2026-12-17_VOMomentumSpectrum/verify.py` from the candidate checkout to verify the logs, check their order and terminal values, and recompute the statistics.

The public baseline and training stack build on #416 and its credited upstream contributions.

The checksums in `pr416.sha256` and `candidate.sha256` describe the measured training sources. The draft differs from the measured candidate in the launcher and trial setup/reporting outside the timed region. The one-line whitespace cleanup in `model/gpt.py` leaves its parsed code unchanged. The published logs and command metadata use aliases for the node and GPU UUIDs and placeholders for private filesystem paths. The aliases preserve device identity across all runs. All recorded losses, times, and run order are preserved. The checksums cover the published copies.

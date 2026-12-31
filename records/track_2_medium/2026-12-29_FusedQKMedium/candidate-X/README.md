# Track 2 · Write shifted keys at the source and remove the batch selection before FA3

The direct control is [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457). Apply the [head kernel](source/trial/shifted_rope.py) in training and give FlashAttention the same singleton-free view using squeeze instead of indexing. This second part adapts the FA3 insight in [#396](https://github.com/KellerJordan/modded-nanogpt/pull/396) and [#387](https://github.com/KellerJordan/modded-nanogpt/pull/387) to the Medium batch layout. It has a large interaction with the new kernel on synthetic full attention layers. Validation retains the original computation. The [patch](delta.patch) applies to the exact parent used here. [Mechanism](mechanism.md) and [development](development.md) describe the original all-layer kernel and its transpose. The additive forecast in that early note was written before the layer studies. It does not estimate the runtime of this version.

## Reproduce on one dedicated 8×H100 80 GB node

Use a compatible installation based on the [pinned upstream environment](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/Dockerfile) with Linux x86-64, Python 3.12, PyTorch 2.10.0+cu128, Triton 3.6.0, a CUDA 13 runtime, NumPy, kernels 0.16.1 and huggingface-hub 1.29.0. Provide at least 18 GiB of local scratch for one pair, in addition to data and dependencies. Use a fresh output name. The runner never overwrites a previous run. Do not use Python's `-O` flag.

- In a separate checkout of [upstream](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71), run `python data/cached_fineweb10B.py 40` once. Point DATA at the resulting data/fineweb10B directory. The first 40 training shards and validation shard 0 are checked against [public file identities](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/main). Data, weights and compiled objects are excluded from this folder.
- Provide the [pinned FA3 package](https://huggingface.co/devenpzak/flash-attn3-12864/tree/64c1e6d1f2780e7931839f41426ddcdb564a7cb9) through upstream's normal `kernels` path or use `--offline-fa3-dir` with an unpacked trusted package. The trainer verifies the binary. See [upstream's installation instructions](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md#L73-L100). No extra compiler tuning is used.
- From this directory run the following. The output parent must exist. The two arms run sequentially with separate compiler caches and fresh processes. Replace 901 by each desired seed. No queueing or job management occurs inside the script.

```bash
python -B reproduce_medium.py --data "$DATA" --out "$SCRATCH/pair-901" --seed 901 --run
```

For a separate archival comparison add `--record18` and use seed 873 with a fresh output name. It uses [the archived trainer](historical/source/train_gpt_medium.py) prepared using [the compatibility patch](historical/upstream440.patch) from #440. This baseline uses 4,740 steps and 2,176,974,848 training targets. It retains the historical overlapping assignment and its original reset. The comparison includes all intervening improvements and cannot isolate the effect of our patch.

## Local checks without data or GPUs

```bash
python -B reproduce_medium.py --seed 901
python -B reproduce_medium.py --record18 --seed 873
python -B check_scope.py
python -B verify_integration.py --mode all --squeeze
python -B verify_layout.py
python -B test_medium_parser.py
python -B pairs.py --test
python -B micro_analysis.py
```

The differential run needs **one H100** and no dataset. Choose a new path for every rerun. The [H100 microbenchmark](micro/test.jsonl) includes individual samples and relative errors.

```bash
test ! -e "$SCRATCH/micro.jsonl" && PYTHONPATH="$PWD/source/trial" python -B test_shift.py "$SCRATCH/micro.jsonl"
python -B micro_analysis.py "$SCRATCH/micro.jsonl"
```

The standalone test measures the head transform only. A compiled layer can behave differently because new input and output layouts affect the compiler. See the end-to-end log checks below.

## Experimental design

The [matched control](source/base/train_gpt_medium.py) is the candidate from [#457 at 63a7343](https://github.com/KellerJordan/modded-nanogpt/tree/63a7343e5ab799b313be503cc3bd1c39ed424115/records/track_2_medium/2026-12-24_ShapeAwareFP8ActivationLifetime/confirmation/source). The only file rename in that training set is candidate_medium.py to train_gpt_medium.py. Reconstruct the trial in an empty temporary directory by copying source/base as track_2_medium and applying delta.patch from the temporary directory. Alternatively, in a fresh checkout of #457 at that revision, run `git apply --check -p2 /path/to/delta.patch` and then `git apply -p2 /path/to/delta.patch`. The four parent Python files in the checkout root match the ones tested here byte for byte. The baseline differs from upstream master. Keep the trainer at the repository root when using the patch directly on that commit.

Both arms start from random initialization, warm up and reset, then perform 4,150 updates with 1,905,262,592 training targets, evaluating on 10,485,760 fixed validation targets. Follow the unchanged parent timer and final validation line. Validation and warmup are excluded from this upstream timer. The runner separately reports elapsed wall time, including compilation, validation and process startup. GPU memory means the maximum across ranks of PyTorch peak allocated bytes over formal training and validation. This metric excludes warmup.

- Selection pilots use 889 and 890. Confirmatory seeds are 901–908, with even seeds running the parent first. All completed confirmation pairs count. A stopped pair is reported separately and must be repeated in full.
- Each pair runs on the same 8 GPUs. Different jobs can run on different nodes. Pairing controls for hardware differences within a job, but cannot rule out temporal drift.
- If the candidate is selected, analyze the complete locked set with `python -B check_logs.py --fixed confirmation/*`. Read a single new pair with `python -B audit_medium.py source "$SCRATCH/pair-901" --detail`. Use `python -B audit_anchor.py "$SCRATCH/anchor-873"` for historical comparisons.
- Report paired differences (control minus trial) with a two-sided 95% Student interval. Report the one-sided t-test of the trial mean loss below 2.92 and its 99% upper confidence limit. Do not treat the multiple intermediate validation points as independent observations. This transform changes floating-point rounding, so the primary analysis does not request a systems-only waiver.

## Credits and limitations

The control inherits [#261](https://github.com/KellerJordan/modded-nanogpt/pull/261), [#335](https://github.com/KellerJordan/modded-nanogpt/pull/335), [#440](https://github.com/KellerJordan/modded-nanogpt/pull/440), [#449](https://github.com/KellerJordan/modded-nanogpt/pull/449), [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457) and the earlier contributions they credit. [#344](https://github.com/KellerJordan/modded-nanogpt/pull/344) and the short-track kernels inspired the fusion. The archived comparison follows [#440](https://github.com/KellerJordan/modded-nanogpt/tree/54f33f63bcf466c06389392f5b4f083fa480dff9/records/track_2_medium/2026-12-22_DelayedWindowsMedium). See the [upstream license](LICENSE).

Research conducted in the context of Shanghai Innovation Institute's course Convex and Nonlinear Optimization. Codex assisted with kernel implementation, experiments and analysis. The school cluster supplies a shared read-only Python and CUDA runtime, an offline FA3 package and forward-compatibility libraries for older drivers. The job wrapper disables transparent huge pages for its own process tree, sets NUMPY_MADVISE_HUGEPAGE=0 and uses one OpenMP thread per rank. No system settings are changed. The portable runner assumes a compatible environment is already active. Use an identical environment for both arms. Independent timing on upstream hardware remains the maintainer's decision.


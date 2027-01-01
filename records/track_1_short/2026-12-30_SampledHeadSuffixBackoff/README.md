# Track 1 | 24.9739 s on 8×H100 with sampled head gradients and document-local suffix backoff (−385.9 ms vs #459)

This builds on [#459](https://github.com/KellerJordan/modded-nanogpt/pull/459) at `267a46d06f`. On the same 8×H100 node it saved **385.94 ms (1.52%)** on average and won **16/16** matched runs. This is an ML change. The loss p-values below are one-sided one-sample t-tests against 3.28.

| Version | Time (s), mean ± SD | Validation NLL, mean ± SD | NLL > 3.28 | One-sided p |
|---|---:|---:|---:|---:|
| #459 | 25.359813 ± 0.020047 | 3.2780164 ± 0.0022296 | 2/16 | 0.0014294 |
| This PR | **24.973875** ± 0.018202 | **3.2781689** ± 0.0019322 | 2/16 | **0.00088839** |

## What changed

- **Training head.** Shrink Stage 0 from 10,240 to 6,144 candidates. Keep the two 12,288-column stratified sets from [#403](https://github.com/KellerJordan/modded-nanogpt/pull/403) and [#416](https://github.com/KellerJordan/modded-nanogpt/pull/416) through the 36-step taper. The final 20 steps use the full vocabulary.
- **Weight gradients.** Apply the existing one-in-four positive dW sampler to each stratified chunk and to batches of 16,384 rows. Keep the negative target corrections, copy column and dense dX. Raise the tied head's Adam β₁ from 0.50 to 0.65 to smooth the noisier updates.
- **Inference.** Following [#376](https://github.com/KellerJordan/modded-nanogpt/pull/376), interpolate the [#379](https://github.com/KellerJordan/modded-nanogpt/pull/379) copy-sink model with a document-local continuation distribution. At position `i`, find the longest matching suffix of up to 16 tokens. Count all tied continuations at positions `j < i` in the same document. For match length `k`, the interpolation weight is `0.5 × (k / 16)^2.5`. It is zero without a match. The label only indexes the resulting distribution.

The weight curve was chosen using development probes on a separate FineWeb training shard. It is fixed across runs.

## Measurement

Both arms trained for 1,495 steps on 409,993,216 targets and scored 10,485,760 FineWeb validation targets. The token streams, timer and compiler settings are unchanged. The additional lookup is part of the validation forward pass, which is outside the upstream training timer. Validation preparation stays timed. No model fitting runs at validation.

Both training trees were frozen before launch. We used seeds 1400–1415 in ABBA order with eight seeds per launch. We initially planned 32 pairs. After eight pairs and before any further scores were available, we shortened the comparison to the 16-pair protocol of #450, #453 and #459. All completed runs are included. The 95% paired interval for time saved was [380.86, 391.01] ms. Mean savings were 387.50 ms with #459 first and 384.38 ms with the candidate first. Mean validation NLL changed by +0.0001524 relative to #459 (paired 95% interval [-0.0008447, +0.0011496]).

The trainer diff is +75/−37 across five files. The logs and reproduction scripts are separate.

## Paired runs

A is #459 (`267a46d06fdc5e1d5d82c377864c0ce0be166275`). B is this change. We kept all 32 measurements. [The initial design](checks/original-plan.json) and [the dated amendment](checks/scope.txt) document the sample size change. The 16-pair reproduction scripts run the first ABBA cycle exactly. The training trees did not change. The sampled-head counter advances across seeds in a process, so preserve the order and launch boundaries when reproducing the results. See [all pairs](pairs.csv) and [statistics](statistics.json).

| Seeds | Order | A ms | B ms | B − A ms | B − A NLL |
|---|:---:|---:|---:|---:|---:|
| 1400–1407 | AB | 25361.750 | 24974.250 | -387.500 | +0.0002713 |
| 1408–1415 | BA | 25357.875 | 24973.500 | -384.375 | +0.0000336 |

Trainer SHA-256 digests cover run.sh, train_gpt.py, the Python modules and NumPy tables under track_1_short.

- A `88f7b9598f35d8b8419a949078aaf82597d847bd126973dfba01da0937c28664`
- B `fc0d60a83e5bd4bae2ecda6c4005f414ca307e7162d395a0d80b14bb7870edfa`

## Training and model checks

The early reduction changes the negatives and the coverage of prefix supervision. The smallest free capacity on the measured eight-rank stream was 955 columns in Stage 0 and 2,257 in Stage 1, counting the copy token among the required classes. Each stratified block retained at least 5,536 uniform tail draws. The two blocks contain 24,576 rows each in late Stage 2 and 20,480 each in the taper. The original sampler applies its fourfold compensation to a sampled positive contribution. Each block uses its own target positions and copy column. The final 20 steps score the full training vocabulary while still sampling positive dW contributions.

For an input position i, a match of length k at j requires the k tokens immediately **before** j to equal the k tokens ending at i. Both histories and j lie in the current document and j < i. Choose the largest k up to 16 and form a normalized histogram of all tied continuations. The probability is a convex combination of that histogram and the copy-sink language model with the original canonical mask. With no match the histogram has zero weight. The matching length and counts are independent of the scored token. The target indexes the histogram only after the match is defined.

The fixed curve was informed by development probes of different suffix lengths on `fineweb_train_000009.bin`. Replaying the first eight shards reproduces the ordered hashes of every rank's training targets. No data from shard nine are needed for interpolation in a submitted run. No validation targets are used to fit the curve. Unlike the most recent continuation in [#376](https://github.com/KellerJordan/modded-nanogpt/pull/376), all ties contribute equally.

The data and kernel checks are in [checks/](checks/). Run `python -B checks/verify_change.py` from this record in the candidate checkout and `python -B checks/reference.py` for the independent CPU tests. With the CUDA environment active, `python -B checks/check_layer.py` compares CPU probabilities against the new Triton kernel in eager and compiled execution. The test includes document boundaries, missing matches, ties crossing tile boundaries, and all seven scored tokens of the toy vocabulary. It checks the probability sum across the vocabulary.

## Setup and reproduction

Start at a checkout of the candidate that contains this record. Fetch the parent PR if necessary. The local `base` and `cand` directories below only need the training sources. The two launches for each seed group must use the same GPU order, the same seed order and the same process boundaries. Inherited sampled-head state advances across seeds in a process, so running an isolated seed at another position is a different experiment.

The machine had eight NVIDIA H100 80GB HBM3 devices at a 700 W power limit and driver 595.58.03. See [installed-v1.txt](installed-v1.txt) for the Python package list. Use Python 3.12.10, PyTorch 2.10.0+cu128, Triton 3.6.0, CUTLASS DSL 4.8.0 and QuACK 0.6.5. The environment also needs the CUDA 13 runtime for FA3, CUDA headers, GPT-2 tiktoken files and the [FA3 kernel](https://huggingface.co/devenpzak/flash-attn3-12864/tree/64c1e6d1f2780e7931839f41426ddcdb564a7cb9). Put [polar-switch 6f382f1e](https://github.com/zhehangdu/polar-switch/tree/6f382f1e) on PYTHONPATH. Set HF_HOME and TIKTOKEN_CACHE_DIR to your prepared caches. Set FINEWEB to the absolute directory containing the binary files from `python data/cached_fineweb10B.py 9`. Use a clean Bash session with the environment activated.

```bash
set -euo pipefail
: "${FINEWEB:?Set FINEWEB to the directory of FineWeb shards}"
: "${VIRTUAL_ENV:?Activate the training venv}"
repo=$(git rev-parse --show-toplevel)
cd "$repo"
record="$repo/records/track_1_short/2026-12-30_SampledHeadSuffixBackoff"
(cd "$record" && sha256sum -c SHA256SUMS)
(cd "$FINEWEB" && sha256sum -c "$record/data.sha256")
if ! git cat-file -e 267a46d06fdc5e1d5d82c377864c0ce0be166275^{commit} 2>/dev/null
then
  git fetch https://github.com/KellerJordan/modded-nanogpt.git refs/pull/459/head
fi
root=$(mktemp -d)
mkdir -p "$root/base" "$root/cand" "$root/data"
python -B - "$root/base" 267a46d06fdc5e1d5d82c377864c0ce0be166275 <<'PYTHON'
from pathlib import Path
from subprocess import check_output
import sys
dst = Path(sys.argv[1])
files = check_output(['git', 'ls-tree', '-r', sys.argv[2], 'train_gpt.py', 'run.sh',
                      'track_1_short', 'LICENSE'], text=True).splitlines()
assert len(files) == 73
for item in files:
    metadata, name = item.split('\t')
    mode, kind, oid = metadata.split()
    assert kind == 'blob' and mode in ('100644', '100755')
    path = dst / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(check_output(['git', 'cat-file', 'blob', oid]))
    assert check_output(['git', 'hash-object', str(path)], text=True).strip() == oid
    path.chmod(int(mode, 8) & 0o777)
PYTHON
cp -R train_gpt.py track_1_short run.sh LICENSE "$root/cand/"
ln -s "$FINEWEB" "$root/data/fineweb10B"
export DATA_PATH="$root" TRACK1_PYTHON="$VIRTUAL_ENV/bin/python"
export OMP_NUM_THREADS=1 NPROC_PER_NODE=8 PYTHONNOUSERSITE=1
shopt -s nullglob
libs=("$VIRTUAL_ENV"/lib/python*/site-packages/{nvidia/*/lib,nvidia/*/lib64,torch/lib})
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}"):${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
source "$record/track1_env.sh"
python -B "$record/check_record.py" --trees "$root"
python -B "$record/runner.py" "$root" "$root/raw"
python -B "$record/archive.py" "$root/raw" "$root/review" "$root/full"
(cd "$root/review" && sha256sum -c SHA256SUMS)
echo "$root"
```

For a statistical recheck without a GPU, run `python -B statistics_track1.py .` and `python -B check_record.py` from this record directory with SciPy installed. The evidence follows #459's layout. [pairs.csv](pairs.csv) holds unrounded results. [provenance.json](provenance.json) identifies the training trees. Its stdout and source-log digests refer to the de-identified raw archive before the review headers were normalized. The checksums for the files in this record are in `SHA256SUMS`. The second command recomputes the validation and timing tests, checks the saved results and reports the paired and group-level intervals.

The runner, statistics and archive scripts are derived from #459. The changes adapt seed groups, counts, degrees of freedom, directional summaries, block-level sensitivity and treatment of local paths. No extra torch.compile or Inductor settings are used.

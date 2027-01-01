# Separate radius, angle and direction in Anvil

This builds on [#464](https://github.com/KellerJordan/modded-nanogpt/pull/464) at `1d340fe18771b3ec4d24a1108690bc0545a23110`. We measured both trainers on the same Modal 8×H100 80 GB node. Training times use the final on-clock `train_time` in the parent trainer. Both recipes validate on the same 10,485,760 FineWeb tokens.

| Recipe | Steps | Train tokens | Time (s) | Validation loss | Below 3.28 |
|---|---:|---:|---:|---:|---:|
| #464 | 1,495 | 409,993,216 | 25.2350 | 3.277951 | 13/16 |
| Short schedule only | 1,463 | 401,342,464 | 24.7184 | 3.281873 | 3/16 |
| Short schedule + LR | 1,463 | 401,342,464 | 24.7021 | 3.281276 | 3/16 |
| Short schedule + LR + radius and angle adjustment | 1,463 | 401,342,464 | 24.7482 | 3.278025 | 13/16 |

## Radius, angle and direction

Think of one matrix as a vector, with Frobenius inner product $\langle A,B\rangle_F = \sum_{ij} A_{ij} B_{ij}$. The same step changes both the length and orientation of that vector. Even when the step is orthogonal to the weights, its squared length contributes to the new squared norm. This motivates controlling the radius of the proposed endpoint directly.

Anvil forms the full proposal $P=W+D$ after momentum, orthogonalization, equalization, learning-rate scaling and cautious decay. Write $r=\|W\|_F$, $r_p=\|P\|_F$ and $\hat W=W/r$. Resolve $D$ into its radial and tangent components.

$$
D_r=\langle D,\hat W\rangle_F\hat W,\qquad T=D-D_r,\qquad \hat T=\frac{T}{\|T\|_F}.
$$

The projection of $P$ along $\hat W$ is $r+\langle D,\hat W\rangle_F$. The length of the perpendicular projection is $\|T\|_F$. Those two quantities determine the proposed angle in the plane spanned by $\hat W$ and $\hat T$.

$$
\theta_p=\operatorname{atan2}\left(\|T\|_F,r+\langle D,\hat W\rangle_F\right).
$$

We keep the tangent direction $\hat T$ and independently scale the log change in radius and the rotation.

$$
\log(r'/r)=g\log(r_p/r),\qquad r'=r^{1-g}r_p^g,\qquad \theta'=a\theta_p.
$$

$$
W_{t+1}=r'\left(\cos(\theta')\hat W+\sin(\theta')\hat T\right).
$$

Setting both gains to one recovers the original proposal. Setting $g=0$ preserves the current norm while still allowing rotation. At $g=0.25$, a proposed doubling and a proposed halving become reciprocal factors $2^{1/4}$ and $2^{-1/4}$.

## Schedule and implementation

We compute these statistics separately for each dense MLP projection and each expert projection. The first Triton kernel computes per-tile statistics. The second combines them across the matrix and writes the corrected FP32 master as two 16-bit halves. There is no new persistent per-weight state.

Use $g=0.25$ throughout. The angular gain $a$ starts at 0.70 and falls to 0.625 at zero-based step 892. The Anvil LR multiplier on all four banks falls from 1.15 to 1.075 at the same step. Up projections use the transform immediately. Down projections start at zero and use the unmodified proposal for steps 0–63. The kernel returns $P$ if either norm is zero. When the tangent norm is at most $10^{-12}$, it rescales along $P$ to the adjusted radius. Attention keeps its original update rule with the adjusted LR. Adam and sparse updates keep their own rates.

## Evidence

The [plan and trainer hashes](lock.json) were fixed before the primary test. [Primary](primary/) has eight seeds per process, with #464 first for seeds 19001–19008 and this PR first for 19009–19016. All 16 [paired timings](primary.csv) favored this PR. Mean time saved was 486.81 ms (95% paired t interval 474.53–499.10 ms). The one-sided one-sample t-test of our mean validation loss against 3.28 gave p = 0.000200. Mean loss increased by 0.000074 relative to #464 (paired 95% CI −0.000804 to +0.000953). These intervals describe seed variation within one machine.

[Controls](controls/) reuse the same 16 seeds in later blocks. See [step.csv](step.csv) and [rate.csv](rate.csv). Adjusting radius and angle reduced loss by 0.003251 on average at the matched LR (15/16 seeds improved). The 46 ms time difference at equal length includes variation across blocks.

[Fresh launches](solo/) alternate order over four new seeds, 19101–19104. Each run used the default launcher with only seed and output directory set. The [four pairs](solo.csv) saved 487.25 ms on average. Our mean loss was 3.279151 (2/4 below 3.28, p = 0.138). This check is separate from the primary test.

## Verify and reproduce

Each log contains all complete console sections from `SCREEN_BEGIN` through `SCREEN_RESULT` for one launch. The CSVs use full-precision loss values from the final JSON line. From this directory with Python 3.12 and SciPy installed, run

```sh
sha256sum -c SHA256SUMS
python verify.py
```

For training, use the [#464 environment](../2026-12-31_MultiRateSparseVE/README.md) with a CUDA 13 runtime, PyTorch 2.10.0+cu128 and Triton 3.6.0. From this directory in the candidate checkout, with the environment active and DATA_PATH set to the absolute dataset root, run the four blocks sequentially. Set BASE to a separate checkout of the pinned #464 commit. Each block needs a new output path.

```bash
set -e
source ../2026-12-31_MultiRateSparseVE/track1_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CANDIDATE="$(cd ../../.. && pwd)"
export BASE="${BASE:?Set BASE to an absolute path to the #464 checkout}"
python - <<'PY'
import json, os, subprocess, tempfile
from pathlib import Path

out = Path(tempfile.mkdtemp(prefix="anvil-abba-"))
print(out, flush=True)
for block in json.loads(Path("primary/plan.json").read_text()):
    folder = os.environ["BASE" if block["source"] == "native" else "CANDIDATE"]
    settings = block["settings"]
    env = dict(os.environ, SCREEN_SETTINGS=json.dumps(settings),
               TRAIN_SEED=str(settings[0]["seed"]),
               TRACK1_OUTPUT_DIR=str(out / block["label"]))
    subprocess.run(["sh", "run.sh"], env=env, cwd=folder, check=True)
PY
```

The step-only control sets `NUM_SCHEDULED_ITERATIONS=1423` on #464. The LR-only control also applies the two LR multipliers from the candidate trainer to the Anvil branch in `step_optimizers`. The 20 growth and 20 extension steps stay in both schedules.

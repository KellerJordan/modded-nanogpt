#!/usr/bin/env bash
# Prepare only unless --run or --diagnose is explicitly passed.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || ( $# -eq 3 && "$3" != --run && "$3" != --diagnose ) ]]; then
  echo "Usage: bash reproduce_balance.sh /path/to/modded-nanogpt /fresh/output [--run|--diagnose]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$1" && pwd)
pin=dd61f53678df3d6a39c91cc226c2109e98e7def7
git -C "$repo" cat-file -e "$pin^{commit}"
mkdir "$2"
cd "$2"
mkdir base output
git -C "$repo" archive "$pin" track_1_short train_gpt.py run.sh LICENSE | tar xf - -C base
cp -R base replay
# Git stops discovery at a parent directory, even when output is inside a checkout.
ceiling=$(pwd -P)
(cd replay && GIT_CEILING_DIRECTORIES="$ceiling" git apply --no-index "$here/replay435.patch")
test -f replay/track_1_short/perf/kernels/ngram_adam.py
python3 -B - <<'PY'
import hashlib
from pathlib import Path
def tree(root):
    return {p.relative_to(root):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
a,b=map(tree,(Path("base"),Path("replay")))
k=Path("track_1_short/perf/kernels/ngram_adam.py")
if a.keys()!=b.keys() or [p for p in a if a[p]!=b[p]]!=[k]:
    raise ValueError("Expected a single changed kernel source")
print("base:",a[k],"replay:",b[k])
PY
if [[ $# -lt 3 ]]; then
  echo "Prepared 16 pairs in $PWD. No training launched."
  exit 0
fi
: "${DATA_PATH:?Set DATA_PATH to the absolute path containing data/fineweb10B}"
[[ "$DATA_PATH" == /* && -f "$DATA_PATH/data/fineweb10B/fineweb_val_000000.bin" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC_PER_NODE=8 PYTHONUNBUFFERED=1
export TRACK1_PYTHON="$(command -v python3)"
export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton"
{
  python3 -c 'import torch; assert torch.cuda.device_count()==8 and all("H100" in torch.cuda.get_device_name(i) for i in range(8)); print(torch.__version__, torch.version.cuda)'
  if [[ "$3" == --diagnose ]]; then
    python3 -B "$here/shadow435.py" base replay shadow
    python3 -B "$here/inspire/shadow_trial.py" shadow "$PWD/output" 612 1499
  else
    python3 -B "$here/replay435_check.py" base replay
    python3 -B "$here/inspire/replay_trial.py" balance "$PWD/output" 650 1499
  fi
  echo DONE
} 2>&1 | tee output/console.log

#!/usr/bin/env bash
# Reproduce the 16 fresh confirmation seeds with the frozen submission trainer.
# Run from anywhere; FineWeb10B shards must exist at <repo_root>/data/fineweb10B/.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DIR/../../../.." && pwd)"
cd "$REPO_ROOT"
for s in $(seq 2000 2015); do
  torchrun --standalone --nproc_per_node=1 \
    "$DIR/train_gpt_track3_submission.py" --seed "$s"
done

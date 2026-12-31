#!/usr/bin/env bash
# Repository-root-aware launcher for train_gpt_headmd_lookahead_2275.py.
# Usage:
#   NPROC_PER_NODE=1 bash run.sh 5            # reproduces seed 5 on 1 GPU (mbs auto-selected by VRAM)
#   NPROC_PER_NODE=8 MBS=8 bash run.sh 5      # 8 GPUs (global batch size stays locked at 524,288 tokens)
set -euo pipefail

SEED="${1:-5}"
NPROC="${NPROC_PER_NODE:-1}"
MBS="${MBS:-0}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
TRAINER="${SCRIPT_DIR}/train_gpt_headmd_lookahead_2275.py"

case "${NPROC}" in
  1|2|4|8) ;;
  *) echo "Error: NPROC_PER_NODE must be 1, 2, 4, or 8 (got '${NPROC}')" >&2; exit 2 ;;
esac

cd -- "${REPO_ROOT}"
if [[ -z "${FINEWEB_ROOT:-}" && ! -d "${REPO_ROOT}/data/fineweb10B" ]]; then
  echo "Warning: ${REPO_ROOT}/data/fineweb10B not found. Download shards with: python data/cached_fineweb10B.py 20" >&2
fi

exec torchrun --standalone --nproc_per_node="${NPROC}" \
  "${TRAINER}" \
  --seed "${SEED}" \
  --mbs "${MBS}"

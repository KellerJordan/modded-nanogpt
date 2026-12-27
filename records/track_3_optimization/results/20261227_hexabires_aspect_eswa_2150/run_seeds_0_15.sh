#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
for s in $(seq 0 15); do
  torchrun --standalone --nproc_per_node="$NGPU" \
    "$DIR/train_gpt_hexabires_aspect_eswa.py" \
    --seed "$s" --stop_step 2150 --val_grid_start 2075 --out_dir "$DIR"
done

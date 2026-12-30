#!/bin/sh
set -eu
repo_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
export TRAIN_SEED="${TRAIN_SEED:-500}"
export NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-1455}"
export THREE_MAP_BANKS="${THREE_MAP_BANKS:-vo_bank,mlp_bank,qk_bank,moe_bank}"
export TAPER_BATCH_UNITS="${TAPER_BATCH_UNITS:-20}"
export MLP_TANGENT_GAIN="${MLP_TANGENT_GAIN:-0}"
export PR416_PARALLEL_RANK="${PR416_PARALLEL_RANK:-256}"
export PR416_PARALLEL_RELU="${PR416_PARALLEL_RELU:-1}"
export PR416_FACTOR_LR="${PR416_FACTOR_LR:-0.35}"
export SPEC_LARGE="${SPEC_LARGE:-1}"
export SPEC_SMALL="${SPEC_SMALL:-1}"
export FILTER_POWER="${FILTER_POWER:-1024}"
export FILTER_BANKS="${FILTER_BANKS:-vo_bank}"
export SPECTRUM_SOURCE="${SPECTRUM_SOURCE:-momentum}"
export POLAR_MODE="${POLAR_MODE:-ps3_64_moe}"
export MOE_MARGIN_OVERRIDE="${MOE_MARGIN_OVERRIDE:-1.0}"
export SCREEN_SERIES="${SCREEN_SERIES:-ps3_64_512w_merged}"
export TRACK1_OUTPUT_DIR="${TRACK1_OUTPUT_DIR:-$repo_dir/logs/run_${TRAIN_SEED}}"
if [ -z "${SCREEN_SETTINGS:-}" ]; then
  export SCREEN_SETTINGS='[{"name": "ps3_64_moe_s'"${TRAIN_SEED}"'", "gains": [0.25, 1]}]'
fi
mkdir -p "$TRACK1_OUTPUT_DIR"
exec "${TRACK1_PYTHON:-python}" -u -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" "$repo_dir/train_gpt.py"

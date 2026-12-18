#!/bin/sh
set -eu
repo_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec "${TRACK1_PYTHON:-python}" "$repo_dir/records/track_1_short/2026-12-17_VOMomentumSpectrum/reproduce.py" --arm candidate --seed "${TRAIN_SEED:-500}" "$@"

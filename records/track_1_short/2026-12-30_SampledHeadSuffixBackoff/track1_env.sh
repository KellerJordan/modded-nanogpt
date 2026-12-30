# Source inside the launcher after the v1 environment is selected.
# Let run.sh supply the exact #459 hyperparameters, even after an unrelated experiment.
unset TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN
unset PR416_PARALLEL_RANK PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL
unset FILTER_POWER FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE MOE_MARGIN_OVERRIDE MLP_MARGIN_OVERRIDE
unset SCREEN_SERIES SCREEN_SETTINGS TRACK1_OUTPUT_DIR SPEC_RECORD EXACT_LEVERS
unset EVEN_ANVIL_LR ODD_ANVIL_LR SPEEDRUN_GLOBAL_LR SPEEDRUN_ADAM_LR SPEEDRUN_NGRAM_LR
unset SPEEDRUN_COMPONENT_RATES SPEEDRUN_LR_GROUP SPEEDRUN_GROUP_GAIN PYTHONOPTIMIZE
# Prefer the notebook toolkit. CUDA runtime headers are also shipped with the pinned wheel.
t1_headers_found=0
for toolkit in "${CUDA_HOME:-/usr/local/cuda}" /usr/local/cuda "$VIRTUAL_ENV"/lib/python*/site-packages/nvidia/cuda_runtime; do
    if [[ -f "$toolkit/include/cuda_bf16.h" && -f "$toolkit/include/cuda_fp16.h" && -f "$toolkit/include/math_constants.h" ]]; then
        export CUDA_HOME="$toolkit"
        t1_headers_found=1
        break
    fi
done
if [[ "$t1_headers_found" != 1 ]]; then
    echo "Missing CUDA includes required by track_1_short/perf/kernels/cross_entropy.py" >&2
    exit 1
fi
unset t1_headers_found toolkit

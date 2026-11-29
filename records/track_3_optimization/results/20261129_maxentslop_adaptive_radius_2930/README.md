# Maxentslop with adaptive radius

2,930 updates; seeds 200–207; mean validation loss 3.278676569.
The Track 3 statistic `(3.28 - mean) * sqrt(8)` is 0.003743227 (does not pass the 0.004 threshold).

## Reproduce

From the repository root, with FineWeb10B in `data/fineweb10B/` and PyTorch 2.11.0/CUDA 12.8:

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCHINDUCTOR_DETERMINISTIC=1
for seed in 200 201 202 203 204 205 206 207; do
  torchrun --standalone --nproc_per_node=4 records/track_3_optimization/results/20261129_maxentslop_adaptive_radius_2930/train_gpt.py \
    --hidden_optimizer adaptive_radius --train_steps 2930 --onset 650 --rho .72 --warmup_end 100 --plateau_end 200 --fast_decay_end 1750 --peak_lr .030 --floor_lr .006 --min_lr .0005018182 --fast_decay_exponent .6 --slow_decay_schedule linear --kernel_start 90 3.7153849427 .07235 .03235 --kernel_end 24.05 2.3411333904 .137 .087 --seed "$seed" || exit
done
```

The eight runs used four A100 80GB SXM GPUs each, with global batch 524,288 tokens and microbatch 64 sequences.

`raw/seed*.txt` are the original trainer logfiles; `stdout/seed*.txt` preserve complete process output. `tested-source/` contains the exact modules used in those runs, copied from investigation commit `10a9d4c98b0bdcf731204a153501a9ee24ef2099`.

`train_gpt.py` consolidates those modules into one file. `seed*.txt` prepend this self-contained reproduction source and the measured launch arguments to each unchanged training transcript. These bundles were assembled after training; they are not the original emitted files. The consolidation is checked against the tested definitions and arithmetic; no additional GPU runs were performed after consolidation.

`summary.tsv` lists the eight final losses. `summary.json` records exact launch arguments, results and file hashes. The loss plot compares these standalone runs with the historical baseline; shading is the pointwise 95% Student-t confidence interval of the mean. The sweep GIF shows the earlier fixed-length onset/strength sweep.

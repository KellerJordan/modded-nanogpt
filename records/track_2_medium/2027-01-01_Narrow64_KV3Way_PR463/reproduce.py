"""Print the 12-run 8x H100 SXM5 confirmation schedule & exact reproduction command template.

Note: This script prints the pre-registered schedule and exact per-run command template (it does not launch jobs).

Executed environment (Lambda 8x NVIDIA H100 80GB HBM3 SXM5, host driver 570.148.08 / CUDA 12.8):
  - Container: nvidia/cuda:13.0.1-devel-ubuntu24.04 + apt python3.12 (3.12.3) + cuda-compat-13-0
               (upstream PR #463 Dockerfile uses nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04 + Python 3.12.7;
               we used cuda-compat-13-0 + CUDA 13.0.1 because the Lambda host driver was 570.148.08 < 580;
               both Base and Trial ran inside the identical container and compat environment)
  - PyTorch:   torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
  - Packages:  kernels==0.16.1 huggingface-hub==1.29.0 numpy==2.6.0 tqdm==4.70.2 setuptools==68.1.2 typing-extensions==4.15.0
  - FA3 cache: pre-seeded offline from devenpzak/flash-attn3-12864 @ 64c1e6d1f2780e7931839f41426ddcdb564a7cb9
               (SHA-256: 9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b)
  - Data:      31 official FineWeb10B shards verified against checks/fineweb.sha256

Per-run launch command (per-arm isolated Inductor & Triton caches; LD_LIBRARY_PATH required on driver < 580):
  export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
  env -u DISABLE_FP8 -u PYTHONOPTIMIZE OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
    TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$ARM \
    TRITON_CACHE_DIR=/workspace/triton_cache/$ARM \
    DATA_PATH=/workspace T2_SEED=$SEED T2_ARM=$ARM \
    python3 -m torch.distributed.run --master_addr=127.0.0.1 --master_port=$PORT --nproc_per_node=8 train_gpt_medium.py
"""
import json
from pathlib import Path

plan = json.loads((Path(__file__).resolve().parent / "plan.json").read_text(encoding="utf-8"))
for item in plan["schedule"]:
    port = 29500 + item["order"]
    print(f"#{item['order']:2d}  arm={item['arm']:5s}  seed={item['seed']}  port={port}  ({item['pair_tag']})")

"""Before training: verify the compact production operator against measured fusion."""
from pathlib import Path
import gc
import json
import os
import statistics
import sys
import time
import torch
import torch.distributed as dist

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'source'))
from fused_fp8_mlp import fused_fp8_mlp as measured
from shape_aware_fp8_mlp import fused_fp8_mlp as production, fp8_qkv_forward
import torch.nn.functional as F

rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
assert world == 8
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
assert torch.__version__.startswith('2.10.') and 'H100' in torch.cuda.get_device_name()
dist.init_process_group('nccl', device_id=device)
torch.manual_seed(20261227 + rank)
out = root / 'production-verification'
out.mkdir(exist_ok=True)
record = dict(rank=rank, complete=False, world_size=world, cases=[])
compiled = torch.compile(production, fullgraph=True, dynamic=False)
for tokens in [1024, 16384, 65536]:
    x = torch.randn(1, tokens, 1024, device=device, dtype=torch.bfloat16).requires_grad_()
    w1 = (torch.randn(4096, 1024, device=device) * .015625).bfloat16().requires_grad_()
    for down_scale in [0., .02]:
        w2 = (torch.randn(4096, 1024, device=device) * down_scale).bfloat16().requires_grad_()
        dy = (torch.randn(1, tokens, 1024, device=device) * .001).bfloat16()
        expected = measured(x, w1, w2, 0)
        eg = torch.autograd.grad(expected, (x, w1, w2), dy)
        actual = compiled(x, w1, w2)
        ag = torch.autograd.grad(actual, (x, w1, w2), dy)
        case = dict(tokens=tokens, down_scale=down_scale,
                    output_bitwise=torch.equal(expected, actual),
                    gradients_bitwise=[torch.equal(a, b) for a, b in zip(ag, eg)])
        record['cases'].append(case)
        assert case['output_bitwise'] and all(case['gradients_bitwise']), case
        del w2, dy, expected, eg, actual, ag
        gc.collect()
        torch.cuda.empty_cache()
    del x, w1
    gc.collect()
    torch.cuda.empty_cache()
# The final QKV operator uses current per-output-channel weight scales.
# Its forward is approximate; both backward contractions must match BF16.
for tokens in [1024, 49152, 65536]:
    x = torch.randn(1, tokens, 1024, device=device, dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(3072, 1024, device=device) * .02).bfloat16().requires_grad_()
    scalar = torch.tensor(1.15, device=device, requires_grad=True)
    dy = (torch.randn(1, tokens, 3072, device=device) * .001).bfloat16()
    ref = F.linear(x, scalar * w)
    rg = torch.autograd.grad(ref, (x, w, scalar), dy)
    actual = fp8_qkv_forward(x, scalar * w)
    ag = torch.autograd.grad(actual, (x, w, scalar), dy)
    error = ((actual.float()-ref.float()).square().mean().sqrt()/ref.float().square().mean().sqrt()).item()
    case = dict(projection=True, tokens=tokens, output_relative_rms=error,
                gradients_bitwise=[torch.equal(a,b) for a,b in zip(ag,rg)])
    record['cases'].append(case)
    assert error <= .075 and all(case['gradients_bitwise']),case
    del x,w,scalar,dy,ref,rg,actual,ag
    gc.collect();torch.cuda.empty_cache()
record['complete'] = True
(out / f'rank-{rank}.json').write_text(json.dumps(record, indent=2) + '\n')
dist.barrier()
if rank == 0:
    ranks = [json.loads((out / f'rank-{r}.json').read_text()) for r in range(world)]
    assert all(r['complete'] for r in ranks)
    (out / 'results.json').write_text(json.dumps(dict(complete=True, synthetic_only=True,
                                                    ranks=ranks), indent=2) + '\n')
    print('COMPACT_PRODUCTION_FUSION_VERIFIED_ON_EIGHT_H100', flush=True)
dist.destroy_process_group()

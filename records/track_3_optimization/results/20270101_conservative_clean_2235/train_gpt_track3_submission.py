"""
Track 3 conservative clean submission (primary recipe):
MuonHMDKLS + single-branch Bilinear Residual state (W = W_base + 0.28 A B) + Coupled Neu-TMuon
+ SOAP / KL-Shampoo + cooldown PSGD + ESS-adaptive KLS beta + MD row/col gains + EMA-Nesterov
+ anchor gradient + auxiliary AdamW (Nesterov + cautious WD, FP32 embed master, head MD/polar,
embed/head eigen-Adam) + QR reader init + tail-EMA/RefX validation readout.

Conservative-lane modifications relative to public #447:
  - no PPMI / corpus statistics,
  - no activation-hook K-FAC (all statistics from the existing backward),
  - no mid-training symmetry teleportation,
  - long-side SOAP eigen-refresh gating: covariance factors with dim > 1024 use the existing QR
    refresh every SOAP_REFRESH=10 steps instead of exact eigh every 2/4 steps (short-side factors
    keep exact eigh),
  - standard tail-EMA + reference-extrapolation validation readout (raw val_loss reported too).
Architecture, FineWeb10B data, global batch (524,288 tokens), seq_len 1024, validation tokens
(10,485,760), and one forward-backward pass per step are unchanged; GPT classes are AST-identical
to records/track_3_optimization/train_gpt_simple.py.

    torchrun --standalone --nproc_per_node=1 train_gpt_track3_submission.py --seed 0
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path

with open(sys.argv[0], encoding="utf-8") as _f:
    code = _f.read()

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
try:
    import track3_scorer
except ImportError:
    track3_scorer = None

_ap = argparse.ArgumentParser()
_ap.add_argument("--seed", type=int, default=0)
args = _ap.parse_args()

########################################
#           Hyperparameters            #
########################################

TRAIN_STEPS = 2566
STOP_STEP = 2300
EVAL_GRID_START = 2140
EVAL_GRID_EVERY = 5
BATCH_SIZE = 8 * 64 * 1024
MBS = 64
SEQ_LEN = 1024
VAL_TOKENS = 20 * 524288
VOCAB_SIZE, NUM_LAYERS, MODEL_DIM, HEAD_DIM = 50304, 12, 768, 128

# Coupled bilinear residual state & cautious tangent fusion inside MuonHMDKLS
BIRES_RANK = 768
BIRES_GAMMA = 0.28
BIRES_RAD = 0.28
BIRES_ELR = 0.78
BIRES_CWD_MULT = 0.5
BIRES_KLS_DAMP = 0.02
BIRES_EIGH_EVERY = 4
CAUT_FUSE = 0.28
BIRES_CAUT_AB = 0.18

# Conservative-lane switches: no activation-hook K-FAC, no online corpus PPMI
USE_KFAC = 0
USE_PPMI = 0

# Centered residual covariance, cooldown X-KFAC, PSGD whitening, & auxiliary conditioning
SOAP_EXACT_EIGH_START, SOAP_EXACT_EIGH_EVERY = 1200, 2
SOAP_BETA_COOL, KLS_BETA_COOL = 0.95, 0.95
KFAC_START, KFAC_STRIDE, XKFAC_ALPHA = 1200, 2, 0.5
KFAC_SOAP_BLEND, KFAC_KLS_BLEND = 0.70, 0.25
PSGD_COOL = 0.04
HEAD_EIG_FROM, HEAD_EIG_EVERY, HEAD_EIG_COOL_EVERY = 1000, 8, 1
HEAD_POLAR_START, HEAD_POLAR_BLEND = 1200, 0.75
HEAD_KFAC_BLEND = 0.70
HEAD_MD_START, HEAD_MD_GLR_R, HEAD_MD_GLR_C = 1200, 0.020, 0.055
FP32_EMBED_FROM = 1000
EMBED_EIG_START, EMBED_EIG_EVERY = 1000, 8
EMBED_POLAR_START, EMBED_POLAR_BLEND = 1200, 0.25

# Online step-40 Shifted-PPMI Procrustes alignment (PR #439)
ONLINE_PPMI_STEP = 40
ONLINE_PPMI_WINDOW = 5
ONLINE_PPMI_SHIFT = 1.0
ONLINE_PPMI_POWER = 0.5
ONLINE_PPMI_ALPHA = 1.0
ONLINE_PPMI_WEIGHT = "sqrt_count"
ONLINE_PPMI_SCALE = "global"
ONLINE_PPMI_SMET_WARMUP = 10

# Hidden-matrix MuonHMDKLS schedules & post-heavy Neu-TMuon geometry
LR = 0.03
WARMUP = int(0.02 * TRAIN_STEPS)
ELR_ETA, ELR_TAU, ELR_ALPHA, ELR_END, ELR_LEN, ELR_DEPTH = 0.0865, 39.8571, 0.5, 2536.7, 2620, 0.3
MU = 0.95
BMX_FAST, BMX_SLOW, BMX_W, BMX_LR_RATIO = 0.82, 0.98, 0.45, 0.55
KLS_START, KLS_BETA, KLS_DAMPING = 45, 0.9, 1e-6
SOAP_BETA, SOAP_BETA2, SOAP_EPS, SOAP_REFRESH = 0.9, 0.95, 1e-4, 10
ANNEAL, ANNEAL_START, ANNEAL_FLOOR, ANNEAL_CLIP = 0.15, WARMUP, 0.3, 2.0
PRE_TAN, POST_SR, SLOW_TAN = 0.035, 0.065, 0.04
TAN_DEPTH, TAN_COOL_START, TAN_COOL, CAUT_TAN = -0.3, 1762, 450, 2.0
ROWFLOOR, RADIAL, NEU_SPLIT = 0.9, 0.5, 0.65
CWD = 0.035477
GLR, GAIN_BETAS = 0.055, (0.9, 0.95)

# Auxiliary AdamW (with Nesterov + 2.0x cautious WD), lookahead/anchor wrappers, and tail readout
AUX_BETAS, AUX_EPS, AUX_WD = (0.8, 0.984), 1e-10, 0.001
AUX_CWD_MULT = 2.0
EMBED_LR, HEAD_LR, SCALAR_LR = 0.910, 0.0096, 0.02925
EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END = 0.42, 0.99, 300, 1663
ANCHOR, ANCHOR_TAU, ANCHOR_EMA_START, ANCHOR_RAMP = 0.45, 100.0, 1743, (1797, 1886)
TAIL_START, TAIL_TAU = 1982, 65.0
TAIL_MOD, TAIL_EMBED = (0.84, 0.6, 1.0, 0.55), 0.55
REFX_STEP, REFX_GAMMA = 2022, -0.08

def _env(name, val, cast=float):
    return cast(os.environ[name]) if name in os.environ else val
def _env_tup(name, val, cast=float):
    return tuple(cast(x) for x in os.environ[name].split(",")) if name in os.environ else val

ELR_ETA = _env("ELR_ETA", ELR_ETA)
ELR_TAU = _env("ELR_TAU", ELR_TAU)
ELR_ALPHA = _env("ELR_ALPHA", ELR_ALPHA)
ELR_END = _env("ELR_END", ELR_END)
ELR_LEN = _env("ELR_LEN", ELR_LEN, int)
ELR_DEPTH = _env("ELR_DEPTH", ELR_DEPTH)
LR = _env("LR", LR)
MU = _env("MU", MU)
BMX_FAST = _env("BMX_FAST", BMX_FAST)
BMX_SLOW = _env("BMX_SLOW", BMX_SLOW)
BMX_W = _env("BMX_W", BMX_W)
BMX_LR_RATIO = _env("BMX_LR_RATIO", BMX_LR_RATIO)
KLS_BETA = _env("KLS_BETA", KLS_BETA)
SOAP_BETA = _env("SOAP_BETA", SOAP_BETA)
SOAP_BETA2 = _env("SOAP_BETA2", SOAP_BETA2)
SOAP_REFRESH = _env("SOAP_REFRESH", SOAP_REFRESH, int)
ANNEAL = _env("ANNEAL", ANNEAL)
ANNEAL_FLOOR = _env("ANNEAL_FLOOR", ANNEAL_FLOOR)
ANNEAL_CLIP = _env("ANNEAL_CLIP", ANNEAL_CLIP)
PRE_TAN = _env("PRE_TAN", PRE_TAN)
POST_SR = _env("POST_SR", POST_SR)
SLOW_TAN = _env("SLOW_TAN", SLOW_TAN)
TAN_DEPTH = _env("TAN_DEPTH", TAN_DEPTH)
TAN_COOL_START = _env("TAN_COOL_START", TAN_COOL_START, int)
TAN_COOL = _env("TAN_COOL", TAN_COOL, int)
CAUT_TAN = _env("CAUT_TAN", CAUT_TAN)
ROWFLOOR = _env("ROWFLOOR", ROWFLOOR)
RADIAL = _env("RADIAL", RADIAL)
NEU_SPLIT = _env("NEU_SPLIT", NEU_SPLIT)
CWD = _env("CWD", CWD)
GLR = _env("GLR", GLR)
GAIN_BETAS = _env_tup("GAIN_BETAS", GAIN_BETAS)
AUX_BETAS = _env_tup("AUX_BETAS", AUX_BETAS)
AUX_WD = _env("AUX_WD", AUX_WD)
AUX_CWD_MULT = _env("AUX_CWD_MULT", AUX_CWD_MULT)
EMBED_LR = _env("EMBED_LR", EMBED_LR)
HEAD_LR = _env("HEAD_LR", HEAD_LR)
SCALAR_LR = _env("SCALAR_LR", SCALAR_LR)
EMAN_LOOK = _env("EMAN_LOOK", EMAN_LOOK)
EMAN_EMA = _env("EMAN_EMA", EMAN_EMA)
EMAN_PREFILL = _env("EMAN_PREFILL", EMAN_PREFILL, int)
EMAN_END = _env("EMAN_END", EMAN_END, int)
ANCHOR = _env("ANCHOR", ANCHOR)
ANCHOR_TAU = _env("ANCHOR_TAU", ANCHOR_TAU)
ANCHOR_EMA_START = _env("ANCHOR_EMA_START", ANCHOR_EMA_START, int)
ANCHOR_RAMP = _env_tup("ANCHOR_RAMP", ANCHOR_RAMP, int)
TAIL_START = _env("TAIL_START", TAIL_START, int)
TAIL_TAU = _env("TAIL_TAU", TAIL_TAU)
TAIL_MOD = _env_tup("TAIL_MOD", TAIL_MOD)
TAIL_EMBED = _env("TAIL_EMBED", TAIL_EMBED)
REFX_STEP = _env("REFX_STEP", REFX_STEP, int)
REFX_GAMMA = _env("REFX_GAMMA", REFX_GAMMA)
BIRES_GAMMA = _env("BIRES_GAMMA", BIRES_GAMMA)
BIRES_RAD = _env("BIRES_RAD", BIRES_RAD)
BIRES_ELR = _env("BIRES_ELR", BIRES_ELR)
BIRES_CWD_MULT = _env("BIRES_CWD_MULT", BIRES_CWD_MULT)
BIRES_KLS_DAMP = _env("BIRES_KLS_DAMP", BIRES_KLS_DAMP)
BIRES_EIGH_EVERY = _env("BIRES_EIGH_EVERY", BIRES_EIGH_EVERY, int)
CAUT_FUSE = _env("CAUT_FUSE", CAUT_FUSE)
BIRES_CAUT_AB = _env("BIRES_CAUT_AB", BIRES_CAUT_AB)
SOAP_EXACT_EIGH_START = _env("SOAP_EXACT_EIGH_START", SOAP_EXACT_EIGH_START, int)
SOAP_EXACT_EIGH_EVERY = _env("SOAP_EXACT_EIGH_EVERY", SOAP_EXACT_EIGH_EVERY, int)
SOAP_EXACT_EIGH_MAX_DIM = _env("SOAP_EXACT_EIGH_MAX_DIM", 1024, int)
WARMUP = _env("WARMUP", WARMUP, int)
SOAP_V_RES_E = _env("SOAP_V_RES_E", 0.0)
KFAC_START = _env("KFAC_START", KFAC_START, int)
PSGD_COOL = _env("PSGD_COOL", PSGD_COOL)
HEAD_EIG_FROM = _env("HEAD_EIG_FROM", HEAD_EIG_FROM, int)
HEAD_EIG_EVERY = _env("HEAD_EIG_EVERY", HEAD_EIG_EVERY, int)
HEAD_EIG_COOL_EVERY = _env("HEAD_EIG_COOL_EVERY", HEAD_EIG_COOL_EVERY, int)
HEAD_POLAR_START = _env("HEAD_POLAR_START", HEAD_POLAR_START, int)
HEAD_POLAR_BLEND = _env("HEAD_POLAR_BLEND", HEAD_POLAR_BLEND)
HEAD_MD_START = _env("HEAD_MD_START", HEAD_MD_START, int)
HEAD_MD_GLR_R = _env("HEAD_MD_GLR_R", HEAD_MD_GLR_R)
HEAD_MD_GLR_C = _env("HEAD_MD_GLR_C", HEAD_MD_GLR_C)
FP32_EMBED_FROM = _env("FP32_EMBED_FROM", FP32_EMBED_FROM, int)
EMBED_EIG_START = _env("EMBED_EIG_START", EMBED_EIG_START, int)
EMBED_EIG_EVERY = _env("EMBED_EIG_EVERY", EMBED_EIG_EVERY, int)
EMBED_POLAR_START = _env("EMBED_POLAR_START", EMBED_POLAR_START, int)
EMBED_POLAR_BLEND = _env("EMBED_POLAR_BLEND", EMBED_POLAR_BLEND)
# S1 role/depth profiles (relative multipliers; 1.0 = parent)
ELR_MLP_MULT = _env("ELR_MLP_MULT", 1.0)
ELR_ATTN_MULT = _env("ELR_ATTN_MULT", 1.0)
CWD_DEPTH_TILT = _env("CWD_DEPTH_TILT", 0.0)
CWD_MLP_MULT = _env("CWD_MLP_MULT", 1.0)
CWD_ATTN_MULT = _env("CWD_ATTN_MULT", 1.0)
GLR_COOL_START = _env("GLR_COOL_START", -1, int)
GLR_COOL_MULT = _env("GLR_COOL_MULT", 1.0)
GLR_R_MULT = _env("GLR_R_MULT", 1.0)
GLR_C_MULT = _env("GLR_C_MULT", 1.0)

HYPERPARAMETERS = {
    k: (list(v) if isinstance(v, tuple) else v)
    for k, v in sorted(globals().items())
    if k.isupper() and isinstance(v, (int, float, str, tuple))
}
SCRIPT_SHA256 = hashlib.sha256(code.encode("utf-8")).hexdigest()

########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path) -> Tensor:
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        assert f.readinto(tokens.numpy()) == 2 * num_tokens, "token count mismatch"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len: int = SEQ_LEN):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"no FineWeb shards matched {filename_pattern!r}"
    assert batch_size % world_size == 0
    local_batch_size = batch_size // world_size
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + rank * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)

########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")

########################################
#              Optimizer               #
########################################

class _XKFACLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, a_buf, s_buf, cnt_buf):
        ctx.save_for_backward(x, weight)
        ctx.a_buf, ctx.s_buf, ctx.cnt_buf = a_buf, s_buf, cnt_buf
        return F.linear(x, weight.type_as(x), bias.type_as(x))

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        with torch.no_grad():
            xs = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].float()
            gs = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE].float()
            nx2 = xs.square().sum(dim=-1, keepdim=True)
            ng2 = gs.square().sum(dim=-1, keepdim=True)
            ax = (ng2 / ng2.mean().clamp_min(1e-30)).pow(XKFAC_ALPHA).clamp_max(5.0).sqrt()
            as_ = (nx2 / nx2.mean().clamp_min(1e-30)).pow(XKFAC_ALPHA).clamp_max(5.0).sqrt()
            xs_b, gs_b = (xs * ax).bfloat16(), (gs * as_).bfloat16()
            ctx.a_buf.add_(torch.matmul(xs_b.mT, xs_b).float())
            ctx.s_buf.add_(torch.matmul(gs_b.mT, gs_b).float())
            ctx.cnt_buf.add_(xs.size(0))
        grad_x = grad_out @ weight.type_as(grad_out)
        go2, x2 = grad_out.reshape(-1, grad_out.size(-1)), x.reshape(-1, x.size(-1))
        return grad_x, (go2.mT @ x2).to(weight.dtype), go2.sum(dim=0).to(weight.dtype), None, None, None

def _xkfac_linear_forward(self, x: Tensor) -> Tensor:
    if self.training:
        return _XKFACLinearFn.apply(x, self.weight, self.bias, self._kfac_a, self._kfac_s, self._kfac_cnt)
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class _HeadXKFACLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, a_buf, cnt_buf):
        ctx.save_for_backward(x, weight)
        ctx.a_buf, ctx.cnt_buf = a_buf, cnt_buf
        return F.linear(x, weight.type_as(x), bias.type_as(x))

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        with torch.no_grad():
            xs = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].float()
            gs = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE]
            ng2 = torch.cat([c.float().square().sum(dim=-1, keepdim=True) for c in gs.split(512, dim=0)], dim=0)
            ax = (ng2 / ng2.mean().clamp_min(1e-30)).pow(XKFAC_ALPHA).clamp_max(5.0).sqrt()
            xs_b = (xs * ax).bfloat16()
            ctx.a_buf.add_(torch.matmul(xs_b.mT, xs_b).float())
            ctx.cnt_buf.add_(xs.size(0))
        grad_x = grad_out @ weight.type_as(grad_out)
        go2, x2 = grad_out.reshape(-1, grad_out.size(-1)), x.reshape(-1, x.size(-1))
        return grad_x, (go2.mT @ x2).to(weight.dtype), go2.sum(dim=0).to(weight.dtype), None, None

def _head_xkfac_forward(self, x: Tensor) -> Tensor:
    if self.training:
        return _HeadXKFACLinearFn.apply(x, self.weight, self.bias, self.weight._head_kfac_a, self.weight._head_kfac_cnt)
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

@torch.no_grad()
def _soap_eigh(mat: Tensor) -> Tensor:
    m = 0.5 * (mat + mat.mT)
    shift = 1e-6 * m.diagonal().mean().clamp_min(1e-20)
    m = m + shift * torch.eye(m.size(0), device=m.device, dtype=m.dtype)
    try:
        _, q = torch.linalg.eigh(m)
    except RuntimeError:
        _, q = torch.linalg.eigh(m.double())
        q = q.float()
    return q.flip(-1).contiguous()

@torch.no_grad()
def _right_polar_blend(upd_full: Tensor, blend: float) -> Tensor:
    gh = upd_full.mT @ upd_full
    gh.diagonal().add_(1e-6 * gh.diagonal().mean().clamp_min(1e-20))
    ev, evec = torch.linalg.eigh(gh)
    up_p = upd_full @ ((evec * ev.clamp_min(1e-20).rsqrt().unsqueeze(0)) @ evec.mT)
    un = upd_full.norm().clamp_min(1e-20)
    up_p.mul_(un / up_p.norm().clamp_min(1e-20))
    up_b = upd_full.lerp(up_p, blend)
    return up_b * (un / up_b.norm().clamp_min(1e-20))

@torch.no_grad()
def _psgd_whiten_pair(direction: Tensor, residual: Tensor, state: dict, lr_psgd: float) -> tuple[Tensor, Tensor]:
    m, n = direction.shape
    if "psgd_ql" not in state:
        state["psgd_ql"] = torch.eye(m, dtype=torch.float32, device=direction.device)
        state["psgd_qr"] = torch.eye(n, dtype=torch.float32, device=direction.device)
    QL, QR = state["psgd_ql"], state["psgd_qr"]
    G = residual.float()
    G = G * ((m * n) ** 0.5 / G.norm().clamp_min(1e-20))
    eye_m = torch.eye(m, dtype=torch.float32, device=direction.device)
    eye_n = torch.eye(n, dtype=torch.float32, device=direction.device)
    V = QL @ G @ QR.mT
    QL_inv = torch.linalg.solve_triangular(QL, eye_m, upper=True)
    QR_inv = torch.linalg.solve_triangular(QR, eye_n, upper=True)
    tr_PR = (QR_inv @ QR_inv.mT).diagonal().sum().clamp_min(1e-20)
    tr_PL = (QL_inv @ QL_inv.mT).diagonal().sum().clamp_min(1e-20)
    A = torch.triu((V @ V.mT) / m - (tr_PR / n) * eye_m)
    B = torch.triu((V.mT @ V) / n - (tr_PL / m) * eye_n)
    QL.sub_((lr_psgd / torch.linalg.matrix_norm(A, ord="fro").clamp_min(1e-12)) * (A @ QL))
    QR.sub_((lr_psgd / torch.linalg.matrix_norm(B, ord="fro").clamp_min(1e-12)) * (B @ QR))
    sc = (QL.diagonal().abs().mean() / QR.diagonal().abs().mean().clamp_min(1e-20)).sqrt()
    QL.div_(sc)
    QR.mul_(sc)
    U = QL.mT @ (QL @ direction.float() @ QR.mT) @ QR
    U = U * (direction.norm() / U.norm().clamp_min(1e-20))
    R = QL.mT @ (QL @ residual.float() @ QR.mT) @ QR
    R = R * (residual.norm() / R.norm().clamp_min(1e-20))
    return U, R

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        A = X @ X.mT
        X = 2 * X + (-1.5 * A + 0.5 * (A @ A)) @ X
    return X.mT if G.size(-2) > G.size(-1) else X

_CANS_INV_SQRT_COEFFS = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
)
_SOFTPLUS_INV_ONE = math.log(math.expm1(1.0))
_READER_KINDS = {"attn.q", "attn.k", "attn.v", "mlp.fc"}
_QK_KINDS = {"attn.q", "attn.k"}

def _max_eig_upper_bound(s: Tensor) -> Tensor:
    d = s.shape[-1]
    mean = s.diagonal(dim1=-2, dim2=-1).sum(-1) / d
    spread = (s.square().sum((-2, -1)) / d - mean * mean).clamp_min(0.0).sqrt()
    return torch.minimum(mean + spread * math.sqrt(max(d - 1, 1)), s.abs().sum(-1).amax(-1))

def _kls_shift(s: Tensor, damping: float) -> Tensor:
    return damping * s.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True) + 1e-30

def inv_sqrt_cans(s: Tensor, damping: float) -> Tensor:
    s = s.float().clone()
    s.diagonal(dim1=-2, dim2=-1).add_(_kls_shift(s, damping))
    bound = (_max_eig_upper_bound(s) * 1.01).clamp_min(1e-30)
    y = s / bound[:, None, None]
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        a, b = _CANS_INV_SQRT_COEFFS[0]
        z = y * b
        z.diagonal(dim1=-2, dim2=-1).add_(a)
        y = torch.baddbmm(y, y, y, beta=a, alpha=b)
        last = len(_CANS_INV_SQRT_COEFFS) - 2
        for k, (a, b) in enumerate(_CANS_INV_SQRT_COEFFS[1:]):
            p = z @ y
            if k < last:
                y = torch.baddbmm(y, y, p, beta=a, alpha=b)
            z = torch.baddbmm(z, p, z, beta=a, alpha=b)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    return (z + z.mT).mul_(0.5 * bound.rsqrt()[:, None, None])

def inv_sqrt_eigh(s: Tensor, damping: float) -> Tensor:
    s = s.float()
    evals, evecs = torch.linalg.eigh(s)
    inv = (evals.clamp_min(0.0) + _kls_shift(s, damping)).rsqrt()
    return (evecs * inv[:, None, :]) @ evecs.mT

def kls_root_ok(roots: Tensor, s: Tensor, damping: float) -> Tensor:
    peak = roots.flatten(1).abs().amax(1)
    limit = 2.0 * _kls_shift(s.float(), damping).squeeze(1).rsqrt()
    return torch.isfinite(roots).flatten(1).all(1) & (peak <= limit)

def functional_neuron_dim(kind: str) -> int:
    return 1 if kind in _READER_KINDS else 0

def normuon(u: Tensor, axis: int, eps: float = 1e-10) -> Tensor:
    return u / (u.pow(2).mean(dim=axis, keepdim=True).sqrt() + eps)

def _head_fiber_coeff(x: Tensor, d: Tensor, eps: float = 1e-8):
    nh = x.size(0) // HEAD_DIM
    xv, dv = x.view(nh, HEAD_DIM, -1), d.view(nh, HEAD_DIM, -1)
    rdims = (1, 2)
    c = (xv * dv).sum(dim=rdims, keepdim=True) / (dv.square().sum(dim=rdims, keepdim=True) + eps)
    return c, xv, dv, rdims

def _cautious_scale(c: Tensor, alpha: float) -> Tensor:
    return torch.where(c < 0, min(0.95, alpha * CAUT_TAN), min(0.95, alpha * max(0.0, 2.0 - CAUT_TAN)))

def neu_rotate(x: Tensor, d: Tensor, d_neu: int, alpha: float, head_fibers: bool, eps: float = 1e-8) -> Tensor:
    if head_fibers:
        c, xv, dv, rdims = _head_fiber_coeff(x, d, eps)
        orig_n = xv.norm(p=2, dim=rdims, keepdim=True)
        yv = xv - _cautious_scale(c, alpha) * c * dv
        return (yv * (orig_n / yv.norm(p=2, dim=rdims, keepdim=True).clamp_min(eps))).reshape_as(x)
    orig_n = x.norm(p=2, dim=d_neu, keepdim=True)
    c = (x * d).sum(dim=d_neu, keepdim=True) / (d.square().sum(dim=d_neu, keepdim=True) + eps)
    y = x - _cautious_scale(c, alpha) * (c * d)
    return y * (orig_n / y.norm(p=2, dim=d_neu, keepdim=True).clamp_min(eps))

def _exact_neuron_tangent_proj(x: Tensor, d: Tensor, d_neu: int, head_fibers: bool, eps: float = 1e-8) -> Tensor:
    if head_fibers and x.size(0) % HEAD_DIM == 0:
        c, xv, dv, _ = _head_fiber_coeff(x, d, eps)
        return (xv - c * dv).reshape_as(x)
    c = (x * d).sum(dim=d_neu, keepdim=True) / (d.square().sum(dim=d_neu, keepdim=True) + eps)
    return x - c * d

@torch.no_grad()
def _init_bires_factors(w_orig: Tensor, rank_r: int, seed_val: int, uid: int) -> tuple[Tensor, Tensor]:
    m, n = w_orig.shape
    gen = torch.Generator(device=w_orig.device)
    gen.manual_seed(max(0, seed_val) * 10007 + 7919 + uid)
    w64 = w_orig.detach().double()
    q_mat, r_qr = torch.linalg.qr(torch.randn(rank_r, rank_r, device=w_orig.device, dtype=torch.float64, generator=gen))
    sgn = torch.sign(torch.diagonal(r_qr))
    q_mat = q_mat * torch.where(sgn == 0, torch.ones_like(sgn), sgn).unsqueeze(0)
    ka = rank_r // 2
    kb = rank_r - ka
    qap, qbp = q_mat[:, :ka], q_mat[:, ka:rank_r]
    ua, _ = torch.linalg.qr(torch.randn(m, ka, device=w_orig.device, dtype=torch.float64, generator=gen), mode="reduced")
    ub, _ = torch.linalg.qr(torch.randn(n, kb, device=w_orig.device, dtype=torch.float64, generator=gen), mode="reduced")
    sig = (w64.norm() / math.sqrt(max(1, min(m, n)))).sqrt()
    a0 = sig * (ua @ qap[:, :ua.size(1)].mT)
    b0 = sig * (qbp[:, :ub.size(1)] @ ub.mT)
    return a0.float().contiguous(), b0.float().contiguous()

def _ratio408(t: float) -> float:
    t_end = 2840.0 if t >= 1400 else 2900.0
    return min(1.0, 3.3169534699576625e-06 / 0.0375 * max(0.0, t_end - t) ** 1.2)

@torch.no_grad()
def _centered_rownorm_grams(e_mat: Tensor) -> tuple[Tensor, Tensor]:
    frob_sq = e_mat.square().sum().clamp_min(1e-30)
    ec = e_mat / e_mat.norm(dim=0, keepdim=True).clamp_min(1e-12)
    er = e_mat / e_mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    gl = ec @ ec.T
    gr_m = er.T @ er
    gl.mul_(frob_sq / gl.diagonal().sum().clamp_min(1e-30))
    gr_m.mul_(frob_sq / gr_m.diagonal().sum().clamp_min(1e-30))
    return gl, gr_m


class MuonHMDKLS(torch.optim.Optimizer):
    """Hidden-matrix optimizer: two-sided MD decoupling + KL-SOAP-Shampoo + Neu-TMuon with coupled
    bilinear residual state W = W_base + BIRES_GAMMA * (A @ B) and cautious tangent fusion."""
    def __init__(self, params, lr: float, bmx_start: int, num_layers: int, seed_val: int = 0):
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        super().__init__(params, dict(lr=lr, mu=MU))
        self.bmx_start = bmx_start
        self.num_layers = num_layers
        self.seed_val = seed_val
        self.iteration = 0
        self.kind: dict[Tensor, str] = {}
        self.depth: dict[Tensor, int] = {}
        self.uid = {p: idx for idx, p in enumerate(params)}
        self.elr = [
            max(ELR_ETA * ((1.0 + t / ELR_TAU) ** (-ELR_ALPHA)) * max(1.0 - t / ELR_END, 0.0), 1e-6)
            for t in range(ELR_LEN)
        ]

    def _elr(self, p: Tensor) -> float:
        depth_mult = math.exp(ELR_DEPTH * (self.depth[p] / (self.num_layers - 1) - 0.5))
        role_mult = ELR_MLP_MULT if self.kind[p].startswith("mlp") else ELR_ATTN_MULT
        return self.elr[min(self.iteration, len(self.elr) - 1)] * depth_mult * role_mult

    def _init_substate(self, mat: Tensor, st: dict, with_md: bool, fside: str | None = None) -> None:
        st["radius"] = mat.detach().float().norm()
        st["momentum"] = torch.zeros_like(mat, dtype=torch.float32)
        if fside is not None:
            st["fside"] = fside
        if with_md:
            for side, n in (("r", mat.size(0)), ("c", mat.size(1))):
                st[f"g{side}_hat"] = torch.full((n,), _SOFTPLUS_INV_ONE, device=mat.device)
                st[f"m{side}"] = torch.zeros(n, device=mat.device)
                st[f"v{side}"] = torch.zeros(n, device=mat.device)
            st["gain_step"] = 0

    def _init_state(self, p: Tensor, state: dict) -> None:
        self._init_substate(p, state, with_md=True)
        wb = p.detach().float().clone()
        a0, b0 = _init_bires_factors(wb, BIRES_RANK, self.seed_val, self.uid[p])
        state["w_base"], state["A"], state["B"] = wb, a0, b0
        st_a, st_b = {}, {}
        self._init_substate(a0, st_a, with_md=False, fside="A")
        self._init_substate(b0, st_b, with_md=False, fside="B")
        state["stA"], state["stB"] = st_a, st_b
        state["prev_w"], state["buf_w"] = wb.clone(), torch.zeros_like(wb)
        state["prev_a"], state["buf_a"] = a0.clone(), torch.zeros_like(a0)
        state["prev_b"], state["buf_b"] = b0.clone(), torch.zeros_like(b0)

    @staticmethod
    def _gains(state: dict) -> tuple[Tensor, Tensor]:
        return F.softplus(state["gr_hat"]), F.softplus(state["gc_hat"])

    @staticmethod
    def _all_gather_group(params: list[Tensor], world_size: int, rank: int) -> None:
        if world_size == 1:
            return
        rem = len(params) % world_size
        params_pad = params + ([torch.empty_like(params[-1])] * (world_size - rem) if rem else [])
        for base_i in range(0, len(params), world_size):
            dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])

    @torch.no_grad()
    def eman_before_forward(self, lr_ratio: float, it: int, prefill: int, end: int) -> None:
        if not (prefill < it + 1 and it < end):
            return
        alpha = EMAN_LOOK * lr_ratio
        for group in self.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                if i % world_size == rank:
                    st = self.state[p]
                    if "w_base" in st:
                        st["w_base"].add_(st["buf_w"], alpha=alpha)
                        st["A"].add_(st["buf_a"], alpha=alpha)
                        st["B"].add_(st["buf_b"], alpha=alpha)
                        p.copy_(torch.addmm(st["w_base"], st["A"], st["B"], alpha=BIRES_GAMMA))
            self._all_gather_group(params, world_size, rank)

    @torch.no_grad()
    def eman_after_step(self, ema: float) -> None:
        one_minus_ema = 1.0 - ema
        for group in self.param_groups:
            for i, p in enumerate(group["params"]):
                if i % world_size == rank:
                    st = self.state[p]
                    if "w_base" in st:
                        for cur_k, prev_k, buf_k in (("w_base", "prev_w", "buf_w"), ("A", "prev_a", "buf_a"), ("B", "prev_b", "buf_b")):
                            st[buf_k].lerp_(st[cur_k] - st[prev_k], one_minus_ema)
                            st[prev_k].copy_(st[cur_k])

    def _kls_observe(self, state: dict, g: Tensor, kfac_s=None, kfac_a=None) -> None:
        b = KLS_BETA_COOL if self.iteration >= KFAC_START else KLS_BETA
        if state.get("fside") is None:
            g_prev = state.get("ess_prev")
            if g_prev is not None:
                rho = (g * g_prev).sum() / (g.norm() * g_prev.norm()).clamp_min(1e-20)
                q = rho.square().clamp(0.0, 1.0 - 1e-6)
                if "ess_qbar" not in state:
                    state["ess_qbar"] = q.clone()
                else:
                    state["ess_qbar"].lerp_(q, 0.05)
                if self.iteration < 1000:
                    state["ess_qref"] = state["ess_qbar"].clone()
                elif "ess_qref" in state:
                    b0 = 0.90
                    qr, qb = state["ess_qref"], state["ess_qbar"]
                    K = (1.0 + b0) * (1.0 - qr * b0) / ((1.0 - b0) * (1.0 + qr * b0))
                    Km1 = (K - 1.0).clamp_min(1e-12)
                    a_ess = (1.0 + K) * (1.0 - qb)
                    b = (2.0 * Km1 / (a_ess + (a_ess.square() + 4.0 * qb * Km1.square()).sqrt()).clamp_min(1e-20)).clamp(0.80, 0.98)
            state["ess_prev"] = g.detach().clone()
        re_s = state.pop("res_e_soap", None)
        m, n = g.shape
        if "sa" not in state:
            frob_sq = g.square().sum().clamp_min(1e-30)
            factors = []
            for gram, rows, cols in ((g @ g.T, m, n), (g.T @ g, n, m)):
                gram.mul_(torch.sqrt(rows / (cols * frob_sq)))
                gram.diagonal().add_(gram.norm() / math.sqrt(rows) + 1e-12)
                factors.append(gram)
            state["sa"], state["sb"] = factors
            state["pa"], state["pb"] = torch.zeros_like(factors[0]), torch.zeros_like(factors[1])
            return
        g_pb, pa_g = g @ state["pb"], state["pa"] @ g
        if re_s is not None:
            e_pb, pa_e = re_s @ state["pb"], state["pa"] @ re_s
            ec_pb = e_pb / e_pb.norm(dim=0, keepdim=True).clamp_min(1e-12)
            er_pa = pa_e / pa_e.norm(dim=1, keepdim=True).clamp_min(1e-12)
            gl_e = (ec_pb @ ec_pb.T) * (g_pb.square().sum() / ec_pb.square().sum().clamp_min(1e-30))
            gr_e = (er_pa.T @ er_pa) * (pa_g.square().sum() / er_pa.square().sum().clamp_min(1e-30))
            cres_pair = {"sa": gl_e / max(n, 1), "sb": gr_e / max(m, 1)}
        else:
            cres_pair = None
        for key, x, scale, kf in (("sa", g_pb, n, kfac_s), ("sb", pa_g.T, m, kfac_a)):
            factor = state[key]
            cov = cres_pair[key] if cres_pair is not None else (x @ x.T) / scale
            if kf is not None and KFAC_KLS_BLEND > 0.0 and bool(torch.isfinite(kf).all()):
                kf_s = 0.5 * (kf + kf.mT)
                cov = cov.lerp(kf_s * (cov.diagonal().sum().clamp_min(1e-20) / kf_s.diagonal().sum().clamp_min(1e-20)), KFAC_KLS_BLEND)
            new = factor * b + cov * (1.0 - b)
            new = 0.5 * (new + new.T)
            factor.copy_(torch.where(torch.isfinite(new).all(), new, factor))
        sa, sb = state["sa"], state["sb"]
        ratio = sb.diagonal().mean().double() / sa.diagonal().mean().double().clamp_min(1e-300)
        ok = (ratio > 0) & torch.isfinite(ratio)
        c = torch.pow(4.0, torch.where(ok, torch.round(torch.log2(ratio) / 4.0), 0.0).clamp(-63.0, 63.0)).float()
        sa.mul_(c)
        sb.div_(c)

    def _kls_prepare(self, states: list[dict]) -> None:
        by_key: dict[tuple[int, float], list[tuple[dict, str, str]]] = {}
        for st in states:
            fside = st.get("fside")
            for s_key, p_key in (("sa", "pa"), ("sb", "pb")):
                is_inner = (fside == "A" and s_key == "sb") or (fside == "B" and s_key == "sa")
                dmp = BIRES_KLS_DAMP if is_inner else KLS_DAMPING
                by_key.setdefault((st[s_key].shape[0], dmp), []).append((st, s_key, p_key))
        for (_, dmp), items in by_key.items():
            for at in range(0, len(items), 32):
                chunk = items[at:at + 32]
                s = torch.stack([st[s_key] for st, s_key, _ in chunk])
                roots = inv_sqrt_cans(s, dmp)
                ok = kls_root_ok(roots, s, dmp)
                if not bool(ok.all()):
                    bad = (~ok).nonzero().flatten()
                    roots[bad] = inv_sqrt_eigh(s[bad], dmp)
                    ok = torch.isfinite(roots).flatten(1).all(1)
                for k, (st, _, p_key) in enumerate(chunk):
                    st[p_key].copy_(torch.where(ok[k], roots[k], st[p_key]))

    def _soap_stats(self, state: dict, g: Tensor, kfac_s=None, kfac_a=None) -> None:
        b1 = SOAP_BETA_COOL if self.iteration >= KFAC_START else SOAP_BETA
        if "soap_l" not in state:
            m, n = g.shape
            state["soap_l"], state["soap_r"] = g.new_zeros(m, m), g.new_zeros(n, n)
            state["soap_v"] = torch.zeros_like(g)
            state["soap_step"] = 0
        if "res_e" in state:
            gg_l, gg_r = _centered_rownorm_grams(state["res_e"])
        else:
            gg_l, gg_r = g @ g.T, g.T @ g
        if kfac_s is not None and KFAC_SOAP_BLEND > 0.0 and bool(torch.isfinite(kfac_s).all()):
            ks = 0.5 * (kfac_s + kfac_s.mT)
            gg_l = gg_l.lerp(ks * (gg_l.diagonal().sum().clamp_min(1e-20) / ks.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
        if kfac_a is not None and KFAC_SOAP_BLEND > 0.0 and bool(torch.isfinite(kfac_a).all()):
            ka = 0.5 * (kfac_a + kfac_a.mT)
            gg_r = gg_r.lerp(ka * (gg_r.diagonal().sum().clamp_min(1e-20) / ka.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
        state["soap_l"].lerp_(gg_l, 1.0 - b1)
        state["soap_r"].lerp_(gg_r, 1.0 - b1)
        if "soap_ql" not in state:
            for factor_key, basis_key in (("soap_l", "soap_ql"), ("soap_r", "soap_qr")):
                _, evecs = torch.linalg.eigh(state[factor_key].double())
                state[basis_key] = evecs.flip(-1).float().contiguous()
        else:
            eigh_every = BIRES_EIGH_EVERY if state.get("fside") in ("A", "B") else SOAP_EXACT_EIGH_EVERY
            do_exact = (eigh_every > 0 and self.iteration >= SOAP_EXACT_EIGH_START
                        and self.iteration % eigh_every == 0)
            do_qr = (self.iteration % SOAP_REFRESH == 0)
            changed_v = False
            for factor_key, basis_key, dim in (("soap_l", "soap_ql", 0), ("soap_r", "soap_qr", 1)):
                factor, basis = state[factor_key], state[basis_key]
                if do_exact and factor.size(0) <= SOAP_EXACT_EIGH_MAX_DIM:
                    new = _soap_eigh(factor)
                    r = basis.T @ new
                    if dim == 0:
                        state["soap_v"] = (r * r).T @ state["soap_v"]
                    else:
                        state["soap_v"] = state["soap_v"] @ (r * r)
                    state[basis_key] = new
                    changed_v = True
                elif do_qr:
                    order = torch.argsort((basis * (factor @ basis)).sum(0), descending=True)
                    state["soap_v"] = state["soap_v"].index_select(dim, order)
                    state[basis_key] = torch.linalg.qr(factor @ basis[:, order]).Q.contiguous()
            if changed_v:
                state["soap_v"].clamp_min_(0.0)
        rotated = state["soap_ql"].T @ g @ state["soap_qr"]
        if SOAP_V_RES_E > 0.0 and "res_e" in state:
            rotated_e = state["soap_ql"].T @ state["res_e"] @ state["soap_qr"]
            state["soap_v"].mul_(SOAP_BETA2)
            state["soap_v"].addcmul_(rotated, rotated, value=(1.0 - SOAP_V_RES_E) * (1.0 - SOAP_BETA2))
            state["soap_v"].addcmul_(rotated_e, rotated_e, value=SOAP_V_RES_E * (1.0 - SOAP_BETA2))
        else:
            state["soap_v"].mul_(SOAP_BETA2).addcmul_(rotated, rotated, value=1.0 - SOAP_BETA2)
        state["soap_step"] += 1

    @staticmethod
    def _soap_apply(state: dict, x: Tensor) -> Tensor:
        ql, qr = state["soap_ql"], state["soap_qr"]
        denom = (state["soap_v"] / (1.0 - SOAP_BETA2 ** state["soap_step"])).sqrt_()
        denom.add_(denom.square().mean().sqrt().clamp_min(1e-30), alpha=SOAP_EPS)
        return ql @ ((ql.T @ x.float() @ qr) / denom) @ qr.T

    @staticmethod
    def _anneal(state: dict, u: Tensor, lr_ratio: float) -> Tensor:
        ratio = min(max(lr_ratio, ANNEAL_FLOOR), 1.0)
        if ratio >= 1.0:
            return u
        ql, qr = state["soap_ql"], state["soap_qr"]
        fl, fr = state["soap_l"], state["soap_r"]
        logs = []
        for factor, basis in zip((fl, fr), (ql, qr)):
            eig = (basis * (factor @ basis)).sum(0)
            logs.append(eig.clamp_min(eig.max().clamp_min(1e-30) * 1e-12).log())
        score = logs[0][:, None] + logs[1][None, :]
        score = ((score - score.mean()) / score.std(unbiased=False).clamp_min(1e-12)).clamp_(-ANNEAL_CLIP, ANNEAL_CLIP)
        annealed = ql @ ((ql.T @ u @ qr) * torch.exp(score * (ANNEAL * math.log(ratio)))) @ qr.T
        return annealed * (u.norm() / annealed.norm().clamp_min(1e-30))

    def _momentum(self, state: dict, g: Tensor, mu: float, d: Tensor, d_neu: int, head_fibers: bool) -> Tensor:
        buf = state["momentum"]
        if self.iteration >= self.bmx_start:
            if "slow" not in state:
                buf.lerp_(g, 1 - mu)
                state["slow"] = buf.clone()
                return g.lerp(buf, mu)
            buf.lerp_(g, 1 - BMX_FAST)
            state["slow"].lerp_(g, 1 - BMX_SLOW)
            return g.lerp(torch.lerp(neu_rotate(state["slow"], d, d_neu, SLOW_TAN, head_fibers), buf, BMX_W), mu)
        buf.lerp_(g, 1 - mu)
        return g.lerp(buf, mu)

    @staticmethod
    def _gain_step(state: dict, side: str, grad: Tensor, lr: float) -> None:
        b1, b2 = GAIN_BETAS
        hat, m, v = state[f"g{side}_hat"], state[f"m{side}"], state[f"v{side}"]
        t = state["gain_step"]
        grad = grad * torch.sigmoid(hat)
        m.mul_(b1).add_(grad, alpha=1 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        hat.addcdiv_(m / (1 - b1 ** t), (v / (1 - b2 ** t)).sqrt().add_(1e-10), value=-lr)

    def _tan_mult(self, p: Tensor) -> float:
        tan_dmult = max(0.0, 1.0 + TAN_DEPTH * (2.0 * self.depth[p] / max(1, self.num_layers - 1) - 1.0))
        prog = min(1.0, max(0.0, (self.iteration - TAN_COOL_START) / float(TAN_COOL)))
        return tan_dmult * (1.30 - 0.80 * prog)

    def _core_tan_rad(
        self, state: dict, D: Tensor, M: Tensor, d_neu: int, head_fibers: bool,
        p_owner: Tensor, group_lr: float, elr_mult: float, rad_mult: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        tan_mult = self._tan_mult(p_owner)
        M_in = neu_rotate(M, D, d_neu, PRE_TAN * tan_mult, head_fibers)
        if self.iteration >= KLS_START:
            pa = state["pa"] / state["pa"].norm().clamp_min(1e-30)
            pb = state["pb"] / state["pb"].norm().clamp_min(1e-30)
            m_soap = state.pop("_psgd_M_soap") if ("_psgd_M_soap" in state) else self._soap_apply(state, M_in)
            u = pa @ m_soap @ pb
            if not bool(torch.isfinite(u).all()):
                u = zeropower_via_newtonschulz5(M_in).float()
        else:
            u = zeropower_via_newtonschulz5(M_in).float()

        if self.iteration >= ANNEAL_START:
            u = self._anneal(state, u, _ratio408(self.iteration * 2900 / len(self.elr)))
        u = normuon(u, axis=d_neu)
        u = neu_rotate(u, D, d_neu, POST_SR * tan_mult, head_fibers)
        r_row = D.norm(dim=d_neu, keepdim=True)
        s_row = u.norm(dim=d_neu, keepdim=True).clamp_min(1e-8)
        u = u * torch.clamp(ROWFLOOR * (u.norm() / D.norm().clamp_min(1e-8)) * r_row / s_row, min=1.0)

        d_norm = D.norm().clamp_min(1e-8)
        coeff = (u * D).sum() / d_norm.square()
        brake = torch.where(coeff < 0, RADIAL, 1.0)
        ns = min(0.95, max(0.05, NEU_SPLIT * (1.0 + 0.5 * TAN_DEPTH * (2.0 * self.depth[p_owner] / max(1, self.num_layers - 1) - 1.0))))
        if head_fibers and u.size(0) % HEAD_DIM == 0:
            c_f, _, dv_f, _ = _head_fiber_coeff(u, D)
            u_slice_raw = (c_f * dv_f).reshape_as(D)
            u_slice_brk = (torch.where(c_f < 0, RADIAL, 1.0) * c_f * dv_f).reshape_as(D)
        else:
            c_slice = (u * D).sum(dim=d_neu, keepdim=True) / (D.square().sum(dim=d_neu, keepdim=True) + 1e-8)
            u_slice_raw = c_slice * D
            u_slice_brk = torch.where(c_slice < 0, RADIAL, 1.0) * c_slice * D
        u_rad_raw = (1.0 - ns) * coeff * D + ns * u_slice_raw
        u_r = (1.0 - ns) * brake * coeff * D + ns * u_slice_brk
        u = u - u_rad_raw + u_r

        u_norm = u.norm().clamp_min(1e-8)
        s_t = (self._elr(p_owner) * elr_mult) * d_norm / u_norm
        s_r = (group_lr * d_norm / u_norm) * rad_mult
        radius = (d_norm * (1.0 - s_r * ((u_r * D).sum() / d_norm.square()))).clamp_min(1e-8)
        return (u - u_r) * s_t, u_r * s_r, radius

    @torch.no_grad()
    def step(self, lr_ratio: float):
        for group in self.param_groups:
            params = group["params"]
            owned = [p for i, p in enumerate(params) if i % world_size == rank]
            work, kls_states = [], []
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                for p in owned:
                    state = self.state[p]
                    if len(state) == 0:
                        self._init_state(p, state)
                    G = p.grad.float()
                    gr, gc = self._gains(state)
                    D = state["w_base"] / gr[:, None] / gc[None, :]
                    DG = D * G
                    gain_grads = ((DG * gc[None, :]).sum(1), (DG * gr[:, None]).sum(0))
                    G_dir = gr[:, None] * G * gc[None, :]
                    kind = self.kind[p]
                    d_neu = functional_neuron_dim(kind)
                    head_fibers = kind in _QK_KINDS
                    kfac_s = kfac_a = None
                    if self.iteration >= KFAC_START and getattr(p, "_kfac_cnt", None) is not None:
                        cnt = p._kfac_cnt.clamp_min(1.0)
                        kfac_s = gr[:, None] * (p._kfac_s / cnt) * gr[None, :]
                        kfac_a = gc[:, None] * (p._kfac_a / cnt) * gc[None, :]
                    if self.iteration > 0:
                        state["res_e"] = G_dir - state["momentum"]
                    self._soap_stats(state, G_dir, kfac_s=kfac_s, kfac_a=kfac_a)
                    if "res_e" in state:
                        state["res_e_soap"] = self._soap_apply(state, state.pop("res_e"))
                    M = self._momentum(state, G_dir, group["mu"], D, d_neu, head_fibers)
                    g_soap_w = self._soap_apply(state, G_dir)
                    if self.iteration >= KFAC_START:
                        state["_psgd_M_soap"], g_soap_w = _psgd_whiten_pair(
                            self._soap_apply(state, neu_rotate(M, D, d_neu, PRE_TAN * self._tan_mult(p), head_fibers)),
                            g_soap_w, state, PSGD_COOL,
                        )
                    self._kls_observe(state, g_soap_w, kfac_s=kfac_s, kfac_a=kfac_a)

                    DA, DB = state["A"], state["B"]
                    stA, stB = state["stA"], state["stB"]
                    G_A, G_B = BIRES_GAMMA * (G @ DB.T), BIRES_GAMMA * (DA.T @ G)
                    if self.iteration > 0:
                        stA["res_e"] = G_A - stA["momentum"]
                        stB["res_e"] = G_B - stB["momentum"]
                    self._soap_stats(stA, G_A)
                    if "res_e" in stA:
                        stA["res_e_soap"] = self._soap_apply(stA, stA.pop("res_e"))
                    M_A = self._momentum(stA, G_A, group["mu"], DA, 1, head_fibers)
                    self._kls_observe(stA, self._soap_apply(stA, G_A))
                    self._soap_stats(stB, G_B)
                    if "res_e" in stB:
                        stB["res_e_soap"] = self._soap_apply(stB, stB.pop("res_e"))
                    M_B = self._momentum(stB, G_B, group["mu"], DB, 0, False)
                    self._kls_observe(stB, self._soap_apply(stB, G_B))
                    kls_states.extend((state, stA, stB))
                    work.append((p, state, D, M, gain_grads, d_neu, head_fibers, M_A, M_B))

                if kls_states:
                    self._kls_prepare(kls_states)

                for p, state, D, M, gain_grads, d_neu, head_fibers, M_A, M_B in work:
                    DA, DB = state["A"], state["B"]
                    gr, gc = self._gains(state)
                    tanW, radW, radiusW = self._core_tan_rad(state, D, M, d_neu, head_fibers, p, group["lr"], 1.0, 1.0)
                    tanA, radA, radiusA = self._core_tan_rad(state["stA"], DA, M_A, 1, head_fibers, p, group["lr"], BIRES_ELR, BIRES_RAD)
                    tanB, radB, radiusB = self._core_tan_rad(state["stB"], DB, M_B, 0, False, p, group["lr"], BIRES_ELR, BIRES_RAD)

                    W_tot = state["w_base"] + BIRES_GAMMA * (DA @ DB)
                    v_W = gr[:, None] * tanW * gc[None, :]
                    v_AB = BIRES_GAMMA * (tanA @ DB + DA @ tanB)
                    if CAUT_FUSE > 0.0:
                        tw_n = tanW.norm().clamp_min(1e-8)
                        v_W_c = torch.where((v_W * v_AB) < 0, v_W * (1.0 - CAUT_FUSE) - BIRES_CAUT_AB * v_AB, v_W)
                        tw_cp = _exact_neuron_tangent_proj(v_W_c / (gr[:, None] * gc[None, :]).clamp_min(1e-8), D, d_neu, head_fibers)
                        tanW = tw_cp * (tw_n / tw_cp.norm().clamp_min(1e-8))
                        v_W = gr[:, None] * tanW * gc[None, :]
                    v_tot = v_W + v_AB
                    wt_n = W_tot.norm().clamp_min(1e-8)
                    v_tan = v_tot - ((v_tot * W_tot).sum() / wt_n.square()) * W_tot
                    cal_r = ((self._elr(p) * wt_n) / v_tan.norm().clamp_min(1e-8)).clamp(0.2, 5.0)
                    tanW, tanA, tanB = tanW * cal_r, tanA * cal_r, tanB * cal_r

                    cwd_mult = CWD
                    if self.kind[p].startswith("mlp"):
                        d_rel = self.depth[p] / max(1, self.num_layers - 1)
                        cwd_mult *= CWD_MLP_MULT * (1.0 + CWD_DEPTH_TILT * (2.0 * d_rel - 1.0))
                    else:
                        cwd_mult *= CWD_ATTN_MULT
                    for mat, t_vec, r_vec, rad_t, cwd_v in (
                        (DA, tanA, radA, radiusA, cwd_mult * BIRES_CWD_MULT),
                        (DB, tanB, radB, radiusB, cwd_mult * BIRES_CWD_MULT),
                        (D, tanW, radW, radiusW, cwd_mult),
                    ):
                        u_tot = t_vec + r_vec
                        shr = (u_tot * mat > 0).float()
                        mat.sub_(u_tot)
                        mat.mul_(rad_t / mat.norm().clamp_min(1e-8))
                        mat.mul_(1.0 - group["lr"] * cwd_v * shr)

                    state["gain_step"] += 1
                    glr = GLR * lr_ratio
                    if GLR_COOL_START >= 0 and self.iteration >= GLR_COOL_START:
                        glr *= GLR_COOL_MULT
                    self._gain_step(state, "r", gain_grads[0], glr * GLR_R_MULT)
                    self._gain_step(state, "c", gain_grads[1], glr * GLR_C_MULT)
                    gr, gc = self._gains(state)
                    state["w_base"].copy_(gr[:, None] * D * gc[None, :])
                    p.copy_(torch.addmm(state["w_base"], DA, DB, alpha=BIRES_GAMMA))
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            self._all_gather_group(params, world_size, rank)
        self.iteration += 1


class AuxAdamW(torch.optim.Optimizer):
    """Unfused AdamW with FP32 master weights, eigen-Adam, Nesterov lookahead, cautious WD,
    cooldown right-polar update blending, and two-sided softplus MD gain decoupling."""
    def __init__(self, params, lr: float, betas: tuple[float, float], eps: float = AUX_EPS, weight_decay: float = 0.0):
        super().__init__(
            params,
            dict(
                lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                master_from=None, eig_from=None, eig_every=8, eig_beta=0.95,
                polar_from=None, polar_blend=0.0, eig_cool_every=None, row_norm_eig=False,
            ),
        )
        self.step_count = 0

    @staticmethod
    def _eigbasis(C: Tensor) -> Tensor:
        _, Q = torch.linalg.eigh(C.double())
        return Q.flip(1).float()

    @torch.no_grad()
    def step(self):
        t = self.step_count
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"], state["v"] = torch.zeros_like(p), torch.zeros_like(p)
                g = p.grad
                if group["master_from"] is not None and t >= group["master_from"] and "master" not in state:
                    state["master"] = p.detach().float().clone()
                    state["m"], state["v"] = state["m"].float(), state["v"].float()
                if "master" in state:
                    g, target = g.float(), state["master"]
                else:
                    target = p
                use_head_md = group.get("head_md_from") is not None and t >= group["head_md_from"]
                if use_head_md:
                    if "md_gr_hat" not in state:
                        for side, n in (("r", p.size(0)), ("c", p.size(1))):
                            state[f"md_g{side}_hat"] = torch.full((n,), _SOFTPLUS_INV_ONE, device=p.device)
                            state[f"md_m{side}"] = torch.zeros(n, device=p.device)
                            state[f"md_v{side}"] = torch.zeros(n, device=p.device)
                        state["md_step"] = 0
                    md_gr, md_gc = F.softplus(state["md_gr_hat"]), F.softplus(state["md_gc_hat"])
                    md_D = target.float() / md_gr[:, None] / md_gc[None, :]
                    md_G = g.float()
                    md_DG = md_D * md_G
                    md_grad_r, md_grad_c = (md_DG * md_gc[None, :]).sum(1), (md_DG * md_gr[:, None]).sum(0)
                    g = md_gr[:, None] * md_G * md_gc[None, :]
                use_eig = group["eig_from"] is not None and t >= group["eig_from"]
                if use_eig:
                    g = g.float()
                    if group.get("row_norm_eig", False):
                        rn = g.norm(dim=1, keepdim=True)
                        act = rn > 1e-12
                        g_unit = torch.where(act, g / rn.clamp_min(1e-12), torch.zeros_like(g))
                        C_batch = (g_unit.T @ g_unit) / act.sum().float().clamp_min(1.0)
                    else:
                        C_batch = g.T @ g / g.size(0)
                    if HEAD_KFAC_BLEND > 0.0 and getattr(p, "_head_kfac_cnt", None) is not None and p._head_kfac_cnt.item() > 0:
                        hk = p._head_kfac_a / p._head_kfac_cnt.clamp_min(1.0)
                        if use_head_md:
                            hk = md_gc[:, None] * hk * md_gc[None, :]
                        hk = 0.5 * (hk + hk.mT)
                        if bool(torch.isfinite(hk).all()):
                            C_batch = C_batch.lerp(hk * (C_batch.diagonal().sum().clamp_min(1e-20) / hk.diagonal().sum().clamp_min(1e-20)), HEAD_KFAC_BLEND)
                    if "C" not in state:
                        state["C"] = C_batch
                        Q = state["Q"] = self._eigbasis(C_batch)
                        state["m"] = state["m"].float() @ Q
                        state["v"] = state["v"].float() @ (Q * Q)
                    else:
                        state["C"].lerp_(C_batch, 1 - group["eig_beta"])
                        eff_every = group["eig_cool_every"] if (group["eig_cool_every"] is not None and group["polar_from"] is not None and t >= group["polar_from"]) else group["eig_every"]
                        if (t - group["eig_from"]) % eff_every == 0:
                            Q_new = self._eigbasis(state["C"])
                            R = state["Q"].T @ Q_new
                            state["m"] = state["m"] @ R
                            state["v"] = (state["v"] @ (R * R)).clamp_min_(0)
                            state["Q"] = Q_new
                    g = g @ state["Q"]
                state["step"] += 1
                bc1, bc2 = 1 - beta1 ** state["step"], 1 - beta2 ** state["step"]
                state["m"].lerp_(g, 1 - beta1)
                state["v"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
                m_eff = g.float().lerp(state["m"].float() / bc1, beta1)
                update = m_eff / (state["v"].float().sqrt() / math.sqrt(bc2) + group["eps"])
                if use_eig:
                    update = update @ state["Q"].T
                if group["polar_from"] is not None and t >= group["polar_from"] and group["polar_blend"] > 0.0:
                    update = _right_polar_blend(update, group["polar_blend"])
                if use_head_md:
                    shr_h = (update * md_D > 0).float()
                    md_D.mul_(1.0 - group["lr"] * group["weight_decay"] * AUX_CWD_MULT * shr_h)
                    md_D.add_(update, alpha=-group["lr"])
                    state["md_step"] += 1
                    b1g, b2g = GAIN_BETAS
                    lr_rat_h = group["lr"] / group["initial_lr"]
                    for side, g_s, glr_base in (("r", md_grad_r, HEAD_MD_GLR_R), ("c", md_grad_c, HEAD_MD_GLR_C)):
                        hat, ms, vs = state[f"md_g{side}_hat"], state[f"md_m{side}"], state[f"md_v{side}"]
                        g_s = g_s * torch.sigmoid(hat)
                        ms.mul_(b1g).add_(g_s, alpha=1 - b1g)
                        vs.mul_(b2g).addcmul_(g_s, g_s, value=1 - b2g)
                        hat.addcdiv_(ms / (1 - b1g ** state["md_step"]), (vs / (1 - b2g ** state["md_step"])).sqrt().add_(1e-10), value=-glr_base * lr_rat_h)
                    md_gr, md_gc = F.softplus(state["md_gr_hat"]), F.softplus(state["md_gc_hat"])
                    target.copy_((md_gr[:, None] * md_D * md_gc[None, :]).to(target.dtype))
                else:
                    shr_e = (update * target.float() > 0).to(target.dtype)
                    target.mul_(1.0 - group["lr"] * group["weight_decay"] * AUX_CWD_MULT * shr_e)
                    target.add_(update.to(target.dtype), alpha=-group["lr"])
                if target is not p:
                    p.copy_(target)
        self.step_count += 1


class EMANesterov:
    """EMA-Nesterov wrapper on auxiliary parameters, delegating hidden-matrix factor lookahead to MuonHMDKLS."""
    def __init__(self, params, lookahead: float, ema: float, prefill: int, end: int, muon_opt: MuonHMDKLS):
        self.muon_opt = muon_opt
        mset = {p for grp in muon_opt.param_groups for p in grp["params"]}
        self.params = [p for p in params if p not in mset]
        self.lookahead, self.ema, self.prefill, self.end = lookahead, ema, prefill, end
        self.prev = [p.detach().clone() for p in self.params]
        self.buf = [torch.zeros_like(p) for p in self.params]
        self.it = 0

    @torch.no_grad()
    def before_forward(self, lr_ratio: float) -> None:
        if self.prefill < self.it + 1 and self.it < self.end:
            for p, b in zip(self.params, self.buf):
                p.add_(b, alpha=self.lookahead * lr_ratio)
        self.muon_opt.eman_before_forward(lr_ratio, self.it, self.prefill, self.end)

    @torch.no_grad()
    def after_step(self) -> None:
        for p, prev, b in zip(self.params, self.prev, self.buf):
            b.lerp_(p - prev, 1 - self.ema)
            prev.copy_(p)
        self.muon_opt.eman_after_step(self.ema)
        self.it += 1


class OnlineProcrustesPPMI:
    """Strictly-online harmonic co-occurrence + Shifted-PPMI SVD + Frequency-Weighted Procrustes."""
    def __init__(self, vocab_size: int, window: int = 5, device: torch.device | str = "cpu") -> None:
        self.vocab_size = int(vocab_size)
        self.window = int(window)
        self.device = torch.device(device)
        self.C_flat: Tensor | None = torch.zeros(
            self.vocab_size * self.vocab_size, dtype=torch.float32, device=self.device
        )
        self.tokens_seen = 0
        self.steps_seen = 0

    @torch.no_grad()
    def accumulate_batch(self, token_ids: Tensor) -> None:
        assert self.C_flat is not None, "Accumulator already finalized/freed"
        seqs = token_ids.to(device=self.device, dtype=torch.int64)
        seqs = seqs.unsqueeze(0) if seqs.ndim == 1 else seqs.reshape(-1, seqs.size(-1))
        seq_len, V = int(seqs.size(1)), self.vocab_size
        for d in range(1, min(self.window + 1, seq_len)):
            a, b = seqs[:, :-d].reshape(-1), seqs[:, d:].reshape(-1)
            if a.numel() == 0:
                continue
            uniq, cnt = torch.unique(a * V + b, return_counts=True)
            self.C_flat.index_add_(0, uniq, cnt.to(torch.float32).mul_(1.0 / float(d)))
        self.tokens_seen += int(seqs.numel())
        self.steps_seen += 1

    @torch.no_grad()
    def reduce_ddp_to_rank0(self) -> None:
        if self.C_flat is not None and USE_DDP:
            dist.reduce(self.C_flat, dst=0, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def free(self) -> None:
        self.C_flat = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def build_ppmi_unit_and_counts(
        self, *, dim: int, shift: float = 1.0, power: float = 0.5,
        oversampling: int = 32, n_iter: int = 4, seed: int = 42, block: int = 4096,
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        assert self.C_flat is not None, "Accumulator already freed"
        t0 = time.perf_counter()
        V = self.vocab_size
        C = self.C_flat.view(V, V)
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            diag = C[i0:i1, i0:i1]
            C[i0:i1, i0:i1] = diag + diag.T
            for j0 in range(i1, V, block):
                j1 = min(V, j0 + block)
                sym = C[i0:i1, j0:j1] + C[j0:j1, i0:i1].T
                C[i0:i1, j0:j1] = sym
                C[j0:j1, i0:i1] = sym.T

        row_sums = C.sum(dim=1, dtype=torch.float64)
        Z = float(row_sums.sum().item())
        if Z <= 0.0:
            raise RuntimeError("Online co-occurrence matrix is empty (Z=0)")
        nz_rows = int((row_sums > 0.0).sum().item())
        log_Z_minus_shift = float(math.log(Z) - math.log(shift))
        log_c = torch.where(row_sums > 0.0, torch.log(row_sums.clamp_min(1e-30)), torch.zeros_like(row_sums)).to(torch.float32)

        nnz_ppmi = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            B = C[i0:i1]
            nz = B > 0.0
            vals = torch.where(nz, torch.log(B.clamp_min(1e-30)) + log_Z_minus_shift - log_c[i0:i1, None] - log_c[None, :], torch.zeros_like(B))
            vals.clamp_min_(0.0)
            C[i0:i1] = vals
            nnz_ppmi += int((vals > 0.0).sum().item())
        dt_ppmi = time.perf_counter() - t0

        t_svd = time.perf_counter()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if self.device.type == "cuda" else False
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            r = min(V, dim + oversampling)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            Omega = torch.randn((V, r), generator=gen, dtype=torch.float32, device=self.device)
            Q, _ = torch.linalg.qr(C @ Omega, mode="reduced")
            for _ in range(n_iter):
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
            Ub, S, _ = torch.linalg.svd((C @ Q).T, full_matrices=False)
            U = (Q @ Ub[:, :dim]).to(torch.float32)
            S = S[:dim].to(torch.float32)
        finally:
            if self.device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        dt_svd = time.perf_counter() - t_svd
        del C
        self.free()

        E = U * (S.unsqueeze(0) ** float(power))
        raw_norms = E.norm(dim=1)
        dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)
        active = ~dead_mask
        E_unit = torch.zeros((V, dim), dtype=torch.float32, device=self.device)
        E_unit[active] = E[active] / raw_norms[active].unsqueeze(1).clamp_min(1e-12)
        meta = {
            "tokens_local_accum": self.tokens_seen, "steps_accum": self.steps_seen,
            "active_rows": nz_rows, "dead_rows": int(dead_mask.sum().item()), "nnz_ppmi": nnz_ppmi,
            "sv0": round(float(S[0].item()), 4), "sv_last": round(float(S[-1].item()), 4),
            "ppmi_time_s": round(dt_ppmi, 3), "svd_time_s": round(dt_svd, 3),
        }
        return E_unit, dead_mask, row_sums, meta

    @staticmethod
    @torch.no_grad()
    def procrustes_align_weight(
        E_unit: Tensor, W_curr: Tensor, dead_mask: Tensor, token_counts: Tensor,
        *, alpha: float = 1.0, weight_mode: str = "sqrt_count", scale_mode: str = "global",
    ) -> tuple[Tensor, dict]:
        W = W_curr.detach().float()
        V, D = W.shape
        active = ~dead_mask
        n_act = int(active.sum().item())
        rms_curr = float(W.double().square().mean().sqrt().item())
        E_scaled = torch.zeros_like(W)
        if scale_mode == "global":
            E_scaled[active] = E_unit[active] * (rms_curr * math.sqrt(float(D)))
        elif scale_mode == "row":
            E_scaled[active] = E_unit[active] * W[active].norm(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        cnt_act = token_counts[active].double().clamp_min(0.0)
        mean_cnt = max(float(cnt_act.mean().item()), 1e-12)
        top_idx = torch.topk(cnt_act, k=min(2048, n_act)).indices
        top_mask = torch.zeros(n_act, dtype=torch.bool, device=W.device)
        top_mask[top_idx] = True
        if weight_mode == "none":
            w_act = torch.ones(n_act, dtype=torch.float64, device=W.device)
        elif weight_mode == "sqrt_count":
            w_act = torch.sqrt(cnt_act / mean_cnt)
        elif weight_mode == "top2048":
            w_act = top_mask.to(torch.float64)
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode!r}")

        U_p, _, Vh_p = torch.linalg.svd(
            (E_scaled[active].double() * w_act.unsqueeze(1)).T @ (W[active].double() * w_act.unsqueeze(1)),
            full_matrices=False,
        )
        R = (U_p @ Vh_p).float()
        E_aligned = W.clone()
        E_aligned[active] = E_scaled[active] @ R
        W_new = E_aligned if alpha >= 1.0 else ((1.0 - alpha) * W + alpha * E_aligned)
        rcos = (F.normalize(E_aligned[active], dim=1, eps=1e-12) * F.normalize(W[active], dim=1, eps=1e-12)).sum(dim=1)
        stats = {
            "weight_mode": weight_mode, "scale_mode": scale_mode, "alpha": float(alpha),
            "rms_curr": round(rms_curr, 6), "rms_new": round(float(W_new.double().square().mean().sqrt().item()), 6),
            "cos_all": round(float(rcos.mean().item()), 6), "cos_top2048": round(float(rcos[top_mask].mean().item()), 6),
            "dead_preserved": int(dead_mask.sum().item()),
        }
        return W_new.to(W_curr.dtype), stats


########################################
#                Setup                 #
########################################

USE_DDP = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
if USE_DDP:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    world_size, rank = dist.get_world_size(), dist.get_rank()
    assert 8 % world_size == 0
else:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size, rank = 1, 0

def maybe_barrier() -> None:
    if USE_DDP:
        dist.barrier()

def maybe_all_reduce_sum(t: Tensor) -> None:
    if USE_DDP:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)

seed = args.seed
if seed < 0:
    raise ValueError("seed must be non-negative")
run_name = f"track3_submission_s{seed}"
if rank == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = os.path.join("logs", f"{run_name}.txt")
    with open(logfile, "x", encoding="utf-8"):
        pass

def print0(s: str, console: bool = False) -> None:
    if rank == 0:
        if console:
            print(s, flush=True)
        with open(logfile, "a", encoding="utf-8") as f:
            print(s, file=f)

protocol = dict(
    batch_size=BATCH_SIZE,
    compiled=True,
    eval_grid=list(range(EVAL_GRID_START, STOP_STEP + EVAL_GRID_EVERY, EVAL_GRID_EVERY)),
    mbs=MBS,
    seed=seed,
    sha256=SCRIPT_SHA256,
    stop_step=STOP_STEP,
    train_steps=TRAIN_STEPS,
    val_tokens=VAL_TOKENS,
    world_size=world_size,
)

print0(code)
print0("=" * 100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda} with world_size {world_size}", console=True)
print0(f"Run UTC timestamp={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", console=True)
print0(f"Using seed={seed}", console=True)
print0("[Protocol] " + json.dumps(protocol, sort_keys=True), console=True)
print0("[Hyperparameters] " + json.dumps(HYPERPARAMETERS, sort_keys=True), console=True)
print0("=" * 100)

val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", VAL_TOKENS))

torch.manual_seed(seed)
model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM).cuda()
model.compile(dynamic=False)

########################################
#      Init, optimizers, schedules     #
########################################

for name, p in model.named_parameters():
    w = p.data
    if name.endswith("weight"):
        if "embed" in name:
            w.normal_()
        else:
            w.normal_(std=0.33 ** 0.5 / w.size(-1) ** 0.5)
    elif name.endswith("bias"):
        w.zero_()
    elif name.endswith("gains"):
        w.normal_(mean=1, std=0)
    else:
        raise RuntimeError(f"Uninitialized parameter: {name}")
    if name.endswith(".attn.proj.weight"):
        w.mul_(1.25)
    elif name.endswith(".mlp.proj.weight"):
        w.mul_(3.0)
    elif name.endswith(".mlp.fc.weight"):
        w.mul_(1.5)
with torch.no_grad():
    num_blocks = len(model.blocks)
    for block in model.blocks:
        for m_iso in (block.attn.q, block.attn.k, block.attn.v, block.mlp.fc):
            w0 = m_iso.weight.data.double()
            orig_fn = w0.norm()
            q_iso, r_iso = torch.linalg.qr(w0.mT if w0.size(0) < w0.size(1) else w0, mode="reduced")
            d_sgn = torch.sign(torch.diagonal(r_iso))
            q_iso = q_iso * torch.where(d_sgn == 0, torch.ones_like(d_sgn), d_sgn).unsqueeze(0)
            if w0.size(0) < w0.size(1):
                q_iso = q_iso.mT
            m_iso.weight.data.copy_((q_iso * (orig_fn / q_iso.norm().clamp_min(1e-30))).to(m_iso.weight.dtype))
    for l_idx, block in enumerate(model.blocks):
        block.mlp.fc.weight.mul_(1.0 - 0.30 * l_idx / (num_blocks - 1))
        s = torch.randint(0, 2, block.norm1.gains.shape, device=block.norm1.gains.device).float() * 2 - 1
        block.norm1.gains.copy_(1.0 - 0.125 * s)
        block.norm2.gains.copy_(1.0 + 0.125 * s)

def matrix_lr_ratio(step: int) -> float:
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 1.0 - math.sqrt((step - WARMUP) / (TRAIN_STEPS - WARMUP))

def aux_lr_ratio(step: int) -> float:
    progress = step / TRAIN_STEPS
    return 1.0 if progress < 0.15 else (1 - progress) / 0.85

bmx_start = next(s for s in range(TRAIN_STEPS) if s > WARMUP and matrix_lr_ratio(s) <= BMX_LR_RATIO)

embed_group = dict(
    params=[model.embed.weight], lr=EMBED_LR, master_from=FP32_EMBED_FROM,
    eig_from=EMBED_EIG_START, eig_every=EMBED_EIG_EVERY,
    polar_from=EMBED_POLAR_START, polar_blend=EMBED_POLAR_BLEND, row_norm_eig=True,
)
head_group = dict(
    params=[model.proj.weight], lr=HEAD_LR, eig_from=HEAD_EIG_FROM, eig_every=HEAD_EIG_EVERY,
    polar_from=HEAD_POLAR_START, polar_blend=HEAD_POLAR_BLEND,
    eig_cool_every=HEAD_EIG_COOL_EVERY, head_md_from=HEAD_MD_START,
    row_norm_eig=False,
)
scalar_group = dict(params=[p for p in model.parameters() if p.ndim < 2], lr=SCALAR_LR)
optimizer1 = AuxAdamW([embed_group, head_group], lr=0.01, betas=AUX_BETAS, eps=AUX_EPS, weight_decay=AUX_WD)
optimizer3 = AdamW([scalar_group], betas=AUX_BETAS, eps=AUX_EPS, weight_decay=AUX_WD, fused=True)
aux_optimizers = [optimizer1, optimizer3]
optimizer2 = MuonHMDKLS([p for p in model.blocks.parameters() if p.ndim == 2], LR, bmx_start, len(model.blocks), seed_val=seed)
for name, p in model.blocks.named_parameters():
    if p.ndim == 2:
        optimizer2.kind[p] = name.split(".", 1)[1].rsplit(".", 1)[0]
        optimizer2.depth[p] = int(name.split(".", 1)[0])
optimizers = aux_optimizers + [optimizer2]
assert {p for opt in optimizers for g in opt.param_groups for p in g["params"]} == set(model.parameters())
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
eman = EMANesterov(model.parameters(), EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END, muon_opt=optimizer2)
eman_idx = {p: j for j, p in enumerate(eman.params)}

def set_hparams(step: int) -> tuple[float, float]:
    aux_eta = aux_lr_ratio(step)
    smet_mult = 1.0
    if USE_PPMI and step >= ONLINE_PPMI_STEP:
        smet_mult = min(1.0, float((step - ONLINE_PPMI_STEP) + 1) / float(ONLINE_PPMI_SMET_WARMUP))
    for opt in aux_optimizers:
        opt_mult = smet_mult if (opt is optimizer1) else 1.0
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * aux_eta * opt_mult
    eta = matrix_lr_ratio(step)
    for group in optimizer2.param_groups:
        group["lr"] = group["initial_lr"] * eta
    return eta, aux_eta

########################################
#               Readout                #
########################################

@torch.no_grad()
def evaluate() -> float:
    val_loss = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(len(val_inputs) // MBS):
        val_loss += model(val_inputs[i * MBS:(i + 1) * MBS], val_targets[i * MBS:(i + 1) * MBS]).double()
    maybe_all_reduce_sum(val_loss)
    return (val_loss / VAL_TOKENS).item()

params = list(model.parameters())
block0 = set(model.blocks[0].parameters())

def tail_lambda(p: Tensor) -> float:
    if p is model.embed.weight:
        return TAIL_EMBED
    if p is model.proj.weight:
        return TAIL_MOD[3]
    if p.ndim < 2:
        return TAIL_MOD[2]
    return TAIL_MOD[0] if p in block0 else TAIL_MOD[1]

def _src_fp32(p: Tensor) -> Tensor:
    if p is model.embed.weight and "master" in optimizer1.state.get(p, {}):
        return optimizer1.state[p]["master"].detach()
    return p.detach().float()

@torch.no_grad()
def evaluate_readout(tail_ema: list[Tensor], refx: list[Tensor | None] | None) -> float:
    stash = [p.detach().clone() for p in params]
    r_iter = refx if refx is not None else [None] * len(params)
    for p, e, r in zip(params, tail_ema, r_iter):
        base = _src_fp32(p)
        acc = base.clone().add_(e - base, alpha=tail_lambda(p))
        if r is not None:
            acc.add_(r - base, alpha=-REFX_GAMMA)
        if p.ndim >= 2:
            acc.mul_(e.norm(dim=1, keepdim=True) / acc.norm(dim=1, keepdim=True).clamp_min(1e-12))
        p.copy_(acc.to(p.dtype))
    loss = evaluate()
    if track3_scorer is not None:
        track3_scorer.hand_over(step, model)
    for p, s in zip(params, stash):
        p.copy_(s)
    return loss

########################################
#        Training and Validation       #
########################################

_kfac_blocks = [m for m in model.blocks.modules() if isinstance(m, Linear)]
_kfac_enabled = False

@torch.no_grad()
def _enable_block_kfac(step: int) -> None:
    global _kfac_enabled
    if not USE_KFAC or _kfac_enabled or step < KFAC_START:
        return
    for m in _kfac_blocks:
        m._kfac_a = torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=device)
        m._kfac_s = torch.zeros(m.out_features, m.out_features, dtype=torch.float32, device=device)
        m._kfac_cnt = torch.zeros((), dtype=torch.float32, device=device)
        m.weight._kfac_a, m.weight._kfac_s, m.weight._kfac_cnt = m._kfac_a, m._kfac_s, m._kfac_cnt
        m.forward = types.MethodType(_xkfac_linear_forward, m)
    model.proj._head_kfac_a = torch.zeros(model.proj.in_features, model.proj.in_features, dtype=torch.float32, device=device)
    model.proj._head_kfac_cnt = torch.zeros((), dtype=torch.float32, device=device)
    model.proj.weight._head_kfac_a = model.proj._head_kfac_a
    model.proj.weight._head_kfac_cnt = model.proj._head_kfac_cnt
    model.proj.forward = types.MethodType(_head_xkfac_forward, model.proj)
    _kfac_enabled = True
    torch.compiler.reset()

tail_ema: list[Tensor] | None = None
anchor_ema: list[Tensor] | None = None
refx: list[Tensor | None] | None = None

online_ppmi_acc: OnlineProcrustesPPMI | None = (
    OnlineProcrustesPPMI(vocab_size=VOCAB_SIZE, window=ONLINE_PPMI_WINDOW, device=device) if USE_PPMI else None
)
train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", BATCH_SIZE)
if USE_DDP:
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
eman.prev = [p.detach().clone() for p in eman.params]

training_time = 0.0
last_val_step = 0
maybe_barrier()
t0 = time.perf_counter()

for step in range(TRAIN_STEPS + 1):
    if step % 125 == 0 or (step >= EVAL_GRID_START and step % EVAL_GRID_EVERY == 0) or step == STOP_STEP:
        maybe_barrier()
        time_since_last_val = time.perf_counter() - t0
        step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
        last_val_step = step
        training_time += time_since_last_val
        model.eval()
        assert len(val_inputs) % MBS == 0
        val_loss = evaluate()
        if tail_ema is not None:
            val_ema_loss = evaluate_readout(tail_ema, refx)
        else:
            val_ema_loss = val_loss
            if track3_scorer is not None:
                track3_scorer.hand_over(step, model)
        print0(
            f"step:{step}/{TRAIN_STEPS} val_loss:{val_loss:.8f} val_ema_loss:{val_ema_loss:.8f}"
            f" train_time:{training_time:.3f}s step_avg:{1000 * step_avg:.2f}ms",
            console=True,
        )
        if not math.isfinite(val_loss) or not math.isfinite(val_ema_loss):
            raise FloatingPointError("Non-finite validation loss")
        model.train()
        maybe_barrier()
        t0 = time.perf_counter()

    if step == TRAIN_STEPS or step == STOP_STEP:
        break

    _enable_block_kfac(step)
    inputs, targets = next(train_loader)
    if online_ppmi_acc is not None and step < ONLINE_PPMI_STEP:
        online_ppmi_acc.accumulate_batch(inputs)
    eta, aux_eta = set_hparams(step)
    eman.before_forward(aux_eta)
    anchor_stash = None
    if anchor_ema is not None and step >= ANCHOR_RAMP[0]:
        lo, hi = ANCHOR_RAMP
        g_t = ANCHOR * min(1.0, (step - lo) / max(hi - lo, 1))
        with torch.no_grad():
            anchor_stash = [p.detach().clone() for p in params]
            for p, e in zip(params, anchor_ema):
                bp = _src_fp32(p)
                p.copy_((bp + g_t * (bp - e)).to(p.dtype))
    assert len(inputs) % MBS == 0
    for i in range(len(inputs) // MBS):
        model(inputs[i * MBS:(i + 1) * MBS], targets[i * MBS:(i + 1) * MBS]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        maybe_all_reduce_sum(p.grad)
    if _kfac_enabled and USE_DDP:
        for _m in _kfac_blocks:
            maybe_all_reduce_sum(_m._kfac_a)
            maybe_all_reduce_sum(_m._kfac_s)
            maybe_all_reduce_sum(_m._kfac_cnt)
        maybe_all_reduce_sum(model.proj.weight._head_kfac_a)
        maybe_all_reduce_sum(model.proj.weight._head_kfac_cnt)
    if anchor_stash is not None:
        with torch.no_grad():
            for p, s in zip(params, anchor_stash):
                p.copy_(s)
    for opt in aux_optimizers:
        opt.step()
    optimizer2.step(eta)
    if _kfac_enabled:
        for _m in _kfac_blocks:
            _m._kfac_a.zero_()
            _m._kfac_s.zero_()
            _m._kfac_cnt.zero_()
        model.proj.weight._head_kfac_a.zero_()
        model.proj.weight._head_kfac_cnt.zero_()
    model.zero_grad(set_to_none=True)
    eman.after_step()
    with torch.no_grad():
        if step + 1 >= ANCHOR_EMA_START:
            if anchor_ema is None:
                anchor_ema = [_src_fp32(p).clone() for p in params]
            else:
                for p, e in zip(params, anchor_ema):
                    e.lerp_(_src_fp32(p), 1.0 / ANCHOR_TAU)
        if step + 1 >= TAIL_START:
            if tail_ema is None:
                tail_ema = [_src_fp32(p).clone() for p in params]
            else:
                for p, e in zip(params, tail_ema):
                    e.lerp_(_src_fp32(p), 1.0 / TAIL_TAU)
        if step + 1 == REFX_STEP and anchor_ema is not None:
            refx = [None if p is model.embed.weight else e.clone() for p, e in zip(params, anchor_ema)]
    if online_ppmi_acc is not None and (step + 1) == ONLINE_PPMI_STEP:
        maybe_barrier()
        t_comp0 = time.perf_counter()
        online_ppmi_acc.reduce_ddp_to_rank0()
        if rank == 0:
            E_unit, dead_mask, tok_counts, build_meta = online_ppmi_acc.build_ppmi_unit_and_counts(
                dim=MODEL_DIM, shift=ONLINE_PPMI_SHIFT, power=ONLINE_PPMI_POWER, seed=42,
            )
            w_emb_new, emb_st = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit, model.embed.weight, dead_mask, tok_counts,
                alpha=ONLINE_PPMI_ALPHA, weight_mode=ONLINE_PPMI_WEIGHT, scale_mode=ONLINE_PPMI_SCALE,
            )
            w_head_new, head_st = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit, model.proj.weight, dead_mask, tok_counts,
                alpha=ONLINE_PPMI_ALPHA, weight_mode=ONLINE_PPMI_WEIGHT, scale_mode=ONLINE_PPMI_SCALE,
            )
            with torch.no_grad():
                model.embed.weight.copy_(w_emb_new)
                model.proj.weight.copy_(w_head_new)
            del E_unit, dead_mask, tok_counts, w_emb_new, w_head_new
            torch.cuda.empty_cache()
        else:
            online_ppmi_acc.free()
            build_meta, emb_st, head_st = {}, {}, {}
        online_ppmi_acc = None
        if USE_DDP:
            dist.broadcast(model.embed.weight.detach(), src=0)
            dist.broadcast(model.proj.weight.detach(), src=0)
        with torch.no_grad():
            if ONLINE_PPMI_ALPHA >= 1.0:
                for p_sw in (model.embed.weight, model.proj.weight):
                    st_sw = optimizer1.state.get(p_sw)
                    if st_sw is not None and "m" in st_sw:
                        st_sw["m"].zero_()
                        st_sw["v"].zero_()
                        st_sw["step"] = 0
            for p_sw in (model.embed.weight, model.proj.weight):
                j_sw = eman_idx[p_sw]
                eman.prev[j_sw].copy_(p_sw.detach())
                eman.buf[j_sw].zero_()
        maybe_barrier()
        print0(
            f"[ONLINE_PPMI_SWAP step={step + 1}] emb={emb_st} | head={head_st} | "
            f"build={build_meta} | compute={time.perf_counter() - t_comp0:.2f}s",
            console=True,
        )

torch.cuda.synchronize()
if USE_DDP:
    dist.barrier()
    dist.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)

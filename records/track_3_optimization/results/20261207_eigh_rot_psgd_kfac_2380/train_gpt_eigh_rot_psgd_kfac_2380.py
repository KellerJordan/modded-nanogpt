"""
train_gpt_maxwell_phase_dev.py

Development trainer for phase-advanced dual-timescale output-KFAC experiments.


This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).

SOTA optimizer for a PR. It is the clean SOAP-Muon base from PR #321 (the 2750/2755
"aux-b2 + SOAP-f1 clean" record) with THREE additional levers stacked on top, each on a
different axis chosen to survive the radius pin (which re-pins global Frobenius magnitude
every step, so only directional / shape / readout changes persist):

  (A) Tail-EMA eval readout (PR #325): an eval-time-only weight blend. Over the cooldown
      tail [2400, 2900] maintain a slow EMA  ema += (w - ema) / TAU  (TAU=150) of every
      parameter except the token embedding; at validation, evaluate the partial blend
      w_eval = (1-L)*w + L*ema  (L=0.6). Training is untouched; only the weights used for
      the val forward change. The partial (not full) blend cancels the late cross-valley
      oscillation while still tracking the descending floor.

  (B) RowFloor (per-output-row u/w-floor): replace the SCALAR u/w-floor with a per-row
      floor on the orthogonalized update -- each output row whose update norm is below
      TARGET_UW * ||row|| is lifted to that target (RHO=1.0, no Frobenius renorm). A
      per-row SHAPE change, so it survives the radius pin.

  (C) Cautious Weight Decay (CWD=0.025, POST-pin; Cautious Optimizers arXiv:2411.16085):
      anisotropic per-coordinate decay  p *= 1 - lr*CWD*mask  with mask = 1[update*p > 0]
      (only the coords the optimizer step already shrinks; never fights coords it wants to
      grow), applied AFTER rescale_to_radius so the per-coord SHAPE change is not
      re-normalized away.

The clean PR #321 base retains:
  - SOAP preconditioning on all hidden matrices (all_hidden, freq=1)
  - u/w-floor hyperball constraint (TARGET_UW=0.3825); here per-row (RowFloor)
  - radial scaling + rescale-to-radius (the radius pin)
  - EMA-Nesterov outer wrapper
  - PowerCool LR schedule, mu schedule, val schedule
  - aux-Adam beta2 split, depth-scaled mlp.fc init

All hyperparameters are hardcoded; only --seed is a command-line argument. Set CWD=0.0,
ROWFLOOR=False and TAILEMA_TAU=0 below to recover the clean PR #321 base.
"""

import os
import math
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import argparse
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
try:
    import track3_scorer  # the Track 3 scorer's hand-over, absent outside the scorer
except ImportError:
    track3_scorer = None


# cuDNN SDPA can fail to build an execution plan for this compiled causal-attention
# layout on some PyTorch/CUDA/cuDNN combinations. Leave Flash/mem-efficient/math SDPA
# enabled and only remove the cuDNN backend from consideration.
torch.backends.cuda.enable_cudnn_sdp(False)

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


SEED = args.seed
# Hardcoded final schedule constants
FINAL_TRAIN_STEPS = 2900
PHASE_ADVANCE = 140
PHASE_SWITCH_STEP = 1400
# Cooldown horizon for the LR anneal. SOTA uses 2900.
FINAL_SCHEDULE_STEPS = 2900 - PHASE_ADVANCE
FINAL_LR_POWER = 1.2
ADAM_EMBED_POWER_C = 4.976805410800738e-05
ADAM_PROJ_POWER_C = 5.184172302917436e-07
ADAM_OTHER_POWER_C = 1.6589351369335795e-06
# Hidden-matrix LR 0.0325 (record-384: 0.0375), as PR #388 retuned it for the Shampoo step;
# the decay constant is scaled with it so the LR still leaves its flat phase at the same step.
MUON_POWER_C = 3.3169534699576625e-06 * 0.0325 / 0.0375
# Arm (idea-0010): the scalar Adam groups (gains, other <2-D params, attn.proj bias) at lr x1.5,
# their initial lr and decay constant alike.
AUX_LR_MULT = 1.5
# Arm (idea-0010, Oct 20 aux-headlr15): output-head lr x1.5, its initial lr and its decay
# constant alike (the head's AdamW, then its eigen-Adam from step 1000).
HEAD_LR_MULT = 1.5
EXPERIMENT_NAME = "stack: exact eigh + moment-transported SOAP + 3-stage PSGD-Kron->Shampoo + token K-FAC + head polar + phase-aligned Tail-EMA/anchor on PR #408"
EXPERIMENT_INTUITION = "Five cooldown-phase optimizer refinements starting at step 1400 on top of PR #408 (steps 0..1399 bit-exact to PR #408): (1) replace 1-step QR power iteration in SOAP with exact eigh every 2 steps plus doubly-stochastic second-moment transport (R_r^2)^T exp_avg_sq (R_c^2); (2) analytical upper-triangular Lie-group PSGD-Kron whitening inserted between SOAP and Shampoo; (3) token-subsampled activation/backprop K-FAC covariances (stride 4) blended 0.70 into raw-basis SOAP and 0.20 into post-PSGD Shampoo; (4) output-head polar conditioning (0.75) with step-1 eigenbasis refresh in cooldown; (5) Tail-EMA/anchor shifted -80 steps to match PHASE_ADVANCE=140 with TAU=75, ANCHOR_GAMMA=0.80, and TAILEMA_LAMBDA_EMBED=0.35."
PSGD_START = 1400
PSGD_LR = 0.05
KFAC_START = 1400
KFAC_STRIDE = 4
KFAC_SOAP_BLEND = 0.70
KFAC_SHAMPOO_BLEND = 0.20
SOAP_EXACT_EIGH_START = 1400
SOAP_EXACT_EIGH_EVERY = 2
HEAD_POLAR_START = 1400
HEAD_POLAR_BLEND = 0.75
HEAD_SOAP_REFRESH_COOL = 1
# PR #398 port: EMA-Nesterov lookahead multiplier on RMSNorm gains, and row gains.
ENA_G_MULT = 1.0
ROW_GAIN_LR = 0.04
ROW_GAIN_START = 1000
ROW_GAIN_B1, ROW_GAIN_B2 = 0.99, 0.99
ROW_GAIN_SCOPE = {"q", "k", "v", "o", "fc"}
MU = 0.95
MUON_LR = 0.0325
# SOAP-Shampoo in place of the Newton-Schulz polar step (ported from PR #388). Per hidden matrix:
# the temporal residual T = debias * D - SHAMPOO_ALPHA * g of the momentum direction D, mapped by
# the same SOAP map as D, feeds the Shampoo factors L = EMA(T T^T) and R = EMA(T^T T); the update
# is L^(-1/4) SOAP(D) R^(-1/4), each factor damped by SHAMPOO_DAMPING times its mean eigenvalue,
# computed with coupled Newton-Schulz iterations and scaled to Muon's norm ||U||_F = sqrt(rows).
SHAMPOO_ALPHA = 0.375
SHAMPOO_BETA2 = 0.8
SHAMPOO_DAMPING = 0.01
# ESS-matched factor memory (theory t8): from ESS_START, beta2 keeps N_eff(beta2, q_bar) = N_eff(0.8, q_ref).
ESS_START = 1000
ESS_Q_RATE = 0.05
ESS_BETA_MIN, ESS_BETA_MAX = 0.7, 0.95
SHAMPOO_NS_STEPS = 8
SHAMPOO_NS_FINAL_STEPS = 10
SHAMPOO_NS_TRANSITION_STEP = 1450
# Factors larger than this side are iterated with TF32 matmuls (a numerical-precision choice
# for speed on one GPU); smaller factors stay in full float32.
SHAMPOO_TF32_MIN_SIDE = 1024
TARGET_UW = 0.3825
SOAP_TARGET_UW = TARGET_UW
NONSOAP_TARGET_UW = TARGET_UW
SOAP_BETA2 = 0.90
SOAP_PRECONDITION_FREQUENCY = 1
SOAP_DENOM_POWER = 0.50
ATTN_EARLY_TRUST_FLOOR = 0.45
ATTN_EARLY_TRUST_CAP = 0.85
ATTN_TRUST_FLOOR_END_STEP = 1375
ATTN_TRUST_FLOOR_FADE_END_STEP = 1625
ATTN_TRUST_MIN_AGREE = 0.20
ATTN_TRUST_MIN_GRAD_ALIGN = 0.00
ATTN_TRUST_POWER = 1.00
# The attn.proj SOAP trust gate is used only before this step; afterwards attn.proj uses plain SOAP like the other matrices.
ATTN_TRUST_GATE_END = 1000
TRAIN_PROGRESS_INTERVAL = 0
LOG_DIR = Path("logs")
RADIAL_OUTWARD_SCALE = 0.5
RADIAL_INWARD_SCALE = 1.0
HEAD_DIM = 128

# --- The three SOTA levers stacked on the clean PR #321 base (all hardcoded). ---
# (B) RowFloor: per-output-row u/w-floor on the orthogonalized update (replaces the scalar
#     floor for 2-D Muon params). RHO=1.0, no Frobenius renorm (magnitude is then re-pinned
#     by rescale_to_radius, so only the per-row SHAPE survives). ROWFLOOR=False -> scalar floor.
ROWFLOOR = True
ROWFLOOR_RHO = 1.0
# (C) Cautious Weight Decay: anisotropic per-coordinate decay on the 2-D Muon params, applied
#     AFTER the radius pin (POST). mask = 1[update*p > 0]. CWD=0.0 -> off.
CWD = 0.025
# (A) Tail-EMA eval readout: slow weight EMA over [START,END] (token embed excluded), eval the
#     partial blend (1-LAMBDA)*w + LAMBDA*ema. TAILEMA_TAU=0 -> off (eval raw weights only).
TAILEMA_TAU = 75.0
TAILEMA_START = 1960
TAILEMA_END = 2840
TAILEMA_LAMBDA_FIRST = 0.80
TAILEMA_LAMBDA_BLOCKS = 0.55
TAILEMA_LAMBDA_AUX = 1.00
TAILEMA_LAMBDA_PROJ = 0.50
# Anchor-extrapolated gradient, shifted -80 steps with Tail-EMA to align with PHASE_ADVANCE=140.
ANCHOR_GAMMA = 0.80
ANCHOR_START = 2020
ANCHOR_RAMP = 100


# The token embedding keeps an fp32 master copy, fp32 Adam state, and fp32 Tail-EMA buffer;
# blending 0.35 toward its Tail-EMA at readout damps late vocabulary oscillation alongside anchor extrapolation.
TAILEMA_LAMBDA_EMBED = 0.35
# The fp32 master copy starts at this step (seeded from the bf16 weights and AdamW state);
# before it the embedding trains as in the baseline.
EMB_FP32_START = 1000

def _tailema_blend_for_parameter(name, parameter):
    if name == "embed.weight":
        return TAILEMA_LAMBDA_EMBED
    if name == "proj.weight":
        return TAILEMA_LAMBDA_PROJ
    if name.startswith("blocks.") and parameter.ndim >= 2:
        block_index = int(name.split(".", 2)[1])
        return TAILEMA_LAMBDA_FIRST if block_index == 0 else TAILEMA_LAMBDA_BLOCKS
    return TAILEMA_LAMBDA_AUX

# Bi-Maxwell dual-timescale stress memory (this record's single new component,
# -25 steps vs #46 at n=8). Physics: treating the linear layer as a response
# medium, Muon's momentum is an exponential stress memory with one relaxation
# time (mean age nbar = mu/(1-mu) = 19 steps). Real relaxation spectra are not
# single-exponential; two fixed-rate Maxwell buffers (fast/slow) combined
# convexly give the first moment a fat-tailed memory kernel. The mixing weight
# w = 0.4385 sets the kernel's mean age to ~30 steps (0.4385*nbar(0.85) +
# 0.5615*nbar(0.98) ~= 30) -- the peak of a measured single-peaked dose-response
# curve over mean age (15 and 42 both regress; 19, the Muon-parity age, is
# left of the peak). Betas are fixed; the
# scheduled mu applies only to the Nesterov mix, unchanged. Early-phase slow
# memory hurts (+15 steps from scratch, measured), so the kernel switches on
# at step 1000 -- an ordinary hyperparameter schedule (from-scratch twin of a
# fork@700 resume; the switch step's update is bit-equal to baseline by
# construction of the lazy init).
BM_BETA_F = 0.85
BM_BETA_S = 0.98
BM_W = 0.4385
BM_START = 1000

# Output-head activation-covariance preconditioner. It acts on the input
# geometry of the vocabulary projection and leaves the Bi-Maxwell hidden-matrix
# temporal kernel unchanged.
OUTPUT_KFAC_STRENGTH = 0.75
OUTPUT_KFAC_INITIAL_STRENGTH = 0.25
OUTPUT_KFAC_POWER = 0.5
OUTPUT_KFAC_BETA = 0.9
OUTPUT_KFAC_DUAL_TIMESCALE = True
OUTPUT_KFAC_FAST_BETA = 0.8
OUTPUT_KFAC_SLOW_BETA = 0.98
OUTPUT_KFAC_FAST_WEIGHT = 8.0 / 9.0
OUTPUT_KFAC_DAMPING = 0.05
OUTPUT_KFAC_INITIAL_DAMPING = 0.15
OUTPUT_KFAC_COLLECT_START = 1400
OUTPUT_KFAC_APPLY_START = 1500
OUTPUT_KFAC_RAMP_END = 1750
OUTPUT_KFAC_END = 2640
OUTPUT_KFAC_REFRESH = 8
OUTPUT_KFAC_SUBSAMPLE = 16
assert 0 <= OUTPUT_KFAC_COLLECT_START <= OUTPUT_KFAC_APPLY_START < OUTPUT_KFAC_END
assert OUTPUT_KFAC_RAMP_END >= OUTPUT_KFAC_APPLY_START


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    files = sorted(Path.cwd().glob(filename_pattern))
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

def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (norm(x.float()) * self.gains).type_as(x)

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
        q, k = norm(q), norm(k)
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

def gram_frobenius_norm_estimate(G: Tensor, keepdim: bool = False, eps: float = 1e-10) -> Tensor:
    X = G.float()
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return gram.norm(dim=(-2, -1), keepdim=keepdim).sqrt().clamp_min(eps)

def _ns_inner(X: Tensor) -> Tensor:
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    # Standard Muon Newton-Schulz orthogonalization. (Aurora wide-matrix row-rescale
    # removed -- ablated neutral; this is exactly the AURORA_K=0 path.)
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / gram_frobenius_norm_estimate(X, keepdim=True, eps=1e-7).to(X.dtype)
    X = _ns_inner(X)
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def should_soap_param(name: str) -> bool:
    is_mlp_fc = name.endswith(".mlp.fc.weight")
    is_mlp_proj = name.endswith(".mlp.proj.weight")
    is_attn_proj = name.endswith(".attn.proj.weight")
    is_qkv = (
        name.endswith(".attn.q.weight")
        or name.endswith(".attn.k.weight")
        or name.endswith(".attn.v.weight")
    )
    is_q = name.endswith(".attn.q.weight")
    is_k = name.endswith(".attn.k.weight")
    is_v = name.endswith(".attn.v.weight")
    return is_mlp_fc or is_mlp_proj or is_attn_proj or is_qkv  # SOAP on all hidden 2D matrices

def is_attn_proj_param(name: str) -> bool:
    return name.endswith(".attn.proj.weight")

def is_attn_param(name: str) -> bool:
    return (
        name.endswith(".attn.q.weight")
        or name.endswith(".attn.k.weight")
        or name.endswith(".attn.v.weight")
        or name.endswith(".attn.proj.weight")
    )

def tensor_cosine(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    a_f, b_f = a.float(), b.float()
    return (a_f * b_f).sum() / (a_f.norm() * b_f.norm()).clamp_min(eps)

def trust_gate(raw: Tensor, soap: Tensor, grad: Tensor, eps: float = 1e-8) -> Tensor:
    # SOAP is trusted when it still points with raw momentum and is at least as
    # gradient-aligned as raw momentum. This catches stale whitening bases.
    raw_grad = tensor_cosine(raw, grad, eps)
    soap_grad = tensor_cosine(soap, grad, eps)
    soap_raw = tensor_cosine(soap, raw, eps)

    agree_gate = ((soap_raw - ATTN_TRUST_MIN_AGREE) / (1 - ATTN_TRUST_MIN_AGREE)).clamp(0, 1)
    denom = (raw_grad - ATTN_TRUST_MIN_GRAD_ALIGN).clamp_min(eps)
    grad_gate = ((soap_grad - ATTN_TRUST_MIN_GRAD_ALIGN) / denom).clamp(0, 1)
    gate = (agree_gate * grad_gate).clamp(0, 1)
    if ATTN_TRUST_POWER != 1.0:
        gate = gate.pow(ATTN_TRUST_POWER)
    return gate

def early_trust_floor_for_step(step: int) -> float:
    if ATTN_TRUST_FLOOR_FADE_END_STEP <= ATTN_TRUST_FLOOR_END_STEP:
        return 0.0 if step >= ATTN_TRUST_FLOOR_FADE_END_STEP else ATTN_EARLY_TRUST_FLOOR
    if step < ATTN_TRUST_FLOOR_END_STEP:
        return ATTN_EARLY_TRUST_FLOOR
    if step >= ATTN_TRUST_FLOOR_FADE_END_STEP:
        return 0.0
    return ATTN_EARLY_TRUST_FLOOR * (
        ATTN_TRUST_FLOOR_FADE_END_STEP - step
    ) / (ATTN_TRUST_FLOOR_FADE_END_STEP - ATTN_TRUST_FLOOR_END_STEP)

def bounded_trust_gate(gate: Tensor, step: int) -> Tensor:
    floor = early_trust_floor_for_step(step)
    cap = ATTN_EARLY_TRUST_CAP if step < ATTN_TRUST_FLOOR_FADE_END_STEP else 1.0
    return gate.clamp(min=floor, max=cap)

def norm_preserving_blend(raw: Tensor, soap: Tensor, gate: Tensor, eps: float = 1e-8) -> Tensor:
    blended = raw + (soap - raw) * gate.to(raw.dtype)
    raw_norm = gram_frobenius_norm_estimate(raw, eps=eps)
    blended_norm = gram_frobenius_norm_estimate(blended, eps=eps)
    return (blended * (raw_norm / blended_norm).to(blended.dtype)).to(raw.dtype)

def scale_radial_update(update: Tensor, param: Tensor, eps: float = 1e-12) -> Tensor:
    update_f = update.float()
    param_f = param.float()
    denom = (param_f * param_f).sum().clamp_min(eps)
    coeff = (update_f * param_f).sum() / denom
    radial = coeff * param_f
    tangential = update_f - radial
    # p.add_(update, alpha=-lr), so actual movement is -update.
    # Outward movement means (-update) is aligned with p, i.e. coeff < 0.
    radial_scale = torch.where(
        coeff < 0,
        update_f.new_tensor(RADIAL_OUTWARD_SCALE),
        update_f.new_tensor(RADIAL_INWARD_SCALE),
    )
    return (tangential + radial_scale * radial).to(update.dtype)

def target_radius_after_update(param: Tensor, update: Tensor, lr: float, eps: float = 1e-8) -> Tensor:
    param_f = param.float()
    update_f = update.float()
    before_norm = param_f.norm().clamp_min(eps)
    # Use only the radial component's first-order radius change as the intended
    # radius change; the post-step rescale below removes finite tangent drift.
    radial_delta = -lr * (update_f * param_f).sum() / before_norm
    return (before_norm + radial_delta).clamp_min(eps)

def rescale_to_radius(param: Tensor, target_norm: Tensor, eps: float = 1e-8):
    after_norm = param.float().norm().clamp_min(eps)
    param.mul_((target_norm / after_norm).to(param.dtype))

def soap_eigenbasis(mat: Tensor) -> Tensor:
    try:
        _, q = torch.linalg.eigh(mat + 1e-30 * torch.eye(mat.size(0), device=mat.device))
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double() + 1e-30 * torch.eye(mat.size(0), device=mat.device))
        q = q.float()
    return torch.flip(q, [1])

def soap_basis_qr(row_gg, col_gg, q_row, q_col, exp_avg_sq):
    row_eig = torch.diag(q_row.T @ row_gg @ q_row)
    row_sort = torch.argsort(row_eig, descending=True)
    q_row = q_row[:, row_sort]
    exp_avg_sq = exp_avg_sq.index_select(0, row_sort)
    q_row, _ = torch.linalg.qr(row_gg @ q_row)

    col_eig = torch.diag(q_col.T @ col_gg @ q_col)
    col_sort = torch.argsort(col_eig, descending=True)
    q_col = q_col[:, col_sort]
    exp_avg_sq = exp_avg_sq.index_select(1, col_sort)
    q_col, _ = torch.linalg.qr(col_gg @ q_col)
    return q_row, q_col, exp_avg_sq

def soap_precondition_momentum(update, state, beta2=SOAP_BETA2, eps=1e-8):
    update_f = update.float()
    if state["q_row"] is None:
        return update
    q_row, q_col = state["q_row"], state["q_col"]
    projected = q_row.T @ update_f @ q_col
    state["exp_avg_sq"].mul_(beta2).add_(projected.square(), alpha=1 - beta2)
    denom = state["exp_avg_sq"].clamp_min(eps * eps).pow(SOAP_DENOM_POWER)
    precond = q_row @ (projected / denom) @ q_col.T
    precond.mul_(gram_frobenius_norm_estimate(update_f, eps=eps) / gram_frobenius_norm_estimate(precond, eps=eps))
    return precond.to(update.dtype)

class _KFACLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, a_buf, s_buf, cnt_buf):
        ctx.save_for_backward(x, weight)
        ctx.s_buf = s_buf
        with torch.no_grad():
            xs = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].float()
            a_buf.addmm_(xs.mT, xs)
            cnt_buf.add_(xs.size(0))
        return F.linear(x, weight.type_as(x), bias.type_as(x))

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        with torch.no_grad():
            gs = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE].float()
            ctx.s_buf.addmm_(gs.mT, gs)
        grad_x = grad_out @ weight.type_as(grad_out)
        go2 = grad_out.reshape(-1, grad_out.size(-1))
        x2 = x.reshape(-1, x.size(-1))
        return grad_x, (go2.mT @ x2).to(weight.dtype), go2.sum(dim=0).to(weight.dtype), None, None, None

def _kfac_linear_forward(self, x):
    if self.training:
        return _KFACLinearFn.apply(x, self.weight, self.bias, self._kfac_a, self._kfac_s, self._kfac_cnt)
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

def soap_update_preconditioner(grad, state, shampoo_beta=SOAP_BETA2, precondition_frequency=SOAP_PRECONDITION_FREQUENCY, kfac_s=None, kfac_a=None):
    grad_f = grad.float()
    gg_row = grad_f @ grad_f.T
    gg_col = grad_f.T @ grad_f
    if kfac_s is not None:
        gg_row = gg_row.lerp(kfac_s * (gg_row.diagonal().sum().clamp_min(1e-20) / kfac_s.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
    if kfac_a is not None:
        gg_col = gg_col.lerp(kfac_a * (gg_col.diagonal().sum().clamp_min(1e-20) / kfac_a.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
    state["row_gg"].lerp_(gg_row, 1 - shampoo_beta)
    state["col_gg"].lerp_(gg_col, 1 - shampoo_beta)
    if state["q_row"] is None:
        state["q_row"] = soap_eigenbasis(state["row_gg"])
        state["q_col"] = soap_eigenbasis(state["col_gg"])
    elif state["soap_step"] > 0 and state["soap_step"] % precondition_frequency == 0:
        if state["soap_step"] >= SOAP_EXACT_EIGH_START and state["soap_step"] % SOAP_EXACT_EIGH_EVERY == 0:
            qr_new = soap_eigenbasis(state["row_gg"])
            qc_new = soap_eigenbasis(state["col_gg"])
            rr = state["q_row"].T @ qr_new
            rc = state["q_col"].T @ qc_new
            state["exp_avg_sq"] = (rr * rr).T @ state["exp_avg_sq"] @ (rc * rc)
            state["q_row"], state["q_col"] = qr_new, qc_new
        else:
            state["q_row"], state["q_col"], state["exp_avg_sq"] = soap_basis_qr(
                state["row_gg"], state["col_gg"], state["q_row"], state["q_col"], state["exp_avg_sq"]
            )
    state["soap_step"] += 1

def soap_precondition_pair(direction, residual, state, beta2=SOAP_BETA2, eps=1e-8):
    # One SOAP map (rotate, Adam-style scale, rotate back, match the direction's norm) applied
    # to both inputs; only the direction updates the second-moment estimate.
    if state["q_row"] is None:
        return direction, residual
    q_row, q_col = state["q_row"], state["q_col"]
    projected = q_row.T @ direction @ q_col
    state["exp_avg_sq"].mul_(beta2).add_(projected.square(), alpha=1 - beta2)
    denom = state["exp_avg_sq"].clamp_min(eps * eps).pow(SOAP_DENOM_POWER)
    precond = q_row @ (projected / denom) @ q_col.T
    scale = gram_frobenius_norm_estimate(direction, eps=eps) / gram_frobenius_norm_estimate(precond, eps=eps)
    precond_residual = q_row @ ((q_row.T @ residual @ q_col) / denom) @ q_col.T
    return precond * scale, precond_residual * scale

def norm_preserving_blend_pair(raw, soap, raw_residual, soap_residual, gate, eps=1e-8):
    # The residual gets the same blend and rescale as the direction.
    gate = gate.to(raw.dtype)
    blended = raw + (soap - raw) * gate
    scale = gram_frobenius_norm_estimate(raw, eps=eps) / gram_frobenius_norm_estimate(blended, eps=eps)
    return blended * scale, (raw_residual + (soap_residual - raw_residual) * gate) * scale

def shampoo_ns_r4_coeffs(steps: int = 4, scale: float = 1.001):
    """The tuned inverse-fourth-root polynomial schedule of PR #388."""
    coeffs = [
        (3.85003, -10.8539, 8.61893),
        (1.80992, -0.587778, 0.0647852),
        (1.50394, -0.594516, 0.121161),
        (45 / 32, -9 / 16, 5 / 32),
    ]
    coeffs = coeffs[:steps] + coeffs[-1:] * max(steps - len(coeffs), 0)
    root = 4
    return [(a / scale, b / scale ** (root + 1), c / scale ** (2 * root + 1)) for a, b, c in coeffs]

@torch.no_grad()
def apply_inverse_fourth_root_left(matrix, preconditioner, ns_steps, damping=0.0):
    """Return preconditioner**(-1/4) @ matrix, computed with coupled Newton-Schulz iterations."""
    P = 0.5 * (preconditioner + preconditioner.mT)
    if damping > 0:
        P.diagonal().add_(damping * P.diagonal().mean())
    tau = torch.linalg.matrix_norm(P, ord="fro", dim=(-2, -1), keepdim=True) + 1e-20
    P = P / tau
    X = matrix.float()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = P.size(-1) > SHAMPOO_TF32_MIN_SIDE
    for a, b, c in shampoo_ns_r4_coeffs(steps=ns_steps, scale=1.0001):
        Q = torch.addmm(P, P, P, beta=b, alpha=c)
        X = torch.addmm(X, Q, X, beta=a)
        for i in range(4):
            P = torch.addmm(P, Q, P, beta=a) if i % 2 == 0 else torch.addmm(P, P, Q, beta=a)
    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return X * tau.pow(-0.25)

def shampoo_update(direction, residual, state, ns_steps, beta2=SHAMPOO_BETA2, kfac_s=None, kfac_a=None):
    rr = residual @ residual.mT
    cc = residual.mT @ residual
    if kfac_s is not None:
        rr = rr.lerp(kfac_s * (rr.diagonal().sum().clamp_min(1e-20) / kfac_s.diagonal().sum().clamp_min(1e-20)), KFAC_SHAMPOO_BLEND)
    if kfac_a is not None:
        cc = cc.lerp(kfac_a * (cc.diagonal().sum().clamp_min(1e-20) / kfac_a.diagonal().sum().clamp_min(1e-20)), KFAC_SHAMPOO_BLEND)
    state["shp_left"].lerp_(rr, 1 - beta2)
    state["shp_right"].lerp_(cc, 1 - beta2)
    update = apply_inverse_fourth_root_left(direction, state["shp_left"], ns_steps, SHAMPOO_DAMPING)
    update = apply_inverse_fourth_root_left(update.mT.contiguous(), state["shp_right"], ns_steps, SHAMPOO_DAMPING).mT
    return update * (direction.size(0) ** 0.5 / update.norm().clamp_min(1e-20))

@torch.no_grad()
def psgd_kron_whiten(direction, residual, state):
    m, n = direction.shape
    if "ql" not in state:
        state["ql"] = torch.eye(m, dtype=torch.float32, device=direction.device)
        state["qr"] = torch.eye(n, dtype=torch.float32, device=direction.device)
    QL, QR = state["ql"], state["qr"]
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
    QL.sub_((PSGD_LR / torch.linalg.matrix_norm(A, ord="fro").clamp_min(1e-12)) * (A @ QL))
    QR.sub_((PSGD_LR / torch.linalg.matrix_norm(B, ord="fro").clamp_min(1e-12)) * (B @ QR))
    sc = (QL.diagonal().abs().mean() / QR.diagonal().abs().mean().clamp_min(1e-20)).sqrt()
    QL.div_(sc)
    QR.mul_(sc)
    U = QL.mT @ (QL @ direction.float() @ QR.mT) @ QR
    U = U * (direction.norm() / U.norm().clamp_min(1e-20))
    R = QL.mT @ (QL @ residual.float() @ QR.mT) @ QR
    R = R * (U.norm() / R.norm().clamp_min(1e-20))
    return U, R

# Spectral annealing (this record's new component). During the LR cooldown the
# orthogonalized update is reshaped in the SOAP eigenbasis: each eigendirection
# pair (i, j) is scaled by r^(alpha * s_ij), where r = max(lr / lr_max, SPA_RMIN)
# and s_ij is the standardized log of a slow Kronecker curvature estimate
# lambda_i^row * lambda_j^col (diagonals of Q^T C Q for EMA_0.99 gradient
# covariances). High-curvature directions are cooled earlier than the global
# schedule, low-curvature directions keep moving; the Frobenius norm is restored.
SPA_ALPHA = 0.25
SPA_RMIN = 0.3
SPA_CLIP = 2.0
SPA_BETA = 0.99

def ess_matched_beta(residual, state, step_count):
    # ESS-matched Shampoo memory (theory t8). rho = lag-1 correlation of the factor input T;
    # q_bar = EMA_0.05(rho^2); q_ref = q_bar frozen at step 999; from ESS_START, beta solves
    # N_eff(beta, q_bar) = K := N_eff(0.8, q_ref). All 0-dim tensors (no host sync).
    beta = SHAMPOO_BETA2
    T_prev = state.get("T_prev")
    if T_prev is not None:
        rho = (residual * T_prev).sum() / (residual.norm() * T_prev.norm()).clamp_min(1e-20)
        q = rho.square().clamp(0.0, 1.0 - 1e-6)
        if "q_bar" not in state:
            state["q_bar"] = q.clone()
        else:
            state["q_bar"].lerp_(q, ESS_Q_RATE)
        if step_count < ESS_START:
            state["q_ref"] = state["q_bar"].clone()
        elif "q_ref" in state:
            b0, qr, qb = SHAMPOO_BETA2, state["q_ref"], state["q_bar"]
            K = (1 + b0) * (1 - qr * b0) / ((1 - b0) * (1 + qr * b0))
            Km1 = (K - 1).clamp_min(1e-12)
            # beta* = [-(1+K)(1-q) + sqrt(D)] / (2q(K-1)), rationalized (exact, stable at q -> 0):
            # beta* = 2(K-1) / [(1+K)(1-q) + sqrt(D)],  D = (1+K)^2(1-q)^2 + 4q(K-1)^2
            a = (1 + K) * (1 - qb)
            beta_star = 2 * Km1 / (a + (a.square() + 4 * qb * Km1.square()).sqrt()).clamp_min(1e-20)
            beta = beta_star.clamp(ESS_BETA_MIN, ESS_BETA_MAX)
    state["T_prev"] = residual.detach().clone()
    return beta

def spectral_anneal(update, grad, state, group):
    ratio = max(group["lr"] / group["initial_lr"], SPA_RMIN)
    if ratio >= 1.0:
        return update
    gf = grad.float()
    if "spa_rr" not in state:
        state["spa_rr"] = gf @ gf.mT
        state["spa_cc"] = gf.mT @ gf
    else:
        state["spa_rr"].lerp_(gf @ gf.mT, 1 - SPA_BETA)
        state["spa_cc"].lerp_(gf.mT @ gf, 1 - SPA_BETA)
    Qr, Qc = state["q_row"], state["q_col"]
    lr_ = torch.diag(Qr.T @ state["spa_rr"] @ Qr).clamp_min(1e-30).log()
    lc_ = torch.diag(Qc.T @ state["spa_cc"] @ Qc).clamp_min(1e-30).log()
    lv = lr_[:, None] + lc_[None, :]
    sc = ((lv - lv.mean()) / lv.std().clamp_min(1e-6)).clamp(-SPA_CLIP, SPA_CLIP)
    Uf = update.float()
    Ur = (Qr.T @ Uf @ Qc) * torch.exp((SPA_ALPHA * math.log(ratio)) * sc)
    Un = Qr @ Ur @ Qc.T
    return (Un * (Uf.norm() / Un.norm().clamp_min(1e-30))).to(update.dtype)

def muon_update(update):
    # Newton-Schulz orthogonalization + aspect-ratio scale.
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


class Muon(torch.optim.Optimizer):
    def __init__(self, named_params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(named_params, list) and len(named_params) >= 1
        self.soap_params = {p for n, p in named_params if should_soap_param(n)}
        self.attn_soap_params = {p for n, p in named_params if should_soap_param(n) and is_attn_param(n)}
        self.attn_proj_soap_params = {p for n, p in named_params if should_soap_param(n) and is_attn_proj_param(n)}
        _kind = lambda n: {"attn.q": "q", "attn.k": "k", "attn.v": "v", "attn.proj": "o", "mlp.fc": "fc",
                           "mlp.proj": "proj"}.get(n.split(".", 1)[1].rsplit(".", 1)[0])
        self.row_gain_params = {p for n, p in named_params if _kind(n) in ROW_GAIN_SCOPE}
        self.step_count = 0
        params = sorted([p for _, p in named_params], key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                        state["momentum_mass"] = 0.0
                        state["shp_left"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device)
                        state["shp_right"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device)
                        if p in self.soap_params:
                            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                            state["row_gg"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device)
                            state["col_gg"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device)
                            state["q_row"] = None
                            state["q_col"] = None
                            state["soap_step"] = 0
                    grad = p.grad
                    state["momentum"].lerp_(grad, 1 - group["mu"])
                    momentum_update = grad.lerp(state["momentum"], group["mu"])
                    if self.step_count >= BM_START:
                        mf = state.get("bm_mf")
                        if mf is None:
                            # lazy init: buffers = current momentum; no own-rate
                            # lerp this step (update stays bit-equal to baseline)
                            state["bm_mf"] = state["momentum"].detach().clone()
                            state["bm_ms"] = state["momentum"].detach().clone()
                        else:
                            mf.lerp_(grad, 1.0 - BM_BETA_F)
                            state["bm_ms"].lerp_(grad, 1.0 - BM_BETA_S)
                        m_eff = torch.lerp(state["bm_ms"], state["bm_mf"], BM_W)
                        momentum_update = grad.lerp(m_eff, group["mu"])
                    # Temporal residual of the direction, debiased by the momentum buffer's mass.
                    state["momentum_mass"] = group["mu"] * state["momentum_mass"] + (1 - group["mu"])
                    debias = 1.0 / max((1 - group["mu"]) + group["mu"] * state["momentum_mass"], 1e-20)
                    direction = momentum_update.float()
                    residual = direction * debias - SHAMPOO_ALPHA * grad.float()
                    is_attn_soap = p in self.attn_soap_params
                    use_soap = p in self.soap_params
                    if use_soap:
                        soap_direction, soap_residual = soap_precondition_pair(direction, residual, state)
                        if is_attn_soap:
                            if p in self.attn_proj_soap_params and self.step_count < ATTN_TRUST_GATE_END:
                                gate = bounded_trust_gate(
                                    trust_gate(direction, soap_direction, grad),
                                    self.step_count
                                )
                            else:
                                gate = torch.ones((), dtype=torch.float32, device=p.device)
                            soap_direction, soap_residual = norm_preserving_blend_pair(
                                direction, soap_direction, residual, soap_residual, gate)
                        direction, residual = soap_direction, soap_residual
                    kfac_s = kfac_a = None
                    if self.step_count >= KFAC_START and getattr(p, "_kfac_cnt", None) is not None:
                        cnt = p._kfac_cnt.clamp_min(1.0)
                        kfac_s = p._kfac_s / cnt
                        kfac_a = p._kfac_a / cnt
                    ns_steps = SHAMPOO_NS_FINAL_STEPS if self.step_count >= SHAMPOO_NS_TRANSITION_STEP else SHAMPOO_NS_STEPS
                    beta2 = ess_matched_beta(residual, state, self.step_count)
                    if self.step_count >= PSGD_START:
                        direction, residual = psgd_kron_whiten(direction, residual, state)
                    update = shampoo_update(direction, residual, state, ns_steps, beta2=beta2, kfac_s=kfac_s, kfac_a=kfac_a)
                    if use_soap and state["q_row"] is not None:
                        update = spectral_anneal(update, grad, state, group)
                    update = scale_radial_update(update, p)
                    # u/w-floor. SOAP and non-SOAP params can use different floors.
                    p_fro = p.float().norm().clamp_min(1e-8)
                    u_fro = update.float().norm().clamp_min(1e-8)
                    cur_uw = u_fro / p_fro
                    target_uw = SOAP_TARGET_UW if use_soap else NONSOAP_TARGET_UW
                    if ROWFLOOR and p.ndim == 2:
                        # (B) RowFloor: boost each under-updated OUTPUT ROW to its target update/weight
                        # ratio. Per-row SHAPE change; magnitude is re-pinned below, so only the shape
                        # survives the radius pin. RHO=1.0 -> the clamp is the whole floor.
                        r_row = p.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                        s_row = update.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                        f_row = torch.clamp(target_uw * r_row / s_row, min=1.0).pow(ROWFLOOR_RHO)
                        update = (update.float() * f_row).to(update.dtype)
                    else:
                        scale = torch.where(cur_uw < target_uw, target_uw * p_fro / u_fro, torch.ones_like(p_fro))
                        update = update * scale.to(update.dtype)
                    # Row gains (PR #398): the step is angular per row (rows rescaled back to their
                    # lengths), then each row length takes its own Adam step; otherwise the radius pin.
                    gain = p in self.row_gain_params and self.step_count >= ROW_GAIN_START
                    if gain:
                        p_before = p.float()
                        r_rows = p_before.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    else:
                        target_radius = target_radius_after_update(p, update, group["lr"])
                    cwd_on = CWD > 0.0 and p.ndim == 2 and not gain
                    # WD set to 0 — u/w target replaces wd's role (smaller updates as p grows).
                    if cwd_on:
                        # (C) Cautious Weight Decay: mask the coords where -lr*update already shrinks |p|
                        # (update*p>0); decay only those (never fight a coord the optimizer wants to grow).
                        cwd_mask = (update.float() * p.float() > 0).to(p.dtype)
                    p.add_(update, alpha=-group["lr"])
                    if gain:
                        cur = p.float().norm(dim=1, keepdim=True)
                        p.mul_((r_rows / cur.clamp_min(1e-8)).to(p.dtype))
                        g_row = (grad.float() * p_before).sum(dim=1, keepdim=True) / r_rows
                        if "row_m" not in state:
                            state["row_m"], state["row_v"], state["row_t"] = torch.zeros_like(g_row), torch.zeros_like(g_row), 0
                        state["row_t"] += 1
                        state["row_m"].lerp_(g_row, 1 - ROW_GAIN_B1)
                        state["row_v"].lerp_(g_row.square(), 1 - ROW_GAIN_B2)
                        adam = (state["row_m"] / (1 - ROW_GAIN_B1 ** state["row_t"])) / (
                            (state["row_v"] / (1 - ROW_GAIN_B2 ** state["row_t"])).sqrt() + 1e-12)
                        gstep = ROW_GAIN_LR * group["lr"] / group["initial_lr"] * adam
                        p.mul_((1 - gstep).to(p.dtype))
                    else:
                        rescale_to_radius(p, target_radius)
                    if cwd_on:
                        # apply AFTER the radius pin (POST) so the per-coord shape change is preserved.
                        p.mul_(1.0 - (group["lr"] * CWD) * cwd_mask)
                    if use_soap:
                        soap_update_preconditioner(grad, state, kfac_s=kfac_s, kfac_a=kfac_a)
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])
        self.step_count += 1


class Adam(torch.optim.Optimizer):
    """Bias-correction-free Adam for the aux (<2D) param groups.

    This is exactly the SOTA's CenterShrinkAdam with center_shrink (rho) = 1.0:
    at rho=1.0 the center-shrink collapses to the identity (mixed == adam_dir and
    the rms-rescale ratio is 1), leaving plain Adam with raw (uncorrected) EMAs.
    NOTE: this intentionally does NOT apply the (1-beta^t) bias correction, so it
    is NOT the same as torch.optim.AdamW. It matches the source under
    AUX_CENTER_SHRINK=1.0 bit-for-bit.
    """
    def __init__(self, params, lr=0.01, betas=(0.8, 0.99), eps=1e-10):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.lerp_(grad.float().square(), 1 - beta2)
                adam_dir = exp_avg.float() / (exp_avg_sq.sqrt() + eps)
                p.add_(adam_dir.to(p.dtype), alpha=-group["lr"])


class EMA_Nesterov(torch.optim.Optimizer):
    def __init__(self, params, inner_optimizer, lookahead_stepsize=0, use_scheduled_lookahead_stepsize=True, lookahead_ema=0.9, prefill_steps=0, rest_steps=0):
        if lookahead_stepsize < 0.0:
            raise ValueError("Invalid momentum value: {}".format(lookahead_stepsize))

        super(EMA_Nesterov, self).__init__(params, {})
        self.inner_optimizer = inner_optimizer
        self.use_scheduled_lookahead_stepsize = use_scheduled_lookahead_stepsize
        self.lookahead_stepsize = lookahead_stepsize
        self.lookahead_ema = lookahead_ema
        self.prefill_steps = prefill_steps
        self.rest_steps = rest_steps
        self.it = 0
        self.lookahead_status = False
        self.current_lookahead_stepsize = 0
        self.gset, self.g_mult = set(), 1.0   # configure_group (PR #398)
        self.initialize_buffers()

    def configure_group(self, params, mult):
        """One parameter group jumps mult times the global jump (in the global window)."""
        self.gset, self.g_mult = set(params), mult

    def __setstate__(self, state):
        super(EMA_Nesterov, self).__setstate__(state)

    @torch.no_grad()
    def initialize_buffers(self):
        for group in self.param_groups:
            for p in group['params']:
                param_state = self.state[p]
                if 'prev_params' not in param_state:
                    param_state['prev_params'] = (p.clone(), self.it)

                if 'lookahead_buffer' not in param_state:
                    param_state['lookahead_buffer'] = (torch.zeros_like(p), -1)

    def get_lr_lambda(self):
        if isinstance(self.inner_optimizer, list):
            lr_lambda = self.inner_optimizer[0].param_groups[0]["lr"] / self.inner_optimizer[0].param_groups[0]["initial_lr"]
        else:
            lr_lambda = self.inner_optimizer.param_groups[0]["lr"] / self.inner_optimizer.param_groups[0]["initial_lr"]
        return lr_lambda

    @torch.no_grad()
    def lookahead_step(self):
        """Performs nesterov's lookahead."""
        if self.use_scheduled_lookahead_stepsize:
            lookahead_stepsize = self.lookahead_stepsize * self.get_lr_lambda()
        else:
            lookahead_stepsize = self.lookahead_stepsize
        self.current_lookahead_stepsize = lookahead_stepsize

        for group in self.param_groups:
            for p in group['params']:

                param_state = self.state[p]

                lookahead = param_state['lookahead_buffer'][0]

                p.add_(lookahead, alpha=lookahead_stepsize * self.g_mult if p in self.gset else lookahead_stepsize)



    @torch.no_grad()
    def accum_lookahead(self):
        """Update nesterov's lookahead direction."""
        lookahead_ema = self.lookahead_ema
        for group in self.param_groups:
            for p in group['params']:
                param_state = self.state[p]
                look = p.add(param_state['prev_params'][0], alpha=-1)

                # update lookahead buffer
                buf = param_state['lookahead_buffer'][0]

                param_state['lookahead_buffer'] = (buf.lerp_(look, 1 - lookahead_ema), self.it) # m^{t+1} = beta * m^t + (1-beta) * look

                # update prev_params buffer
                param_state['prev_params'] = (param_state['prev_params'][0].copy_(p), self.it)


    @torch.no_grad()
    def nesterov_step(self):
        if self.it + 1 > self.prefill_steps and self.it < self.rest_steps and not self.lookahead_status:
            self.lookahead_step()
        else:
            self.current_lookahead_stepsize = 0
        self.lookahead_status = True

    @torch.no_grad()
    def step(self):
        if not self.lookahead_status:
            raise ValueError("optimizer.nesterov_step() should be invoked before model forward pass.")
        if isinstance(self.inner_optimizer, list):
            for opt in self.inner_optimizer:
                opt.step()
        else:
            self.inner_optimizer.step()

        self.accum_lookahead()

        self.lookahead_status = False
        self.it += 1


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
torch.manual_seed(SEED)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    log_dir = LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = str(log_dir / f"{uuid.uuid4()}.txt")
    print(logfile, flush=True)

def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s, flush=True)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")
print0(f"Running on device_name={torch.cuda.get_device_name(device)} with world_size={dist.get_world_size()}")
print0(f"Run UTC timestamp={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
print0(f"Using seed={SEED}")
print0(f"Experiment={EXPERIMENT_NAME}")
print0(f"Intuition={EXPERIMENT_INTUITION}")
print0("SOAP runs on all all_hidden matrices for the whole run at frequency 1.")
print0(f"Schedule uses hardcoded PR 287 cooldown constants with train_steps={FINAL_TRAIN_STEPS}, schedule_steps={FINAL_SCHEDULE_STEPS}.")
print0(
    f"Using phase_advance={PHASE_ADVANCE} from step {PHASE_SWITCH_STEP}, "
    f"tailema_start={TAILEMA_START}, and tailema_tau={TAILEMA_TAU}."
)
print0(
    f"Using tail blends first={TAILEMA_LAMBDA_FIRST}, blocks={TAILEMA_LAMBDA_BLOCKS}, "
    f"aux={TAILEMA_LAMBDA_AUX}, proj={TAILEMA_LAMBDA_PROJ}."
)
print0(f"Using mu={MU}")
print0(f"Using muon_lr={MUON_LR}")
print0(f"Using target_uw={TARGET_UW}")
print0(f"Using soap_target_uw={SOAP_TARGET_UW}")
print0(f"Using nonsoap_target_uw={NONSOAP_TARGET_UW}")
print0(f"Using soap_beta2={SOAP_BETA2}")
print0(f"Using soap_precondition_frequency={SOAP_PRECONDITION_FREQUENCY}")
print0(f"Using soap_denom_power={SOAP_DENOM_POWER}")
print0(f"Using attn_early_trust_floor={ATTN_EARLY_TRUST_FLOOR}")
print0(f"Using attn_early_trust_cap={ATTN_EARLY_TRUST_CAP}")
print0(f"Using attn_trust_floor_end_step={ATTN_TRUST_FLOOR_END_STEP}")
print0(f"Using attn_trust_floor_fade_end_step={ATTN_TRUST_FLOOR_FADE_END_STEP}")
print0(f"Using attn_trust_min_agree={ATTN_TRUST_MIN_AGREE}")
print0(f"Using attn_trust_min_grad_align={ATTN_TRUST_MIN_GRAD_ALIGN}")
print0(f"Using attn_trust_power={ATTN_TRUST_POWER}")
print0(f"Using radial_outward_scale={RADIAL_OUTWARD_SCALE}")
print0(f"Using radial_inward_scale={RADIAL_INWARD_SCALE}")
print0(
    "Output KFAC "
    f"collect_start={OUTPUT_KFAC_COLLECT_START} apply_start={OUTPUT_KFAC_APPLY_START} "
    f"ramp_end={OUTPUT_KFAC_RAMP_END} end={OUTPUT_KFAC_END} "
    f"strength={OUTPUT_KFAC_INITIAL_STRENGTH}->{OUTPUT_KFAC_STRENGTH} "
    f"damping={OUTPUT_KFAC_INITIAL_DAMPING}->{OUTPUT_KFAC_DAMPING} "
    f"dual_timescale={OUTPUT_KFAC_DUAL_TIMESCALE}"
)
if OUTPUT_KFAC_DUAL_TIMESCALE:
    print0(
        f"Output KFAC covariance betas={OUTPUT_KFAC_FAST_BETA},{OUTPUT_KFAC_SLOW_BETA} "
        f"fast_weight={OUTPUT_KFAC_FAST_WEIGHT}"
    )
print0("Dampened radial gradient component is applied before the u/w floor; post-step radius is corrected to remove tangent drift.")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


########################################
#       Init & Optim Hyperparams       #
########################################

# we want to minimize this while still reaching 3.28 val loss
train_steps = FINAL_TRAIN_STEPS
# Speed: stop the loop early (trajectory-preserving -- schedule constants stay at FINAL_TRAIN_STEPS,
# so evals at steps <= STOP_STEP are IDENTICAL to the full run). Target boundary ~2775 only needs evals
# up to ~2800-2850, so STOP_STEP=2850 saves the unused 2850-2900 tail. Default = full run.
STOP_STEP = int(os.environ.get("STOP_STEP", FINAL_TRAIN_STEPS))   # default: full schedule; set env to early-stop
val_regular_interval = 125
# dense val every 5 steps over [2400, 2800] (the SOAP-Shampoo step reaches the target
# zone earlier than record-384's [2500, 2800]; the same fixed schedule for every seed,
# per the track-3 val-printing rule), then sparser to 2900.
extra_val_steps = set(range(2370, 2805, 5)) | {2810, 2820, 2830, 2840, 2850, 2860, 2870, 2880, 2890, 2895, 2900}

# initialize model parameters
for name, p in model.named_parameters():
    if "proj" in name:
        p.data.zero_()

# v44: v13 depth-scaled mlp.fc init alpha=0.30 (ported from opus v15)
_DI_FC_ALPHA = 0.30
_NUM_BLOCKS = len(model.blocks)
with torch.no_grad():
    for l_idx, block in enumerate(model.blocks):
        ramp = l_idx / (_NUM_BLOCKS - 1) if _NUM_BLOCKS > 1 else 0.0
        s_l = 1.0 - _DI_FC_ALPHA * ramp
        block.mlp.fc.weight.data.mul_(s_l)

# v44: v14 CGI Rademacher channel-gain split alpha=0.14 (ported from opus v15)
_CGI_ALPHA = 0.125
_CGI_PAIR_FROM_LAYER = 6
_CGI_HEAD_MEAN_SHRINK = 0.50

def headmean_antithetic_pair(shape, *, device, layer_idx: int, seed: int, head_dim: int = HEAD_DIM):
    width = shape[-1]
    if width % head_dim != 0:
        s0 = (torch.randint(0, 2, shape, device=device, dtype=torch.float32) * 2 - 1)
        return s0, -s0
    gen = torch.Generator(device=device)
    gen.manual_seed(0xA9170000 + seed * 1009 + layer_idx * 9176)
    heads0 = []
    heads1 = []
    for _ in range(width // head_dim):
        h0 = (torch.randint(0, 2, (head_dim,), device=device, generator=gen, dtype=torch.int64) * 2 - 1).float()
        plus0 = int((h0 > 0).sum().item())
        plus0 = int(round(head_dim / 2 + _CGI_HEAD_MEAN_SHRINK * (plus0 - head_dim / 2)))
        plus0 = max(0, min(head_dim, plus0))
        h0 = torch.cat([
            torch.ones(plus0, device=device, dtype=torch.float32),
            -torch.ones(head_dim - plus0, device=device, dtype=torch.float32),
        ])
        h0 = h0[torch.randperm(head_dim, device=device, generator=gen)]
        plus1 = head_dim - plus0
        h1 = torch.cat([
            torch.ones(plus1, device=device, dtype=torch.float32),
            -torch.ones(head_dim - plus1, device=device, dtype=torch.float32),
        ])
        h1 = h1[torch.randperm(head_dim, device=device, generator=gen)]
        heads0.append(h0)
        heads1.append(h1)
    return torch.cat(heads0).reshape(shape), torch.cat(heads1).reshape(shape)

with torch.no_grad():
    pair_next = None
    for l_idx, block in enumerate(model.blocks):
        if l_idx >= _CGI_PAIR_FROM_LAYER and (l_idx - _CGI_PAIR_FROM_LAYER) % 2 == 1:
            s = pair_next
            pair_next = None
        elif l_idx >= _CGI_PAIR_FROM_LAYER:
            s, pair_next = headmean_antithetic_pair(
                block.norm1.gains.shape,
                device=block.norm1.gains.device,
                layer_idx=l_idx,
                seed=SEED,
            )
        else:
            s = (torch.randint(0, 2, block.norm1.gains.shape,
                               device=block.norm1.gains.device, dtype=torch.float32) * 2 - 1)
        block.norm1.gains.data.copy_((1.0 - _CGI_ALPHA * s).to(block.norm1.gains.dtype))
        block.norm2.gains.data.copy_((1.0 + _CGI_ALPHA * s).to(block.norm2.gains.dtype))

# t3: isotropic-spectrum init. W <- (||W||_F / sqrt(min(m,n))) * qf(W) for q/k/v/mlp.fc,
# qf = sign-fixed Q factor of QR(W) (of W^T if m<n). Frobenius norm (incl. depth-scaled fc) preserved.
def _srank(W):
    A = W.detach().float()
    return (A.norm().square() / torch.linalg.matrix_norm(A, ord=2).square()).item()

_ISO_SRANK_BEFORE = _srank(model.blocks[0].attn.q.weight)
with torch.no_grad():
    for block in model.blocks:
        for W in (block.attn.q.weight, block.attn.k.weight, block.attn.v.weight, block.mlp.fc.weight):
            A = W.data.float()
            tr = A.size(0) < A.size(1)
            B = A.mT if tr else A
            Q, R = torch.linalg.qr(B)
            d = torch.diagonal(R)
            Q = Q * torch.where(d < 0, -torch.ones_like(d), torch.ones_like(d))
            Q = Q.mT if tr else Q
            W.data.copy_((Q * (A.norm() / math.sqrt(min(A.shape)))).to(W.dtype))
print0(f"iso_init: block0 q srank before={_ISO_SRANK_BEFORE:.1f} after={_srank(model.blocks[0].attn.q.weight):.1f}", console=True)

# create the optimizer(s)
optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.3),
                    dict(params=[model.proj.weight], lr=HEAD_LR_MULT/320)],
                   betas=(0.8, 0.99), eps=1e-10, weight_decay=0, fused=True)
gain_aux_params = [p for n, p in model.named_parameters() if p.ndim < 2 and n.endswith(".gains")]
attn_proj_bias_params = [p for n, p in model.named_parameters() if n.endswith(".attn.proj.bias")]
other_aux_params = [p for n, p in model.named_parameters()
                    if p.ndim < 2 and not n.endswith(".gains")
                    and not n.endswith(".attn.proj.bias")]
# Aux (<2D) param groups. CenterShrink with rho=1.0 is plain (bias-correction-free)
# Adam, so this is the minimal `Adam` class above with the per-group betas preserved.
# NOTE: we do NOT use torch.optim.AdamW here because AdamW applies (1-beta^t) bias
# correction, which CenterShrinkAdam does not -- they are not equivalent.
optimizer3 = Adam([
        dict(params=gain_aux_params, lr=0.01 * AUX_LR_MULT, betas=(0.8, 0.99)),
        dict(params=other_aux_params, lr=0.01 * AUX_LR_MULT, betas=(0.8, 0.997)),
        dict(params=attn_proj_bias_params, lr=0.01 * AUX_LR_MULT, betas=(0.8, 0.9965)),
    ],
    lr=0.01, betas=(0.8, 0.99), eps=1e-10)
# Skylight-001: NorMuon-lite (per-row variance) + u/w-floor + lr=0.0375.
optimizer2 = Muon([(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2],
                  lr=MUON_LR, mu=MU)
optimizers = [optimizer1, optimizer2, optimizer3]

class FP32MasterEmbedAdam:
    """Adam (torch AdamW semantics, wd=0) on an fp32 master copy of the bf16 embedding.
    The embedding group of optimizer1 is run at lr=0 (it keeps the schedule); external writes
    to the parameter (EMA-Nesterov lookahead) are absorbed into the master before each step."""
    def __init__(self, opt, group_idx=0):
        self.opt, self.group_idx = opt, group_idx
        self.p = opt.param_groups[group_idx]["params"][0]
        self.st = None

    @torch.no_grad()
    def step(self):
        if optimizer2.step_count < EMB_FP32_START:
            return self._orig_step()  # plain bf16 AdamW before the switch
        p, g0 = self.p, self.opt.param_groups[self.group_idx]  # look up each step: load_state_dict replaces group dicts
        lr = g0["lr"]
        beta1, beta2 = g0["betas"]
        if self.st is None:
            st = self.opt.state.get(p, {})
            self.st = dict(master=p.detach().float().clone(),
                           m=st["exp_avg"].float().clone() if "exp_avg" in st else torch.zeros_like(p, dtype=torch.float32),
                           v=st["exp_avg_sq"].float().clone() if "exp_avg_sq" in st else torch.zeros_like(p, dtype=torch.float32),
                           t=int(st["step"].item()) if "step" in st else 0,
                           written=p.detach().clone())
        S = self.st
        S["master"].add_(p.float() - S["written"].float())
        g0["lr"] = 0.0
        self._orig_step()
        g0["lr"] = lr
        grad = p.grad.float()
        S["t"] += 1
        S["m"].lerp_(grad, 1 - beta1)
        S["v"].lerp_(grad.square(), 1 - beta2)
        denom = (S["v"] / (1 - beta2 ** S["t"])).sqrt().add_(g0["eps"])
        S["master"].addcdiv_(S["m"], denom, value=-lr / (1 - beta1 ** S["t"]))
        p.copy_(S["master"].to(p.dtype))
        S["written"] = p.detach().clone()

class HeadEigenAdam:
    """One-sided SOAP for the output head: from HEAD_SOAP_START, Adam (torch AdamW semantics, wd=0)
    runs in the eigenbasis of an EMA of the head gradient's right covariance G^T G / V (768 x 768),
    refreshed every HEAD_SOAP_REFRESH steps (moments are rotated into the new basis). Replaces the
    output-KFAC gradient mix and the head's diagonal Adam. The head group of optimizer1 is run at lr=0."""
    def __init__(self, opt, group_idx=1):
        self.opt, self.group_idx = opt, group_idx
        self.p = opt.param_groups[group_idx]["params"][0]
        self.st = None

    @torch.no_grad()
    def step(self):
        if optimizer2.step_count < HEAD_SOAP_START:
            return self._orig_step()
        p, g1 = self.p, self.opt.param_groups[self.group_idx]
        lr = g1["lr"]
        beta1, beta2 = g1["betas"]
        G = p.grad.float()
        cov = G.mT @ G / G.size(0)
        if self.st is None:
            st = self.opt.state.get(p, {})
            _, Q = torch.linalg.eigh(cov + 1e-30 * torch.eye(cov.size(0), device=cov.device))
            m = st["exp_avg"].float() if "exp_avg" in st else torch.zeros_like(G)
            v = st["exp_avg_sq"].float() if "exp_avg_sq" in st else torch.zeros_like(G)
            self.st = dict(C=cov.clone(), Q=Q, m=m @ Q, v=v @ (Q * Q),
                           t=int(st["step"].item()) if "step" in st else 0, k=0)
        else:
            S = self.st
            S["C"].lerp_(cov, 1 - HEAD_SOAP_BETA)
            S["k"] += 1
            h_ref = HEAD_SOAP_REFRESH_COOL if optimizer2.step_count >= HEAD_POLAR_START else HEAD_SOAP_REFRESH
            if S["k"] % h_ref == 0:
                _, Qn = torch.linalg.eigh(S["C"])
                R_ = S["Q"].mT @ Qn
                S["m"], S["v"], S["Q"] = S["m"] @ R_, S["v"] @ (R_ * R_), Qn
        S = self.st
        g1["lr"] = 0.0
        self._orig_step()
        g1["lr"] = lr
        gr = G @ S["Q"]
        S["t"] += 1
        S["m"].lerp_(gr, 1 - beta1)
        S["v"].lerp_(gr.square(), 1 - beta2)
        upd = (S["m"] / (1 - beta1 ** S["t"])) / ((S["v"] / (1 - beta2 ** S["t"])).sqrt() + g1["eps"])
        upd_full = upd @ S["Q"].mT
        if optimizer2.step_count >= HEAD_POLAR_START:
            gh = upd_full.mT @ upd_full
            gh.diagonal().add_(1e-6 * gh.diagonal().mean().clamp_min(1e-20))
            ev, evec = torch.linalg.eigh(gh)
            up_p = upd_full @ ((evec * ev.clamp_min(1e-20).rsqrt().unsqueeze(0)) @ evec.mT)
            un = upd_full.norm().clamp_min(1e-20)
            up_p.mul_(un / up_p.norm().clamp_min(1e-20))
            up_b = upd_full.lerp(up_p, HEAD_POLAR_BLEND)
            upd_full = up_b * (un / up_b.norm().clamp_min(1e-20))
        p.add_(upd_full.to(p.dtype), alpha=-lr)

HEAD_SOAP_START = 1000
HEAD_SOAP_BETA = 0.95
HEAD_SOAP_REFRESH = 8
head_eigen = HeadEigenAdam(optimizer1, 1)
head_eigen._orig_step = optimizer1.step
optimizer1.step = head_eigen.step
embed_master = FP32MasterEmbedAdam(optimizer1, 0)
embed_master._orig_step = optimizer1.step
optimizer1.step = embed_master.step
optimizers = [EMA_Nesterov(
        [p for p in model.parameters()],
        optimizers,
        lookahead_stepsize=0.3,
        use_scheduled_lookahead_stepsize=True,
        lookahead_ema=0.99,
        prefill_steps=300,
        rest_steps=train_steps - 950 - PHASE_ADVANCE,
    )]
assert set(p for opt in optimizers for group in opt.param_groups
           for p in group["params"]) == set(model.parameters())
optimizers[0].configure_group([p for n, p in model.named_parameters() if "norm" in n and n.endswith("gains")], ENA_G_MULT)
for opt in optimizers[0].inner_optimizer:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
optimizer1.param_groups[0]["power_c"] = ADAM_EMBED_POWER_C
optimizer1.param_groups[1]["power_c"] = ADAM_PROJ_POWER_C * HEAD_LR_MULT
optimizer3.param_groups[0]["power_c"] = ADAM_OTHER_POWER_C * AUX_LR_MULT
optimizer3.param_groups[1]["power_c"] = ADAM_OTHER_POWER_C * AUX_LR_MULT
optimizer3.param_groups[2]["power_c"] = ADAM_OTHER_POWER_C * AUX_LR_MULT
optimizer2.param_groups[0]["power_c"] = MUON_POWER_C

# learning rate schedule: stable then decay
def _phase_advance_at_step(step):
    return PHASE_ADVANCE if step >= PHASE_SWITCH_STEP else 0


def _lr(step, initial_lr, power_c, power=1.0):
    t_end = FINAL_TRAIN_STEPS - _phase_advance_at_step(step)
    flat_lr = initial_lr
    downward_lr = power_c * max(0.0, t_end - step) ** power
    return min(flat_lr, downward_lr)

# v49: v15 Muon mu schedule (warmup 0.85->0.95 over 300 steps, cooldown 0.95->0.85 over last 50)
_MU_MIN = 0.85
_MU_MAX = 0.95
_MU_WARMUP_STEPS = 300
# Muon-momentum cooldown horizon (mu 0.95->0.85 over the last N steps).
_MU_COOLDOWN_STEPS = 200   # tuned (mu-cooldown extended; original 100)

def _muon_mu_at_step(step, train_steps):
    cd_start = train_steps - _MU_COOLDOWN_STEPS
    if step < _MU_WARMUP_STEPS:
        frac = step / max(_MU_WARMUP_STEPS, 1)
        return _MU_MIN + frac * (_MU_MAX - _MU_MIN)
    elif step > cd_start:
        frac = (step - cd_start) / max(_MU_COOLDOWN_STEPS, 1)
        return _MU_MAX - frac * (_MU_MAX - _MU_MIN)
    else:
        return _MU_MAX

def set_hparams(step):
    phase_advance = _phase_advance_at_step(step)
    schedule_steps = FINAL_TRAIN_STEPS - phase_advance
    progress = step / schedule_steps
    # progress >= 1 is allowed when t_end (FINAL_SCHEDULE_STEPS) < train end: LR is clamped to 0
    # by _lr's max(0, t_end-step) for those tail steps (the harmless frozen coast).
    assert 0 <= progress
    mu = _muon_mu_at_step(step, schedule_steps)
    for opt in optimizers[0].inner_optimizer:
        for group in opt.param_groups:
            group["lr"] = _lr(step, group["initial_lr"], group["power_c"], FINAL_LR_POWER)
    for group in optimizer2.param_groups:
        group["mu"] = mu





_output_kfac_accum = None
_output_kfac_count = None
_output_kfac_cov = None
_output_kfac_cov_fast = None
_output_kfac_cov_slow = None
_output_kfac_inverse_power = None
_output_kfac_hook_handle = None

@torch.compiler.disable
@torch.no_grad()
def _output_kfac_hook(module, inputs, output):
    step = optimizer2.step_count
    if not model.training or not OUTPUT_KFAC_COLLECT_START <= step < OUTPUT_KFAC_END:
        return
    x = inputs[0].detach().flatten(0, -2)[::OUTPUT_KFAC_SUBSAMPLE].float()
    _output_kfac_accum.addmm_(x.mT, x)
    _output_kfac_count.add_(x.size(0))

@torch.no_grad()
def _enable_output_kfac(step):
    global _output_kfac_accum, _output_kfac_count, _output_kfac_hook_handle
    if _output_kfac_hook_handle is not None or step < OUTPUT_KFAC_COLLECT_START:
        return
    _output_kfac_accum = torch.zeros(768, 768, dtype=torch.float32, device=device)
    _output_kfac_count = torch.zeros((), dtype=torch.float32, device=device)
    _output_kfac_hook_handle = model.proj.register_forward_hook(_output_kfac_hook)
    torch.compiler.reset()

def _output_kfac_schedule(step):
    if OUTPUT_KFAC_RAMP_END <= OUTPUT_KFAC_APPLY_START:
        return OUTPUT_KFAC_STRENGTH, OUTPUT_KFAC_DAMPING
    ramp = min(1.0, max(0.0, (step - OUTPUT_KFAC_APPLY_START) /
                            (OUTPUT_KFAC_RAMP_END - OUTPUT_KFAC_APPLY_START)))
    strength = OUTPUT_KFAC_INITIAL_STRENGTH + ramp * (
        OUTPUT_KFAC_STRENGTH - OUTPUT_KFAC_INITIAL_STRENGTH
    )
    damping = OUTPUT_KFAC_INITIAL_DAMPING + ramp * (
        OUTPUT_KFAC_DAMPING - OUTPUT_KFAC_INITIAL_DAMPING
    )
    return strength, damping

@torch.no_grad()
def _apply_output_kfac(step):
    global _output_kfac_cov, _output_kfac_cov_fast, _output_kfac_cov_slow
    global _output_kfac_inverse_power
    if not OUTPUT_KFAC_COLLECT_START <= step < OUTPUT_KFAC_END:
        return
    if step == OUTPUT_KFAC_COLLECT_START:
        assert _output_kfac_count.item() > 0, "output KFAC hook did not capture activations"

    dist.all_reduce(_output_kfac_accum, op=dist.ReduceOp.SUM)
    dist.all_reduce(_output_kfac_count, op=dist.ReduceOp.SUM)
    batch_cov = _output_kfac_accum / _output_kfac_count.clamp_min(1.0)
    if OUTPUT_KFAC_DUAL_TIMESCALE:
        if _output_kfac_cov_fast is None:
            _output_kfac_cov_fast = batch_cov.clone()
            _output_kfac_cov_slow = batch_cov.clone()
        else:
            _output_kfac_cov_fast.lerp_(batch_cov, 1.0 - OUTPUT_KFAC_FAST_BETA)
            _output_kfac_cov_slow.lerp_(batch_cov, 1.0 - OUTPUT_KFAC_SLOW_BETA)
        _output_kfac_cov = torch.lerp(
            _output_kfac_cov_slow,
            _output_kfac_cov_fast,
            OUTPUT_KFAC_FAST_WEIGHT,
        )
    elif _output_kfac_cov is None:
        _output_kfac_cov = batch_cov.clone()
    else:
        _output_kfac_cov.lerp_(batch_cov, 1.0 - OUTPUT_KFAC_BETA)
    _output_kfac_accum.zero_()
    _output_kfac_count.zero_()

    if step < OUTPUT_KFAC_APPLY_START:
        return

    strength, damping_fraction = _output_kfac_schedule(step)
    if _output_kfac_inverse_power is None or (step - OUTPUT_KFAC_APPLY_START) % OUTPUT_KFAC_REFRESH == 0:
        eigenvalues, eigenvectors = torch.linalg.eigh(_output_kfac_cov)
        damping = damping_fraction * eigenvalues.mean().clamp_min(1e-8)
        scales = (eigenvalues.clamp_min(0.0) + damping).pow(-OUTPUT_KFAC_POWER)
        _output_kfac_inverse_power = (eigenvectors * scales.unsqueeze(0)) @ eigenvectors.mT

    grad = model.proj.weight.grad
    raw = grad.float()
    natural = raw @ _output_kfac_inverse_power
    raw_norm = raw.norm()
    natural.mul_(raw_norm / natural.norm().clamp_min(1e-12))
    mixed = raw.lerp(natural, strength)
    mixed.mul_(raw_norm / mixed.norm().clamp_min(1e-12))
    grad.copy_(mixed.to(grad.dtype))

########################################
#        Training and Validation       #
########################################

import types
_kfac_blocks = [m for m in model.blocks.modules() if isinstance(m, Linear)]
_kfac_enabled = False

@torch.no_grad()
def _enable_block_kfac(step):
    global _kfac_enabled
    if _kfac_enabled or step < KFAC_START:
        return
    for m in _kfac_blocks:
        m._kfac_a = torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=device)
        m._kfac_s = torch.zeros(m.out_features, m.out_features, dtype=torch.float32, device=device)
        m._kfac_cnt = torch.zeros((), dtype=torch.float32, device=device)
        m.weight._kfac_a = m._kfac_a
        m.weight._kfac_s = m._kfac_s
        m.weight._kfac_cnt = m._kfac_cnt
        m.forward = types.MethodType(_kfac_linear_forward, m)
    _kfac_enabled = True
    torch.compiler.reset()

_tailema = None

for p in model.parameters():
    dist.broadcast(p.detach(), 0)
# start the clock
training_time = 0
dist.barrier()
t0 = time.perf_counter()
for step in range(train_steps + 1):

    # --------------- VALIDATION SECTION -----------------
    should_validate = (
        step == train_steps
        or step == STOP_STEP
        or (step > 0 and step % val_regular_interval == 0)
        or step in extra_val_steps
    )
    if should_validate:
        # stop the clock
        dist.barrier()
        training_time += time.perf_counter() - t0
        model.eval()
        val_loss = 0
        with torch.no_grad():
            assert len(val_inputs) % mbs == 0
            for i in range(len(val_inputs) // mbs):
                val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        val_loss /= val_tokens
        # Evaluate the fixed groupwise blend of live and tail-EMA weights.
        val_ema_loss = val_loss
        if _tailema is None and track3_scorer is not None:
            track3_scorer.hand_over(step, model)  # no blend yet: val_ema_loss is the raw weights'
        if _tailema is not None:
            with torch.no_grad():
                stash = [p.detach().clone() for p in model.parameters()]
                for j, (name, p) in enumerate(model.named_parameters()):
                    if _tailema[j] is not None:
                        blend = _tailema_blend_for_parameter(name, p)
                        p.copy_(((1.0 - blend) * p.float() + blend * _tailema[j]).to(p.dtype))
                val_ema_loss = 0
                for i in range(len(val_inputs) // mbs):
                    val_ema_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
                dist.all_reduce(val_ema_loss, op=dist.ReduceOp.SUM)
                val_ema_loss /= val_tokens
                if track3_scorer is not None:
                    track3_scorer.hand_over(step, model)  # the blend val_ema_loss measured
                for p, s in zip(model.parameters(), stash):
                    p.copy_(s)
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} val_ema_loss:{val_ema_loss:.5f} train_time:{training_time:.3f}s"
               + f" step_avg:{1000*training_time/max(step, 1):.2f}ms", console=True)
        model.train()
        # start the clock again
        dist.barrier()
        t0 = time.perf_counter()

    if step >= STOP_STEP:
        break

    # --------------- TRAINING SECTION -----------------
    _enable_block_kfac(step)
    inputs, targets = next(train_loader)
    # accumulate across microbatches in case we are running with fewer than 8 gpus
    assert len(inputs) % mbs == 0
    optimizers[0].nesterov_step()
    anchor_gamma = ANCHOR_GAMMA * min(1.0, max(0.0, (step - ANCHOR_START) / ANCHOR_RAMP)) if _tailema is not None else 0.0
    anchor_stash = []
    if anchor_gamma > 0:
        with torch.no_grad():
            for j, p in enumerate(model.parameters()):
                if _tailema[j] is not None:
                    anchor_stash.append((p, p.detach().clone()))
                    p.copy_((p.float() + anchor_gamma * (p.float() - _tailema[j])).to(p.dtype))
    for i in range(len(inputs) // mbs):
        loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])
        # NaN guard: catch divergence the step it happens, not 750 steps later.
        if not torch.isfinite(loss).all():
            raise RuntimeError(f"non-finite train loss at step {step} mb {i}: {loss.item()}")
        loss.backward()
    with torch.no_grad():
        for p, theta in anchor_stash:
            p.copy_(theta)
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    if _kfac_enabled and dist.get_world_size() > 1:
        for _m in _kfac_blocks:
            dist.all_reduce(_m._kfac_a, op=dist.ReduceOp.SUM)
            dist.all_reduce(_m._kfac_s, op=dist.ReduceOp.SUM)
            dist.all_reduce(_m._kfac_cnt, op=dist.ReduceOp.SUM)
    # set optimization hyperparameters and take a step
    set_hparams(step)
    for opt in optimizers:
        opt.step()
    if _kfac_enabled:
        for _m in _kfac_blocks:
            _m._kfac_a.zero_()
            _m._kfac_s.zero_()
            _m._kfac_cnt.zero_()
    model.zero_grad(set_to_none=True)
    # (A) Tail-EMA buffer maintenance over the cooldown tail: ema += (w - ema)/TAU (exclude the
    # token embedding). Lazy-init at TAILEMA_START from the live post-step weights.
    if TAILEMA_TAU > 0 and TAILEMA_START <= (step + 1) < TAILEMA_END:
        if _tailema is None:
            _tailema = [(embed_master.st["master"].clone() if p is model.embed.weight else p.detach().float().clone())
                        for p in model.parameters()]
        else:
            for j, p in enumerate(model.parameters()):
                src = embed_master.st["master"] if p is model.embed.weight else p.detach().float()
                _tailema[j].add_(src - _tailema[j], alpha=1.0 / TAILEMA_TAU)
    if TRAIN_PROGRESS_INTERVAL > 0 and (step + 1) % TRAIN_PROGRESS_INTERVAL == 0:
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()

"""Track 3 Heavyball MuonH (#267) trainer.

Direction preparation is separate from the hyperball weight update.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


def hyperball_step(W: Tensor, direction: Tensor, lr: float, eps: float = 1e-10) -> Tensor:
    """Take the ordinary H step; preserve the upstream scalar operation order."""
    p_norm = W.norm()
    u_norm = direction.norm()
    new_param = W - lr * direction * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    return new_param / new_norm * p_norm

import argparse
import math
import os
import torch


def combined_frobenius_norm(matrices):
    return torch.stack([m.to(torch.float64 if m.dtype == torch.float64 else torch.float32).square().sum()
                        for m in matrices]).sum().sqrt()


def adaptive_radius_arguments(family):
    heavy = family == 'heavyball'
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden_optimizer', choices=['baseline', 'adaptive_radius'], default='baseline')
    parser.add_argument('--train_steps', type=int, default=None)
    parser.add_argument('--onset', type=int, default=716 if heavy else 0)
    parser.add_argument('--rho', type=float, default=.72 if heavy else .4406592755896758)
    parser.add_argument('--peak_lr', type=float, default=.018)
    parser.add_argument('--initial_radius', type=float, default=1.681792830507429 if heavy else 1.)
    parser.add_argument('--seed', type=int, default=None)
    if heavy:
        parser.add_argument('--beta', type=float, default=.95)
    args = parser.parse_args()
    if args.train_steps is None:
        args.train_steps = (3205 if heavy else 4760) if args.hidden_optimizer == 'adaptive_radius' else (3325 if heavy else 4875)
    if args.hidden_optimizer == 'adaptive_radius':
        if args.seed is None:
            args.seed = 151400 if heavy else 0
        configure_adaptive_radius_runtime(args, highest=not heavy)
    return args


def configure_adaptive_radius_runtime(args, *, highest=False):
    if not 0 <= args.onset < args.train_steps or not math.isfinite(args.initial_radius) or args.initial_radius <= 0:
        raise ValueError('Adaptive radius requires a valid onset and positive initial radius')
    if torch.cuda.is_initialized():
        raise RuntimeError('Configure adaptive-radius runtime before CUDA initialization')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8') != ':4096:8':
        raise RuntimeError('Adaptive radius requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['TORCHINDUCTOR_DETERMINISTIC'] = '1'
    import torch._inductor.config as inductor
    inductor.deterministic = True
    inductor.max_autotune = False
    inductor.max_autotune_gemm = False
    inductor.coordinate_descent_tuning = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.set_float32_matmul_precision('highest' if highest else 'high')
    torch.use_deterministic_algorithms(True)


class AdaptiveRadiusHyperball:
    """Use AdamH/MuonH directions to adapt radii and apply the hyperball update.

    Providers expose prepare_directions(), which advances optimizer history
    without moving weights. Their step() is never called by this wrapper.
    """
    def __init__(self, direction_optimizers, named_weights, rho, onset):
        if not math.isfinite(rho) or rho < 0 or type(onset) is not int or onset < 0:
            raise ValueError('rho/onset must be finite and nonnegative')
        self.direction_optimizers = list(direction_optimizers)
        self.named_weights = dict(named_weights)
        self.param_groups = [g for opt in self.direction_optimizers for g in opt.param_groups]
        if set(self.named_weights.values()) != {p for g in self.param_groups for p in g['params']}:
            raise ValueError('Name exactly the hidden matrices across all optimizers')
        self.rho, self.onset, self.updates = rho, onset, 0

    @torch.no_grad()
    def step(self):
        weights = list(self.named_weights.values())
        gradients = {w: w.grad.detach() for w in weights}
        directions = self._prepare_directions_once()
        learning_rates = {w: g['lr'] for g in self.param_groups for w in g['params']}
        ordinary_displacement_norm = combined_frobenius_norm([
            hyperball_step(w, directions[w], learning_rates[w]) - w for w in weights])
        active_rho = self.rho if self.updates >= self.onset else 0.
        radii, new_radii, radius_change_norm = self._compute_new_radii(
            weights, gradients, ordinary_displacement_norm, active_rho)
        self._apply_radius_and_hyperball_step(radii, new_radii, directions, learning_rates, active_rho)
        self.updates += 1
        self.metrics = dict(radius_change_norm=radius_change_norm,
                            base_displacement_norm=ordinary_displacement_norm.item(),
                            ordinary_updates=self.updates)

    def _prepare_directions_once(self):
        directions = {}
        for optimizer in self.direction_optimizers:
            directions.update(optimizer.prepare_directions())
        return directions

    def _compute_new_radii(self, weights, gradients, ordinary_displacement_norm, rho):
        """Radius SGD, normalized jointly across all hidden matrices; no weight edits."""
        radii = {w: w.norm() for w in weights}
        if not torch.stack([torch.isfinite(r) & (r > 0) for r in radii.values()]).all():
            raise FloatingPointError('Invalid incoming radius')
        # dL/dr = <W / ||W||, dL/dW>, evaluated before either weight update.
        radius_gradients = {w: ((w / radii[w]) * gradients[w]).sum() for w in weights}
        radius_gradient_norm = combined_frobenius_norm(radius_gradients.values())
        gradient_floor = max(1e-20, 1e-6 * combined_frobenius_norm(gradients.values()).item())
        if not torch.isfinite(radius_gradient_norm) or not torch.isfinite(ordinary_displacement_norm):
            raise FloatingPointError('Nonfinite radial gradient or ordinary displacement')
        step_scale = torch.where(radius_gradient_norm > gradient_floor,
                                rho * ordinary_displacement_norm / radius_gradient_norm.clamp_min(gradient_floor), 0.)
        changes = {w: -step_scale * q for w, q in radius_gradients.items()}
        new_radii = {w: radii[w] + changes[w] for w in weights}
        if not torch.stack([torch.isfinite(r) & (r > 0) for r in new_radii.values()]).all():
            raise FloatingPointError('Updated radius must be finite and positive; no clamp')
        return radii, new_radii, combined_frobenius_norm(changes.values()).item()

    def _apply_radius_and_hyperball_step(self, radii, new_radii, directions, learning_rates, rho):
        for w in radii:
            if rho:
                w.mul_(new_radii[w] / radii[w])
            w.copy_(hyperball_step(w, directions[w], learning_rates[w]))

    def zero_grad(self, set_to_none=True):
        for optimizer in self.direction_optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(mode='adaptive_radius', names=list(self.named_weights), rho=self.rho, onset=self.onset,
                    updates=self.updates, optimizers=[o.state_dict() for o in self.direction_optimizers],
                    optimizer_steps=[getattr(o, '_step', None) for o in self.direction_optimizers])

    def load_state_dict(self, saved):
        if (saved['mode'], saved['names'], saved['rho'], saved['onset']) != ('adaptive_radius', list(self.named_weights), self.rho, self.onset):
            raise ValueError('Adaptive radius checkpoint protocol differs')
        if len(saved['optimizers']) != len(self.direction_optimizers):
            raise ValueError('Optimizer grouping differs')
        for optimizer, state, clock in zip(self.direction_optimizers, saved['optimizers'], saved['optimizer_steps']):
            for current, restored in zip(optimizer.param_groups, state['param_groups']):
                if any(current.get(k) != restored.get(k) for k in ('kernel_start', 'kernel_end')):
                    raise ValueError('Fixed momentum kernels differ')
            optimizer.load_state_dict(state)
            if clock is not None:
                optimizer._step = clock
        self.param_groups = [g for o in self.direction_optimizers for g in o.param_groups]
        self.updates = saved['updates']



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

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update


class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def prepare_directions(self):
        """Advance owned history once; broadcast directions, not updated weights."""
        directions = {}
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                if i % world_size == rank:
                    state = self.state[p]
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad.clone(), state["momentum"], mu=group["mu"])
                else:
                    update = torch.empty_like(p, dtype=torch.bfloat16)
                dist.broadcast(update, src=i % world_size)
                directions[p] = update

        return directions

    @torch.no_grad()
    def step(self):
        directions = self.prepare_directions()
        for group in self.param_groups:
            for W in group["params"]:
                if W in directions:
                    W.copy_(hyperball_step(W, directions[W], group["lr"]))


########################################
#                Setup                 #
########################################

args = adaptive_radius_arguments('heavyball')
if args.hidden_optimizer == 'adaptive_radius':
    muon_update = torch.compile(muon_update._torchdynamo_orig_callable, fullgraph=True, dynamic=False)
# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{uuid.uuid4()}.txt"
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")
print0(f"Running on device_name={torch.cuda.get_device_name(device)} with world_size={dist.get_world_size()}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

if args.hidden_optimizer == 'adaptive_radius':
    torch.manual_seed(args.seed)

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


########################################
#       Init & Optim Hyperparams       #
########################################

# we want to minimize this while still reaching 3.28 val loss
train_steps = args.train_steps

# initialize model parameters. Per-module multipliers on the default nn.Linear Kaiming-uniform
# init (std = 1/sqrt(3*fan_in), so ~0.0208 for fan_in=768 and ~0.0104 for fan_in=3072):
#   - attn.proj.weight (fan_in=768):  default × 1.25 → std ≈ 0.026
#   - mlp.proj.weight  (fan_in=3072): default × 3.0  → std ≈ 0.031
#   - mlp.fc.weight    (fan_in=768):  default × 1.5  → std ≈ 0.031
# qkv weights keep their default init. The vocab head (proj.weight) and all "proj" biases are
# zeroed so initial logits are 0.
for name, p in model.named_parameters():
    if name.endswith(".attn.proj.weight"):
        p.data.mul_(1.25)
    elif name.endswith(".mlp.proj.weight"):
        p.data.mul_(3.0)
    elif name.endswith(".mlp.fc.weight"):
        p.data.mul_(1.5)
    elif name == "proj.weight":
        p.data.zero_()
    elif "proj" in name:
        p.data.zero_()

# split block-level 2D weights by module class. Each shape class gets its own MuonH instance
# (same hyperparameters, but separate optimizers) so each shape gets its own torch.compile
# cache for the Newton-Schulz path.
named_block_params = [(n, p) for n, p in model.named_parameters()
                      if n.startswith("blocks.") and p.ndim >= 2]
qkv_params = [p for n, p in named_block_params
              if n.endswith(".attn.q.weight") or n.endswith(".attn.k.weight") or n.endswith(".attn.v.weight")]
mlp_fc_params = [p for n, p in named_block_params if n.endswith(".mlp.fc.weight")]
attn_proj_params = [p for n, p in named_block_params if n.endswith(".attn.proj.weight")]
mlp_proj_params = [p for n, p in named_block_params if n.endswith(".mlp.proj.weight")]

if args.hidden_optimizer == 'adaptive_radius':
    for p in model.blocks.parameters():
        if p.ndim == 2:
            p.data.mul_(args.initial_radius)

# create the optimizer(s)
optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.3),
                    dict(params=[model.proj.weight], lr=1/320),
                    dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],
                   betas=(0.8, 0.95), eps=1e-10, weight_decay=0, fused=True)
hidden_lr = args.peak_lr if args.hidden_optimizer == 'adaptive_radius' else .018
hidden_beta = args.beta if args.hidden_optimizer == 'adaptive_radius' else .95
optimizer2 = MuonH(qkv_params, lr=hidden_lr, mu=hidden_beta)
optimizer3 = MuonH(mlp_fc_params, lr=hidden_lr, mu=hidden_beta)
optimizer4 = MuonH(attn_proj_params, lr=hidden_lr, mu=hidden_beta)
optimizer5 = MuonH(mlp_proj_params, lr=hidden_lr, mu=hidden_beta)
if args.hidden_optimizer == 'adaptive_radius':
    hidden_optimizer = AdaptiveRadiusHyperball(
        [optimizer2, optimizer3, optimizer4, optimizer5], {name: W for name, W in model.blocks.named_parameters() if W.ndim >= 2},
        rho=args.rho, onset=args.onset)
optimizers = [optimizer1, hidden_optimizer] if args.hidden_optimizer == 'adaptive_radius' else [optimizer1, optimizer2, optimizer3, optimizer4, optimizer5]
for opt in (optimizer2, optimizer3, optimizer4, optimizer5):
    for group in opt.param_groups:
        group["schedule_type"] = "h"
for group in optimizer1.param_groups:
    group["schedule_type"] = "aux"
assert set(p for opt in optimizers for group in opt.param_groups
           for p in group["params"]) == set(model.parameters())
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]

# learning rate schedule: stable then decay. The h (MuonH) groups use full linear cooldown
# over the entire run (cooldown_frac=1.0); the aux (AdamW) group uses a shorter cooldown
# (cooldown_frac=0.4) to keep the embed/head learning longer before tapering.
def set_hparams(step):
    progress = step / train_steps
    assert 0 <= progress < 1
    for opt in optimizers:
        for group in opt.param_groups:
            cooldown_frac = 1.0 if group["schedule_type"] == "h" else 0.4
            if progress < 1 - cooldown_frac:
                eta = 1.0
            else:
                eta = (1 - progress) / cooldown_frac
            group["lr"] = group["initial_lr"] * eta


########################################
#        Training and Validation       #
########################################

for p in model.parameters():
    dist.broadcast(p.detach(), 0)
# start the clock
training_time = 0
dist.barrier()
t0 = time.perf_counter()
for step in range(train_steps + 1):

    # --------------- VALIDATION SECTION -----------------
    if step == train_steps or step % 125 == 0:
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
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
               + f" step_avg:{1000*training_time/max(step, 1):.2f}ms", console=True)
        if args.hidden_optimizer == 'adaptive_radius' and step == train_steps:
            print0(f'final_val_loss:{val_loss.item():.17g}', console=True)
        model.train()
        # start the clock again
        dist.barrier()
        t0 = time.perf_counter()

    if step == train_steps:
        break

    # --------------- TRAINING SECTION -----------------
    inputs, targets = next(train_loader)
    # accumulate across microbatches in case we are running with fewer than 8 gpus
    assert len(inputs) % mbs == 0
    for i in range(len(inputs) // mbs):
        model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    # set optimization hyperparameters and take a step
    set_hparams(step)
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)
    approx_training_time = training_time + (time.perf_counter() - t0)
    print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
           + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()

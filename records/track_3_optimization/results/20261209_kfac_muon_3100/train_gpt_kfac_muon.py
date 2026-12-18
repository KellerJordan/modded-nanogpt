"""train_gpt_kfac_muon.py

K-FAC Muon on the modded-nanogpt Track 3 baseline (PR #323).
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
    files = sorted(Path.cwd().glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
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

@torch.compiler.disable
@torch.no_grad()
def accum_cov_(x: Tensor, accum: Tensor, count: Tensor):
    x = x.detach().flatten(0, -2).float()
    if accum.ndim == 2:
        accum.add_(x.T @ x, alpha=1.0 / x.size(0))
    else:
        n, d = x.size(0), accum.size(-1)
        x = x.reshape(n, 4, d).permute(1, 2, 0)
        accum.add_(torch.bmm(x, x.mT), alpha=1.0 / n)
    count.add_(1)

@torch.no_grad()
def apply_left_q(mat: Tensor, Q: Tensor, transpose: bool = False) -> Tensor:
    if Q.ndim == 2:
        return (Q.T @ mat) if transpose else (Q @ mat)
    return torch.bmm(Q.mT if transpose else Q, mat.reshape(Q.size(0), Q.size(1), mat.size(1))).reshape_as(mat)

@torch.no_grad()
def apply_right_q(mat: Tensor, Q: Tensor, transpose: bool = False) -> Tensor:
    if Q.ndim == 2:
        return (mat @ Q.T) if transpose else (mat @ Q)
    mb = mat.reshape(mat.size(0), Q.size(0), Q.size(1)).permute(1, 0, 2)
    return torch.bmm(mb, Q.mT if transpose else Q).permute(1, 0, 2).reshape_as(mat)

def attach_kfac_stats(model: GPT):
    dev = next(model.parameters()).device
    new_stat = lambda *shape: dict(accum=torch.zeros(*shape, dtype=torch.float32, device=dev),
                                   count=torch.zeros((), dtype=torch.float32, device=dev))
    for block in model.blocks:
        a, m = block.attn, block.mlp
        d = a.q.weight.size(1)
        qkv = new_stat(d, d)
        for mod, ref in ((a.q, qkv), (a.k, qkv), (a.v, qkv), (a.proj, new_stat(d, d)),
                         (m.fc, new_stat(d, d)), (m.proj, new_stat(4, d, d))):
            mod.weight._right_stats_ref = ref
        for mod, ref in ((a.q, new_stat(d, d)), (a.k, new_stat(d, d)), (a.v, new_stat(d, d)),
                         (a.proj, new_stat(d, d)), (m.fc, new_stat(4, d, d)), (m.proj, new_stat(d, d))):
            mod.weight._left_stats_ref = ref

@torch.compiler.disable
def _kfac_fwd_hook(module, inputs, output):
    ref = module.weight._right_stats_ref
    accum_cov_(inputs[0], ref["accum"], ref["count"])

@torch.compiler.disable
def _kfac_bwd_hook(module, grad_input, grad_output):
    if grad_output and grad_output[0] is not None:
        ref = module.weight._left_stats_ref
        accum_cov_(grad_output[0], ref["accum"], ref["count"])

def enable_kfac_hooks(model: GPT):
    handles = []
    for b in model.blocks:
        for m in (b.attn.q, b.attn.proj, b.mlp.fc, b.mlp.proj):
            handles.append(m.register_forward_hook(_kfac_fwd_hook))
        for m in (b.attn.q, b.attn.k, b.attn.v, b.attn.proj, b.mlp.fc, b.mlp.proj):
            handles.append(m.register_full_backward_hook(_kfac_bwd_hook))
    return handles

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    return zeropower_via_newtonschulz5(update)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95,
                 refresh_interval=32, ema_alpha=0.05, inner_power=0.25, outer_lm_power=0.25):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.global_step, self.cooldown_c, self._has_inv = 0, 0.0, False
        self.refresh_interval, self.ema_alpha = refresh_interval, ema_alpha
        self.inner_power, self.outer_lm_power = inner_power, outer_lm_power
        self._right_stats, self._left_stats = [], []

    @staticmethod
    def _eye_(x: Tensor, value: float):
        x.zero_()
        x.diagonal(dim1=-2, dim2=-1).fill_(value)

    @torch.no_grad()
    def attach_kfac(self):
        rstats, lstats = {}, {}
        for g in self.param_groups:
            for p in g["params"]:
                rref, lref = p._right_stats_ref, p._left_stats_ref
                rstats.setdefault(id(rref["accum"]), rref)
                lstats.setdefault(id(lref["accum"]), lref)
                self.state[p]["right_kfac"] = rstats[id(rref["accum"])]
                self.state[p]["left_kfac"] = lstats[id(lref["accum"])]
        self._right_stats, self._left_stats = list(rstats.values()), list(lstats.values())
        d = self._right_stats[0]["accum"].size(-1)
        dev = self._right_stats[0]["accum"].device
        for side, stats, init_cov in (("right", self._right_stats, 0.001), ("left", self._left_stats, 0.0)):
            n_by = [s["accum"].numel() // (d * d) for s in stats]
            tot = sum(n_by)
            K, cov, Q = torch.empty(tot, d, d, device=dev), torch.zeros(tot, d, d, device=dev), torch.empty(tot, d, d, device=dev)
            evals_norm = torch.ones(tot, d, device=dev)
            setattr(self, f"_{side}_K", K); setattr(self, f"_{side}_cov", cov)
            setattr(self, f"_{side}_Q", Q); setattr(self, f"_{side}_evals_norm", evals_norm)
            setattr(self, f"_{side}_count", torch.empty(len(stats), device=dev))
            if side == "right":
                self._right_m_stat_idx = torch.repeat_interleave(
                    torch.arange(len(stats), device=dev), torch.tensor(n_by, device=dev))
            else:
                self._left_updates = torch.zeros(len(stats), device=dev)
            i = 0
            for s, n in zip(stats, n_by):
                s["n"], s["offset"] = n, i
                s["cov"], s["inv"], s["Q"] = cov[i:i+n].reshape_as(s["accum"]), K[i:i+n].reshape_as(s["accum"]), Q[i:i+n].reshape_as(s["accum"])
                s["evals_norm"] = evals_norm[i:i+n]
                if init_cov > 0:
                    self._eye_(s["cov"], init_cov)
                self._eye_(s["inv"], 1.0); self._eye_(s["Q"], 1.0)
                s["accum"].zero_(); s["count"].zero_()
                i += n

    def is_refresh_step(self, step: int) -> bool:
        return (step + 1) % self.refresh_interval == 0

    @torch.no_grad()
    def _refresh_kfac(self):
        d = self._right_K.size(-1)
        # Right factor A
        K = self._right_K
        for j, s in enumerate(self._right_stats):
            K[s["offset"]:s["offset"]+s["n"]].copy_(s["accum"].reshape(s["n"], d, d))
            self._right_count[j].copy_(s["count"])
        dist.all_reduce(K, op=dist.ReduceOp.SUM); dist.all_reduce(self._right_count, op=dist.ReduceOp.SUM)
        m_cnt = self._right_count[self._right_m_stat_idx]
        K.div_(m_cnt.clamp_min(1).view(-1, 1, 1))
        self._right_cov.lerp_(K, m_cnt.gt(0).view(-1, 1, 1).float() * self.ema_alpha)
        evals_r, evecs_r = torch.linalg.eigh(0.5 * (self._right_cov + self._right_cov.mT))
        evals_r = evals_r.clamp_min(0.0)
        self._right_Q.copy_(evecs_r)
        self._right_evals_norm.copy_(evals_r / evals_r.mean(dim=-1, keepdim=True).clamp_min(1e-30))
        K.copy_(torch.bmm(evecs_r * (evals_r + 1e-8).clamp_min(1e-8).pow(-self.inner_power).unsqueeze(-2), evecs_r.mT))
        for s in self._right_stats:
            s["accum"].zero_(); s["count"].zero_()

        # Left factor S (trace-normalized EMA with bias correction)
        KL = self._left_K
        for j, s in enumerate(self._left_stats):
            KL[s["offset"]:s["offset"]+s["n"]].copy_(s["accum"].reshape(s["n"], d, d))
            self._left_count[j].copy_(s["count"])
        dist.all_reduce(KL, op=dist.ReduceOp.SUM); dist.all_reduce(self._left_count, op=dist.ReduceOp.SUM)
        s_eff = torch.empty_like(self._left_cov)
        for j, s in enumerate(self._left_stats):
            off, n, cnt = s["offset"], s["n"], float(self._left_count[j].item())
            blk = KL[off:off+n]
            mean_tr = float(blk.div_(cnt).diagonal(dim1=-2, dim2=-1).sum().item()) / n if cnt > 0 else 0.0
            if cnt > 0 and mean_tr > 1e-30:
                self._left_cov[off:off+n].lerp_(blk.div_(mean_tr), self.ema_alpha)
                self._left_updates[j].add_(1.0)
            upd = float(self._left_updates[j].item())
            if upd > 0:
                s_eff[off:off+n].copy_(self._left_cov[off:off+n]).div_(max(1.0 - (1.0 - self.ema_alpha) ** upd, 1e-12))
            else:
                self._eye_(s_eff[off:off+n], 1.0 / d)
        evals_l, evecs_l = torch.linalg.eigh(0.5 * (s_eff + s_eff.mT))
        evals_l = evals_l.clamp_min(0.0)
        self._left_Q.copy_(evecs_l)
        self._left_evals_norm.copy_(evals_l / evals_l.mean(dim=-1, keepdim=True).clamp_min(1e-30))
        KL.copy_(torch.bmm(evecs_l * (evals_l + 1e-8).clamp_min(1e-8).pow(-self.inner_power).unsqueeze(-2), evecs_l.mT))
        for s in self._left_stats:
            s["accum"].zero_(); s["count"].zero_()
        self._has_inv = True

    @torch.no_grad()
    def _apply_inner_kfac(self):
        if not self._has_inv:
            return
        for g in self.param_groups:
            for p in g["params"]:
                grad = p.grad.float()
                if grad is not p.grad:
                    p.grad = grad
                p.grad.copy_(apply_right_q(apply_left_q(grad, self.state[p]["left_kfac"]["inv"]),
                                           self.state[p]["right_kfac"]["inv"]))

    @torch.no_grad()
    def _apply_outer_lm(self, p: Tensor, update: Tensor) -> Tensor:
        if not self._has_inv or self.cooldown_c <= 0.0:
            return update
        st = self.state[p]
        q_l, q_r = st["left_kfac"]["Q"], st["right_kfac"]["Q"]
        sc_l = (1.0 + self.cooldown_c * st["left_kfac"]["evals_norm"]).pow(-self.outer_lm_power).reshape(-1)
        sc_r = (1.0 + self.cooldown_c * st["right_kfac"]["evals_norm"]).pow(-self.outer_lm_power).reshape(-1)
        u_f = update.float()
        u_rot = apply_right_q(apply_left_q(u_f, q_l, transpose=True), q_r)
        u_rot.mul_(sc_l[:, None]).mul_(sc_r[None, :])
        u_out = apply_right_q(apply_left_q(u_rot, q_l), q_r, transpose=True)
        return u_out.mul_(u_f.norm().clamp_min(1e-8) / u_out.norm().clamp_min(1e-8)).to(update.dtype)

    @torch.no_grad()
    def step(self):
        if self.is_refresh_step(self.global_step):
            self._refresh_kfac()
        self._apply_inner_kfac()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    update = self._apply_outer_lm(p, update) * (max(1, p.size(-2) / p.size(-1))**0.5)
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])
        self.global_step += 1


########################################
#                Setup                 #
########################################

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
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
attach_kfac_stats(model)
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3100

    # initialize model parameters
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # create the optimizer(s)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.7),
                        dict(params=[model.proj.weight], lr=0.004),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.015)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                      lr=0.0275, weight_decay=0.05)
    optimizer2.attach_kfac()
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=0.7):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        optimizer2.cooldown_c = 1.0 - eta


    ########################################
    #        Training and Validation       #
    ########################################

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # start the clock
    training_time = 0
    last_val_step = 0
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == train_steps or step % val_step_freq == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = 0
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        is_refresh = optimizer2.is_refresh_step(step)
        hooks = enable_kfac_hooks(model) if is_refresh else []
        cur_mbs = min(mbs, 16) if is_refresh else mbs
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % cur_mbs == 0
        for i in range(len(inputs) // cur_mbs):
            x_mb, y_mb = inputs[i*cur_mbs:(i+1)*cur_mbs], targets[i*cur_mbs:(i+1)*cur_mbs]
            (model.forward(x_mb, y_mb) if is_refresh else model(x_mb, y_mb)).backward()
        for h in hooks:
            h.remove()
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

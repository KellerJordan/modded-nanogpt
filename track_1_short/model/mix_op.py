import torch


def mix(x, mu, d, src, gate, lanes):
    groups = x.size(-1) // 64
    xs = [x.unflatten(-1, (groups, 64))] + [None] * (lanes - 1)
    if gate in (0, 3):
        c = [m + d[..., j, :] for j, m in enumerate(mu.split(1, -1))]
    elif gate == 1:
        c = (mu.unsqueeze(-1) + d).unbind(-2)
    else:
        c = [m + delta for m, delta in zip(mu.split(1, -1), d.unbind(-2))]
    for j, (w, s) in enumerate(zip(c, src)):
        z = w.unsqueeze(-1) * s.unflatten(-1, (groups, 64))
        k = j % lanes
        xs[k] = z if xs[k] is None else xs[k] + z
    return sum((t for t in xs[1:] if t is not None), xs[0]).flatten(-2)


class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, lanes, split, x, mu, d, *src):
        ctx.save_for_backward(mu, d, *src)
        ctx.split = split
        ctx.gate = gate
        return mix(x, mu, d, src, gate, lanes)

    @staticmethod
    def backward(ctx, g):
        mu, d, *src = ctx.saved_tensors
        groups = g.size(-1) // 64
        if ctx.gate == 3:
            c = [m + d[..., j, :] for j, m in enumerate(mu.split(1, -1))]
        else:
            c = (mu.unsqueeze(-1) + d).unbind(-2)
        h = g.unflatten(-1, (groups, 64))
        dx = [(w.unsqueeze(-1) * h).flatten(-2) for w in c]
        grads = [(h * s.unflatten(-1, (groups, 64))).sum(-1) for s in src]
        dd = torch.stack(grads, -2)
        dm = torch.stack([t.sum(-1) for t in grads], -1) if ctx.split else dd.sum(-1)
        return None, None, None, g, dm, dd, *dx

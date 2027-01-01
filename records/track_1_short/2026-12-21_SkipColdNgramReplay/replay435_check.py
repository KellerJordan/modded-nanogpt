"""Check #435's sparse Adam replay on one GPU, outside the speedrun.

    python replay435_check.py base replay
    python replay435_check.py --cpu     # arithmetic invariant only
"""
import argparse
import importlib.util
from pathlib import Path
import statistics
import sys


KERNEL = Path("track_1_short/perf/kernels/ngram_adam.py")
# Event 168 ends at zero-based step 335. Events 169..458 use the four-step cadence.
BETAS = [0.0] + [0.95] * 168 + [0.95 ** 2] * 290
LAST = len(BETAS) - 1


def check_cold_moment():
    import numpy as np

    # Entry j starts at +0 and was stamped current at event j without an update.
    # At event t the merge replays to t-1, while the prefetch replays through t.
    state = np.zeros(LAST + 1, dtype=np.float32)
    cases = 0
    for t, beta in enumerate(BETAS[1:], 1):
        if state[:t].view(np.uint32).any():
            raise AssertionError(f"merge before {t}")
        state[:t] *= np.float32(beta)
        if state[:t].view(np.uint32).any():
            raise AssertionError(f"prefetch at {t}")
        cases += 2 * t
    print(f"CPU_INVARIANT PASS fp32 +0, {LAST} events, {cases} cases (no Triton executed)")


def load_kernel(root, name):
    path = (root / KERNEL).resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def equal_bits(states, label):
    for name, a, b in zip(("P", "V", "meta"), *states):
        if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            raise AssertionError(f"{label}: {name} differs at the byte level")


def check_updates(modules, history):
    def ids(rows):
        return torch.tensor(rows, dtype=torch.int32, device="cuda")

    def gradients(rows):
        g = torch.randn((rows.numel(), 512), device="cuda").half()
        g[rows == 4] = 0  # a previously updated row can have V=0 too
        return g

    states = [(torch.zeros((96, 512), device="cuda", dtype=torch.bfloat16),
               torch.zeros(96, device="cuda"), ids([0] * 96)) for _ in modules]
    # 0 is always hot, 1 is prefetched with zero hits, 2 is untouched until the
    # last event, 3 carries a nonzero moment across the cadence transition.
    events = (1, 2, 167, 168, 169, 170, 301, 457, LAST)
    for event in events:
        own = [0, 4, *range(10, 48)]
        if event in (1, 169, LAST):
            own.append(3)
        if event >= 169:
            own.append(1)
        if event == LAST:
            own.append(2)
        # Seven peers, both collisions and rows owned solely by a peer.
        remote = [j for r in range(7) for j in (0, 6 + r % 3, *range(12 + r, 82, 7))]
        own, remote = ids(sorted(own)), ids(remote)
        a, b = gradients(own), gradients(remote)
        beta = BETAS[event]
        bc = (1 - beta ** event) ** 0.5
        for module, state in zip(modules, states):
            module.merge_adam_rows_(
                *state, history, a, own, b, remote, event, beta2=beta, eps=1e-10,
                step_size=0.15 * bc, decay=0.005, grad_mul=1 / 8, sq_mul=(1 - beta) / 64,
                hit_bias=0.3 if event >= 168 else 0.0, hit_damp=0.1, global_bc=bc)
        equal_bits(states, f"merge {event}")
        if event == 169:
            meta = states[0][2].tolist()
            if (meta[1] >> 16, meta[2], meta[3] >> 16) != (1, 0, 2):
                raise AssertionError("first touch or hit count changed")
        rows = ids([0, 4, 5, 12, 86, 95] + ([1] if event == 167 else []))
        for module, state in zip(modules, states):
            module.bring_rows_current(*state, history, rows, event)
        equal_bits(states, f"prefetch {event}")
        if event == 168 and states[0][2][1].item() != 167:
            raise AssertionError("expected a nonzero last event with zero hits")
    print(f"REPLAY_BITS PASS merge+prefetch P/V/meta events={events}", flush=True)


def benchmark(modules, history, cold_pct):
    # Synthetic local shard. The owning rank sees sorted, unique row indices.
    n = 32768
    rows = torch.arange(n, device="cuda", dtype=torch.int32)
    cold = torch.randperm(n, device="cuda") < n * cold_pct // 100
    last = torch.randint(16, LAST, (n,), dtype=torch.int32, device="cuda")
    hits = torch.randint(1, 16, (n,), dtype=torch.int32, device="cuda")
    meta = torch.where(cold, 0, (hits << 16) | last)
    v = torch.rand(n, device="cuda").masked_fill_(cold, 0)
    states = [(torch.zeros((n, 512), device="cuda", dtype=torch.bfloat16),
               torch.empty_like(v), torch.empty_like(meta)) for _ in modules]
    # Pre-initialize lazy event handles before measuring very short kernels.
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(40 * 2 * 2)]
    for marker in markers:
        marker.record()
    times = [[], []]
    for r in range(40):
        for idx in (r % 2, 1 - r % 2):
            # Restore the same input outside the timed region on every iteration.
            state = states[idx]
            state[1].copy_(v)
            state[2].copy_(meta)
            start, stop = markers.pop(), markers.pop()
            start.record()
            modules[idx].bring_rows_current(*state, history, rows, LAST)
            stop.record()
            if r >= 8:
                times[idx].append((start, stop))
    torch.cuda.synchronize()
    equal_bits(states, f"benchmark cold={cold_pct}%")
    base, trial = [statistics.median(a.elapsed_time(b) * 1000 for a, b in pairs) for pairs in times]
    print(f"REPLAY_BENCH rows={n} cold_pct={cold_pct} median_us base={base:.2f} replay={trial:.2f}"
          f" saved_us={base - trial:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trees", type=Path, nargs="*")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        return check_cold_moment()
    if len(args.trees) != 2:
        parser.error("pass two #435 source directories: base replay")
    if (args.trees[0] / KERNEL).read_bytes() == (args.trees[1] / KERNEL).read_bytes():
        parser.error("base and replay kernel sources are identical")
    global torch
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU mode needs CUDA")
    torch.manual_seed(435)
    modules = [load_kernel(t, f"replay435_{i}") for i, t in enumerate(args.trees)]
    history = torch.tensor(BETAS, device="cuda", dtype=torch.float32)
    check_updates(modules, history)
    for pct in (0, 25, 100):
        benchmark(modules, history, pct)
    print("REPLAY_CHECK PASS", flush=True)


if __name__ == "__main__":
    main()

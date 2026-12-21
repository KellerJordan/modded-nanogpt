"""Create a diagnostic-only replay tree: python shadow435.py base replay shadow.

The real replay optimizer drives the training trajectory. A private copy of the
original #435 optimizer consumes the same gradients, ids and scalar arguments.
No diagnostic run produces a SCREEN_RESULT or a speedrun time.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import shutil


KERNEL = Path("track_1_short/perf/kernels/ngram_adam.py")
BASE_SHA = "566fd0114802a1d3aa3e2daab76d0fd993c631f216d730ef697298dc3cbd6e49"

RUNTIME = r'''"""Real-input dual execution of only the two sparse Adam kernels. Not a benchmark."""
import json
import math
import torch
import torch.distributed as dist
from .ngram_table import is_update_step
from .perf.kernels import ngram_adam as replay
from .perf.kernels import ngram_adam_reference as base


class Shadow:
    def __init__(self, table, schedule, seed):
        self.seed = seed
        self.steps = schedule.total_steps
        self.tokens = sum(schedule.lookup(s)[0].batch_size for s in range(self.steps))
        self.expected = [s for s in range(self.steps) if is_update_step(s)]
        if (self.steps, self.tokens, len(self.expected), dist.get_world_size()) != (1499, 411566080, 458, 8):
            raise RuntimeError("Expected the complete 8-rank #435 schedule")
        if table.adam_events or table.live is not None:
            raise RuntimeError("Install the shadow immediately after the reset")
        self.rank = dist.get_rank()
        self.live = table.shard, table.exp_avg_sq, table.last_event
        # Keep original shard addresses and row indexing on both sides. The
        # only persistent extra allocation is one local P/V/meta shard.
        self.ref = tuple(x.clone() for x in self.live)
        self.step = -1
        self.calls = {"merge": [], "prefetch": []}
        self.counts = {k: torch.zeros(3, dtype=torch.int64, device=table.shard.device)
                       for k in self.calls}
        self.errors = []
        table._shadow = self
        if self.rank == 0:
            print(f"SHADOW_BEGIN diagnostic_only seed={seed} steps={self.steps} ranks=8", flush=True)

    def _note(self, op, event, state, rows):
        if any(x is not y for x, y in zip(self.live, state)):
            raise RuntimeError(f"{op} event {event}: live state replaced")
        self.calls[op].append((event, self.step))
        # Count entries, not distinct rows. Different peers can send the same id.
        meta = state[2].index_select(0, rows)
        cold = (meta >> 16) == 0
        self.counts[op][0] += rows.numel()
        self.counts[op][1] += cold.sum()
        self.counts[op][2] += (cold & ((meta & 65535) != 0)).sum()

    def merge(self, p, v, meta, history, own, own_rows, recv, recv_rows, event, **kw):
        rows = torch.cat((own_rows, recv_rows))
        self._note("merge", event, (p, v, meta), rows)
        args = history, own, own_rows, recv, recv_rows, event
        replay.merge_adam_rows_(*self.live, *args, **kw)
        base.merge_adam_rows_(*self.ref, *args, **kw)
        self._compare("merge", event, rows)

    def prefetch(self, p, v, meta, history, rows, event):
        self._note("prefetch", event, (p, v, meta), rows)
        replay.bring_rows_current(*self.live, history, rows, event)
        base.bring_rows_current(*self.ref, history, rows, event)
        self._compare("prefetch", event, rows)

    def _compare(self, op, event, rows=None):
        # At most 32 MiB per gathered matrix slice. Compare integer views so
        # signed zero and NaN payload differences cannot disappear.
        n = self.live[0].shape[0] if rows is None else rows.numel()
        def bits(t, i):
            idx = slice(i, i + 32768)
            x = t[idx] if rows is None else t.index_select(0, rows[idx])
            return x.view(torch.int16 if x.element_size() == 2 else torch.int32)

        checks, locations = [], []
        for field, (a, b) in enumerate(zip(self.live, self.ref)):
            for i in range(0, n, 32768):
                checks.append((bits(a, i) != bits(b, i)).any())
                locations.append((field, i))
        if not checks:
            return
        flags = torch.stack(checks).tolist()
        if not any(flags):
            return
        field, i = locations[flags.index(True)]
        a, b = bits(self.live[field], i), bits(self.ref[field], i)
        k = int((a != b).flatten().to(torch.int32).argmax().item())
        r, col = divmod(k, a.shape[1] if a.ndim == 2 else 1)
        row = i + r if rows is None else int(rows[i+r].item())
        mask = (1 << (8 * a.element_size())) - 1
        detail = dict(rank=self.rank, op=op, event=event, step=self.step,
                      field=("P", "V", "meta")[field], local_row=row, col=col,
                      replay_bits=hex(int(a.flatten()[k].item()) & mask),
                      base_bits=hex(int(b.flatten()[k].item()) & mask))
        if not self.errors:
            print("SHADOW_MISMATCH " + json.dumps(detail), flush=True)
        self.errors.append(detail)

    def finish(self, output, nll):
        self._compare("final", len(self.expected))
        expected = list(enumerate(self.expected, 1))
        coverage = {"merge": expected, "prefetch": [(e,s) for e,s in expected if s + 1 < self.steps]}
        for op, plan in coverage.items():
            if self.calls[op] != plan:
                i = next((i for i,(a,b) in enumerate(zip(self.calls[op], plan)) if a != b),
                         min(len(plan), len(self.calls[op])))
                self.errors.append(dict(rank=self.rank, op=op, index=i,
                                        expected=plan[i:i+1], observed=self.calls[op][i:i+1]))
        local = dict(rank=self.rank, seed=self.seed,
                     counts={k:v.tolist() for k,v in self.counts.items()},
                     calls={k:len(v) for k,v in self.calls.items()},
                     final_ok=not any(e["op"] == "final" for e in self.errors),
                     mismatches=len(self.errors), first_error=next(iter(self.errors), None))
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, local)
        ok = all(r["rank"] == i and r["seed"] == self.seed and not r["mismatches"]
                 for i, r in enumerate(reports))
        if self.rank == 0:
            ok = ok and math.isfinite(nll)
            report = dict(diagnostic_only=True, seed=self.seed, steps=self.steps, tokens=self.tokens,
                          ranks=len(reports), merge_per_rank=local["calls"]["merge"],
                          prefetch_per_rank=local["calls"]["prefetch"],
                          mismatches=sum(r["mismatches"] for r in reports),
                          final_table_equal=all(r["final_ok"] for r in reports),
                          last_update_step=self.expected[-1], passed=ok,
                          diagnostic_nll=nll if math.isfinite(nll) else None,
                          entry_fields=["all", "zero_hits", "zero_hits_with_nonzero_last_event"],
                          entries={op:[sum(r["counts"][op][i] for r in reports) for i in range(3)]
                                   for op in self.calls})
            if not ok:
                report["rank_reports"] = reports
            line = json.dumps(report, allow_nan=False)
            with (output / "shadow_check.json").open("x") as f:
                f.write(line + "\n")
            print("SHADOW_CHECK " + ("PASS " if ok else "FAIL ") + line, flush=True)
        status = torch.tensor([int(ok)], dtype=torch.int32, device=self.live[0].device)
        dist.broadcast(status, src=0)
        if not status.item():
            raise RuntimeError("Shadow verification failed. See SHADOW_CHECK FAIL.")
'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one #435 source location for {old!r}")
    return text.replace(old, new)


def generate(base, replay, dest):
    source = (base / KERNEL).read_bytes()
    if hashlib.sha256(source).hexdigest() != BASE_SHA:
        raise ValueError("Wrong #435 base kernel")
    expected = source.decode()
    for end in ("event - 1 - last", "event - last"):
        expected = once(expected, f"range({end})", f"range(tl.where((meta >> 16) == 0, 0, {end}))")
    if ast.dump(ast.parse(expected)) != ast.dump(ast.parse((replay / KERNEL).read_text())):
        raise ValueError("Unexpected changes to the replay kernel")
    attention = Path("track_1_short/model/attention.py")
    loader = (replay / attention).read_bytes()
    if loader != (base / attention).read_bytes() or hashlib.sha256(loader).hexdigest() not in {
        "d8c96d052485c1d477b69119d055f7d62682e28bae4e0bdefca88dd741b8ce9d",  # #435
        "ebfbe4b6143cfeaf95e70988201cba06cf79a07cd9437f2b34171dee3dc8b6f1",  # local FA3
    }:
        raise ValueError("Expected identical pinned FA3 loaders in both trees")
    if dest.exists() or any(root.resolve() in dest.resolve().parents for root in (base, replay)):
        raise ValueError("Use a fresh destination outside the input trees")

    table = (replay / "track_1_short/ngram_table.py").read_text()
    for fn, hook, spaces in (("merge_adam_rows_", "merge", 8), ("bring_rows_current", "prefetch", 12)):
        indent = " " * spaces
        table = once(table, indent + fn + "(self.shard,",
                     indent + f'call = self._shadow.{hook} if hasattr(self, "_shadow") else {fn}\n'
                     + indent + "call(self.shard,")

    main = (replay / "train_gpt.py").read_text()
    main = once(main, "    for rates in settings:", '''    if len(settings) != 1:
        raise ValueError("Shadow accepts one seed only")
    for rates in settings:''')
    main = once(main, "        if not screening.should_run_trial(study, env.device):\n            break",
                '''        if not screening.should_run_trial(study, env.device):
            raise RuntimeError("Shadow trial was disabled")''')
    main = once(main, "        # The FP8 scales are not in the state_dict:", '''        from track_1_short.shadow_diag import Shadow
        shadow = Shadow(ngram_table, training_schedule, _run_seed)
        # The FP8 scales are not in the state_dict:''')
    main = once(main, "            training_manager.optimizer.monitor.step=step",
                "            shadow.step = step\n            training_manager.optimizer.monitor.step=step")
    main = once(main, '''        if env.master_process:
            screening.record(study, os.environ["SCREEN_SERIES"], rates, _run_seed,
                             training_schedule, float(val_loss), training_time_ms)''',
                "        shadow.finish(study, float(val_loss) if env.master_process else None)")
    # Keep the original full validation, but suppress all reportable speed lines.
    start = main.index('                print0(f"step:{step}/{training_schedule.total_steps} val_loss:')
    end = main.index("\n", start)
    main = main[:start] + '                print0("SHADOW_VALIDATION diagnostic_only", console=True)' + main[end:]
    start = main.index('                print0(f"step:{step+1}/{training_schedule.total_steps} train_time:')
    end = main.index("\n", start)
    main = main[:start] + '                print0(f"SHADOW_STEP {step+1}/{training_schedule.total_steps}", console=True)' + main[end:]
    files = {"train_gpt.py": main, "track_1_short/ngram_table.py": table,
             "track_1_short/shadow_diag.py": RUNTIME,
             str(KERNEL.with_name("ngram_adam_reference.py")): source.decode()}
    for name, text in files.items():
        compile(text, name, "exec")
    shutil.copytree(replay, dest, ignore=shutil.ignore_patterns("logs", "__pycache__", "*.pyc", ".git"))
    for name, text in files.items():
        (dest / name).write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "replay", "shadow"):
        cli.add_argument(key, type=Path)
    opts = cli.parse_args()
    generate(opts.base, opts.replay, opts.shadow)

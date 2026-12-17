#!/usr/bin/env python3
"""Verify every logfile, embedded source byte, protocol field, summary table,
and statistical claim in this submission (CPU only, standard library only).

What this script checks:
  1. ``train_gpt_headmd_lookahead_2275.py`` matches ``expected_config.json``
     (bytes, lines, SHA-256), parses cleanly, uses only stdlib/PyTorch imports
     (no third-party optimizer libraries), defines the 7 model classes and
     instantiates ``GPT(vocab_size=50304, num_layers=12, model_dim=768)``
     exactly once, and contains exactly one ``.backward()`` call (inside a
     ``for`` loop).
  2. Every ``*.txt`` file in the root folder is verified (no stray/uncounted
     logfiles): exact byte-for-byte embedded source match before ``'='*100``
     (plus at most one newline inserted by ``print0``), matching ``[Protocol]``
     JSON and hardware header, zero resumes/checkpoints, exact 32-step
     validation schedule (strictly increasing, finite, non-duplicate), and
     seed set equal to ``5..20`` with zero duplicates.
  3. Every ``*.txt`` file in ``dev_ablation_logs/`` (seeds ``2..4``) satisfies
     the exact same checks against the identical trainer SHA-256.
  4. Every ``*.txt`` file in ``controls_headmd2300/`` (seeds ``0..6``) matches
     ``controls_headmd2300/kfac_eigh_headmd2300.py`` byte-for-byte and satisfies
     its protocol entry in ``expected_config.json``.
  5. Recomputes with exact 50-digit ``Decimal`` arithmetic:
     - formal cohort (seeds 5..20, n=16), dev cohort (2..4, n=3), pooled
       transparency cohort (2..20, n=19), and host breakdown;
     - official z-test margin ``(3.28 - mean) * sqrt(n)``, exact one-sided
       Student-t p-value (df = n - 1), and step-adjusted pairwise statistics
       (``0.0045`` val loss / 100 steps) against published records;
     - same-step comparisons (no slope extrapolation) vs PR #420 and PR #424;
     - paired ``lookahead2290 - headmd2300`` deltas (s2..s4 dev, s2..s6 all)
       for both EMA and raw validation loss, with SEM and paired t-statistic;
     - within-seed identical-prefix GPU non-determinism (``step <= 1732``)
       between ``lookahead2290`` and ``headmd2300`` on seeds ``2..6``;
     - exact ``tail_ema`` and ``anchor_ema`` weight geometry (``K``, ``w_init``,
       center of mass, ``N_eff``).
  6. Checks ``summary.tsv`` consistency (or emits it via ``--write-summary``).

Scope note: this script audits the supplied logfiles; it does not rerun GPU
training or cryptographically prove external provenance.

Usage:
    python3 claim_stats.py                    # full verification; exit 1 on any failure
    python3 claim_stats.py --write-summary    # also regenerate summary.tsv in place
    python3 claim_stats.py --skip-controls    # skip controls_headmd2300/ checks
"""
from __future__ import annotations

import argparse
import ast
import csv
from decimal import Decimal as D, getcontext
import hashlib
import json
import math
from pathlib import Path
import io
import re
import sys

getcontext().prec = 50

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "expected_config.json"
TRAINER = HERE / "train_gpt_headmd_lookahead_2275.py"
DEV_DIR = HERE / "dev_ablation_logs"
CTRL_DIR = HERE / "controls_headmd2300"
CTRL_TRAINER = CTRL_DIR / "kfac_eigh_headmd2300.py"
SUMMARY_PATH = HERE / "summary.tsv"

SEP = "=" * 100
SEP_BYTES = SEP.encode("ascii")
TAIL_STEPS = [2245, 2250, 2255, 2260, 2265, 2270, 2275, 2280, 2285, 2290]

ROW_RE = re.compile(
    r"^step:(\d+)/(\d+)\s+val_loss:([0-9.]+)\s+val_ema_loss:([0-9.]+)"
    r"\s+train_time:([0-9.]+)s\s+step_avg:(nan|[0-9.]+)ms$"
)
HDR_RE = re.compile(
    r"^(.+) world_size=(\d+) mbs=(\d+) seed=(\d+) stop_step=(\d+)$"
)

ALLOWED_IMPORTS = {
    "argparse", "hashlib", "json", "math", "os", "pathlib", "sys", "time", "types",
    "torch", "torch.distributed", "torch.nn.functional", "torch.optim",
}

# Published Track 3 references: (label, step, mean_str, n, source_note)
PUBLISHED = [
    ("PR #424 (open)", 2280, "3.27891313", 16, "PR body"),
    ("PR #425 (open, ours)", 2300, "3.27774918", 4, "PR body"),
    ("PR #420 (open)", 2310, "3.27856375", 16, "PR logs"),
    ("PR #419 (open)", 2380, "3.27834625", 8, "PR body"),
    ("PR #408 (open)", 2425, "3.27875", 16, "PR body"),
    ("PR #395 (open, n=33)", 2450, "3.27898", 33, "non-choosing"),
    ("PR #395 (open, n=39)", 2450, "3.27888", 39, "pooled"),
    ("PR #384 (open)", 2540, "3.27878571", 14, "PR body"),
    ("PR #398 (open)", 2635, "3.27888", 16, "PR body"),
    ("Record #46 (logs)", 2690, "3.27832875", 8, "unrounded logs"),
    ("Record #46 (README)", 2690, "3.2783", 8, "README rounded"),
    ("Record #36 (Muon base)", 3250, "3.2787", 10, "README rounded"),
]

PR424_SAME_STEP = {
    2275: D("3.27929063"),
    2280: D("3.27891313"),
    2285: D("3.27855188"),
    2290: D("3.27820125"),
}
PR420_SAME_STEP_RAW = {
    2000: D("3.31982500"),
    2125: D("3.30247750"),
    2250: D("3.288020625"),  # exact 16-seed mean from PR #420 5-decimal logs
}
PR420_SAME_STEP_EMA = {
    2250: D("3.28355875"),
}
PR420_RAW_2310 = D("3.28208375")

# Recorded metadata (trainer does not emit UTC timestamp or host alias inside the log).
HOST_MAP = {
    2: ("c1", "2026-12-16T07:31:54Z"),
    3: ("d2", "2026-12-16T07:46:21Z"),
    4: ("d2", "2026-12-16T09:16:29Z"),
    5: ("c1", "2026-12-16T10:32:37Z"),
    6: ("d2", "2026-12-16T10:45:39Z"),
    7: ("c1", "2026-12-16T12:01:49Z"),
    8: ("d2", "2026-12-16T12:14:56Z"),
    9: ("b1", "2026-12-16T15:25:18Z"),
    10: ("b1", "2026-12-16T16:54:27Z"),
    11: ("b1", "2026-12-16T18:23:25Z"),
    12: ("b1", "2026-12-16T19:52:24Z"),
    13: ("b1", "2026-12-16T21:21:38Z"),
    14: ("b1", "2026-12-16T22:50:48Z"),
    15: ("b1", "2026-12-17T00:19:55Z"),
    16: ("b1", "2026-12-17T01:49:02Z"),
    17: ("b1", "2026-12-17T03:17:56Z"),
    18: ("b1", "2026-12-17T04:47:07Z"),
    19: ("b1", "2026-12-17T06:17:03Z"),
    20: ("b1", "2026-12-17T07:46:17Z"),
}

def t_cdf(t_val: float, df: int) -> float:
    coef = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
    def pdf(x: float) -> float:
        return coef * (1.0 + (x * x) / df) ** (-(df + 1) / 2.0)
    b = abs(t_val)
    n_grid = 20000
    h = b / n_grid
    s = pdf(0.0) + pdf(b)
    s += 4.0 * sum(pdf(i * h) for i in range(1, n_grid, 2))
    s += 2.0 * sum(pdf(i * h) for i in range(2, n_grid - 1, 2))
    area = s * h / 3.0
    return 0.5 - area if t_val < 0 else 0.5 + area


def pairwise(ref_mean: D, ref_step: int, ref_n: int, mean: D, step: int, n: int, slope_100: D) -> D:
    num = (ref_mean - mean) + slope_100 * D(ref_step - step) / D(100)
    den = (D(1) / D(ref_n) + D(1) / D(n)).sqrt()
    return num / den


def tail_geometry(start: int, tau: float, eval_step: int) -> dict[str, float]:
    a = 1.0 / tau
    k = eval_step - start + 1
    ws = [((1.0 - a) ** (k - 1)) if i == 0 else (a * (1.0 - a) ** (k - 1 - i)) for i in range(k)]
    com = sum((start + i) * w for i, w in enumerate(ws))
    neff = 1.0 / sum(w * w for w in ws)
    return dict(k=k, w_init=ws[0], w_last=ws[-1], com=com, lag=eval_step - com, neff=neff)


def audit_trainer_ast(source_text: str, failures: list[str], label: str) -> None:
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    failures.append(f"{label}: disallowed import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ALLOWED_IMPORTS:
                failures.append(f"{label}: disallowed import from {mod!r}")
    classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    for req in ("RMSNorm", "Linear", "Rotary", "CausalSelfAttention", "MLP", "Block", "GPT"):
        if req not in classes:
            failures.append(f"{label}: missing model class {req}")
    gpt_calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "GPT"
    ]
    if len(gpt_calls) != 1:
        failures.append(f"{label}: expected exactly 1 GPT(...) instantiation, found {len(gpt_calls)}")
    else:
        call = gpt_calls[0]
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg is not None}
        args_v = [ast.literal_eval(a) for a in call.args]
        ok_gpt = (args_v == [50304, 12, 768] and not kw) or (
            not args_v and kw == {"vocab_size": 50304, "num_layers": 12, "model_dim": 768}
        )
        if not ok_gpt:
            failures.append(f"{label}: unexpected GPT() arguments args={args_v} kwargs={kw}")
    # Verify exactly 1 .backward() call and confirm it sits inside a `for` loop.
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    bw_nodes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "backward"
    ]
    if len(bw_nodes) != 1:
        failures.append(f"{label}: expected exactly 1 .backward() call, found {[n.lineno for n in bw_nodes]}")
    else:
        cur: ast.AST | None = bw_nodes[0]
        in_for = False
        while cur is not None:
            if isinstance(cur, ast.For):
                in_for = True
                break
            cur = parents.get(id(cur))
        if not in_for:
            failures.append(f"{label}: .backward() at L{bw_nodes[0].lineno} is not inside a for-loop")


def parse_and_verify_log(
    path: Path,
    script_bytes: bytes,
    proto_spec: dict,
    failures: list[str],
    require_exact_steps: bool = True,
) -> dict | None:
    raw_bytes = path.read_bytes()
    log_sha = hashlib.sha256(raw_bytes).hexdigest()
    if SEP_BYTES not in raw_bytes[len(script_bytes):]:
        failures.append(f"{path.name}: missing 100-'=' separator after embedded source")
        return None
    idx = raw_bytes.index(SEP_BYTES, len(script_bytes))
    if raw_bytes[:len(script_bytes)] != script_bytes:
        failures.append(f"{path.name}: embedded source differs from pinned trainer")
        return None
    if raw_bytes[len(script_bytes):idx] not in (b"", b"\n"):
        failures.append(f"{path.name}: unexpected padding bytes before separator")
        return None

    lines = raw_bytes[idx:].decode("utf-8").splitlines()
    header = protocol = None
    ema: dict[int, D] = {}
    raw: dict[int, D] = {}
    ttime: dict[int, D] = {}
    ema_str: dict[int, str] = {}
    raw_str: dict[int, str] = {}
    tt_str: dict[int, str] = {}
    last_step = -1

    for ln in (x.strip() for x in lines):
        if not ln or ln == SEP:
            continue
        if ln.startswith("[Resume]") or ln.startswith("[Checkpoint]"):
            failures.append(f"{path.name}: unexpected checkpoint/resume line: {ln[:80]}")
            continue
        if ln.startswith("PyTorch "):
            m = HDR_RE.fullmatch(ln)
            if not m or header is not None or ema:
                failures.append(f"{path.name}: malformed or duplicate hardware header")
                continue
            hw_prefix = m.group(1)
            if hw_prefix != proto_spec["hardware_header_prefix"]:
                failures.append(f"{path.name}: hardware header mismatch: {hw_prefix!r}")
            header = tuple(map(int, m.groups()[1:]))
        elif ln.startswith("[Protocol] "):
            if protocol is not None or ema:
                failures.append(f"{path.name}: duplicate or late [Protocol]")
                continue
            protocol = json.loads(ln[len("[Protocol] "):])
        else:
            m = ROW_RE.fullmatch(ln)
            if not m:
                failures.append(f"{path.name}: malformed row: {ln[:80]}")
                continue
            st, total = int(m.group(1)), int(m.group(2))
            if total != proto_spec["train_steps"]:
                failures.append(f"{path.name}: train_steps={total} != {proto_spec['train_steps']}")
            if st <= last_step:
                failures.append(f"{path.name}: repeated or out-of-order step {st}")
            rs, es, ts = m.group(3), m.group(4), m.group(5)
            rv, ev, tv = D(rs), D(es), D(ts)
            if not (rv.is_finite() and ev.is_finite() and tv.is_finite()):
                failures.append(f"{path.name}: non-finite metric at step {st}")
            if not (D("0") < rv < D("100") and D("0") < ev < D("100")):
                failures.append(f"{path.name}: implausible loss at step {st}")
            raw[st], ema[st], ttime[st] = rv, ev, tv
            raw_str[st], ema_str[st], tt_str[st] = rs, es, ts
            last_step = st

    if header is None or protocol is None:
        failures.append(f"{path.name}: missing header or [Protocol]")
        return None
    ws, mbs, seed, stop_step = header
    for key in ("recipe", "sha256", "batch_size", "val_tokens", "world_size", "mbs",
                "stop_step", "train_steps", "compiled", "resume", "prefix"):
        if protocol.get(key) != proto_spec[key]:
            failures.append(f"{path.name}: protocol[{key!r}]={protocol.get(key)!r} != {proto_spec[key]!r}")
    if (ws, mbs, seed, stop_step) != (
        protocol.get("world_size"), protocol.get("mbs"), protocol.get("seed"), protocol.get("stop_step")
    ):
        failures.append(f"{path.name}: header/protocol mismatch header={(ws, mbs, seed, stop_step)}")
    if require_exact_steps and "expected_val_steps" in proto_spec:
        if sorted(ema) != proto_spec["expected_val_steps"]:
            failures.append(f"{path.name}: validation step grid differs from expected")
    else:
        if not ema or min(ema) != 0 or max(ema) != proto_spec["stop_step"]:
            failures.append(f"{path.name}: incomplete run (0..{proto_spec['stop_step']})")

    return dict(
        path=path, seed=seed, log_sha=log_sha,
        ema=ema, raw=raw, ttime=ttime,
        ema_str=ema_str, raw_str=raw_str, tt_str=tt_str,
    )


def load_batch(
    directory: Path,
    script_bytes: bytes,
    proto_spec: dict,
    expected_seeds: list[int],
    label: str,
    failures: list[str],
    require_exact_steps: bool = True,
) -> dict[int, dict]:
    runs: dict[int, dict] = {}
    if not directory.is_dir():
        failures.append(f"{label}: missing directory {directory}")
        return runs
    txt_files = sorted(directory.glob("*.txt"))
    for p in txt_files:
        info = parse_and_verify_log(p, script_bytes, proto_spec, failures, require_exact_steps)
        if info is None:
            continue
        s = info["seed"]
        expected_name = f"H100_seed{s}.txt"
        if p.name != expected_name:
            failures.append(f"{label}: filename {p.name!r} does not match internal seed ({expected_name!r})")
        if s in runs:
            failures.append(f"{label}: duplicate seed {s} ({runs[s]['path'].name}, {p.name})")
        runs[s] = info
    if sorted(runs) != sorted(expected_seeds):
        failures.append(f"{label}: seed set {sorted(runs)} != expected {sorted(expected_seeds)}")
    return runs


def summarize_cohort(runs: dict[int, dict], steps: list[int], target: D, slope_100: D) -> dict[int, dict]:
    n = len(runs)
    out = {}
    for st in steps:
        vals = [runs[s]["ema"][st] for s in sorted(runs)]
        rvals = [runs[s]["raw"][st] for s in sorted(runs)]
        mu = sum(vals) / D(n)
        rmu = sum(rvals) / D(n)
        sd = (sum((v - mu) ** 2 for v in vals) / D(n - 1)).sqrt() if n > 1 else D("0")
        sem = sd / D(n).sqrt()
        margin = (target - mu) * D(n).sqrt()
        t_val = float((mu - target) / sem) if sem > 0 else float("nan")
        p_val = t_cdf(t_val, n - 1) if n > 1 else float("nan")
        pw420 = pairwise(D("3.27856375"), 2310, 16, mu, st, n, slope_100)
        pw424 = pairwise(D("3.27891313"), 2280, 16, mu, st, n, slope_100)
        out[st] = dict(
            n=n, mu=mu, rmu=rmu, sd=sd, sem=sem,
            vmin=min(vals), vmax=max(vals),
            margin=margin, t=t_val, p=p_val, pw420=pw420, pw424=pw424,
        )
    return out


def build_summary_rows(formal: dict[int, dict], dev: dict[int, dict]) -> tuple[list[str], list[list[str]]]:
    header = (
        ["log", "seed", "batch", "host_tag", "completed_utc", "last_step", "first_lt_3p28"]
        + [f"val_ema_{st}" for st in TAIL_STEPS]
        + ["val_raw_2275", "val_raw_2290", "train_time_2275_s", "train_time_2290_s", "log_sha256"]
    )
    rows = []
    for batch, runs, prefix in (("formal_n16", formal, ""), ("dev_excluded", dev, "dev_ablation_logs/")):
        for s in sorted(runs):
            r = runs[s]
            host, comp_utc = HOST_MAP[s]
            first_lt = next((str(st) for st in sorted(r["ema"]) if r["ema"][st] < D("3.28")), "")
            rows.append(
                [f"{prefix}{r['path'].name}", str(s), batch, host, comp_utc, str(max(r["ema"])), first_lt]
                + [r["ema_str"][st] for st in TAIL_STEPS]
                + [r["raw_str"][2275], r["raw_str"][2290], r["tt_str"][2275], r["tt_str"][2290], r["log_sha"]]
            )
    return header, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--write-summary", action="store_true", help="regenerate summary.tsv in place")
    ap.add_argument("--skip-controls", action="store_true", help="skip controls_headmd2300/ checks")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    target = D(cfg["claim"]["target_loss"])
    limit = D(cfg["claim"]["official_margin_threshold"])
    slope_100 = D(cfg["claim"]["official_slope_per_100_steps"])
    claim_step = int(cfg["claim"]["step"])
    sub_spec = cfg["submitted_protocol"]
    ctrl_spec = cfg["control_protocol"]

    failures: list[str] = []

    # 1. Verify pinned trainer
    script_bytes = TRAINER.read_bytes()
    script_sha = hashlib.sha256(script_bytes).hexdigest()
    script_text = script_bytes.decode("utf-8")
    if script_sha != sub_spec["sha256"]:
        failures.append(f"trainer SHA mismatch: {script_sha} != {sub_spec['sha256']}")
    if len(script_bytes) != sub_spec["bytes"] or len(script_text.splitlines()) != sub_spec["lines"]:
        failures.append(f"trainer size/line mismatch: {len(script_bytes)}B / {len(script_text.splitlines())}L")
    audit_trainer_ast(script_text, failures, TRAINER.name)

    # 2. Verify formal (5..20) & dev (2..4) logs
    formal = load_batch(HERE, script_bytes, sub_spec, cfg["claim"]["formal_seeds"], "formal", failures)
    dev = load_batch(DEV_DIR, script_bytes, sub_spec, cfg["claim"]["dev_excluded_seeds"], "dev", failures)

    # 3. Verify controls (0..6) unless explicitly skipped
    ctrl: dict[int, dict] = {}
    if not args.skip_controls:
        if not CTRL_DIR.is_dir():
            failures.append(f"controls: missing directory {CTRL_DIR} (pass --skip-controls to omit)")
        elif not CTRL_TRAINER.is_file():
            failures.append(f"controls: missing trainer {CTRL_TRAINER}")
        else:
            cb = CTRL_TRAINER.read_bytes()
            csha = hashlib.sha256(cb).hexdigest()
            ctext = cb.decode("utf-8")
            if csha != ctrl_spec["sha256"]:
                failures.append(f"control trainer SHA mismatch: {csha} != {ctrl_spec['sha256']}")
            if len(cb) != ctrl_spec["bytes"] or len(ctext.splitlines()) != ctrl_spec["lines"]:
                failures.append("control trainer size/line mismatch")
            audit_trainer_ast(ctext, failures, CTRL_TRAINER.name)
            ctrl = load_batch(CTRL_DIR, cb, ctrl_spec, cfg["claim"]["control_seeds"], "controls", failures, require_exact_steps=True)

    # Check run_accounting in expected_config.json
    acct = cfg.get("run_accounting", {})
    if acct.get("total_launched_headmd_lookahead2290") != len(formal) + len(dev) or acct.get("completed") != len(formal) + len(dev):
        failures.append(f"run_accounting mismatch: {acct} vs formal={len(formal)} + dev={len(dev)}")
    for zkey in ("cancelled_or_failed", "repeated_seeds", "resumed_from_checkpoint", "dropped"):
        if acct.get(zkey) != 0:
            failures.append(f"run_accounting[{zkey!r}] != 0: {acct.get(zkey)!r}")

    if failures:
        print("\nINTEGRITY FAILURES:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"Trainer OK   : {TRAINER.name} ({len(script_bytes)} bytes, {len(script_text.splitlines())} lines, sha256={script_sha})")
    print(f"Formal batch : {len(formal)}/{len(cfg['claim']['formal_seeds'])} logs verified (seeds 5..20)")
    print(f"Dev batch    : {len(dev)}/{len(cfg['claim']['dev_excluded_seeds'])} logs verified (seeds 2..4, excluded from claim)")
    if ctrl:
        print(f"Control batch: {len(ctrl)}/{len(cfg['claim']['control_seeds'])} logs verified (headmd2300 seeds 0..6, sha256={ctrl_spec['sha256'][:16]}...)")

    # 4. Formal cohort table
    f_stats = summarize_cohort(formal, TAIL_STEPS, target, slope_100)
    earliest = next((st for st in TAIL_STEPS if f_stats[st]["margin"] >= limit), None)
    if earliest != claim_step:
        failures.append(f"earliest formal passing step is {earliest}, expected {claim_step}")

    print("\n=== 1. Formal Confirmation Cohort (seeds 5..20, n=16) ===")
    print(f"{'Step':>4}  {'EMA Mean':>10}  {'SD':>8}  {'SEM':>8}  {'Min':>10}  {'Max':>10}  {'Raw Mean':>10}  {'Margin':>11}  {'Pass':>4}  {'t(df=15)':>8}  {'p(1-s)':>9}  {'pw#420':>8}  {'pw#424':>8}")
    for st in TAIL_STEPS:
        d = f_stats[st]
        ok = "PASS" if d["margin"] >= limit else "fail"
        print(
            f"{st:4d}  {d['mu']:10.8f}  {d['sd']:8.6f}  {d['sem']:8.6f}  {d['vmin']:10.8f}  {d['vmax']:10.8f}  "
            f"{d['rmu']:10.8f}  {d['margin']:+11.8f}  {ok:>4}  {d['t']:+8.4f}  {d['p']:9.4g}  {d['pw420']:+8.5f}  {d['pw424']:+8.5f}"
        )

    # 5. Pairwise step-adjusted table
    print("\n=== 2. Step-Adjusted Pairwise vs Published References (0.0045 / 100 steps, bar >= 0.004) ===")
    for label, rstep, rmu_s, rn, note in PUBLISHED:
        rmu = D(rmu_s)
        vals = {st: pairwise(rmu, rstep, rn, f_stats[st]["mu"], st, 16, slope_100) for st in (2275, 2280, 2285, 2290)}
        tag = lambda v: "PASS" if v >= limit else "no  "
        print(
            f"  {label:24s} ({rstep}, {rmu_s:>10s}, n={rn:2d}, {note:14s}) | "
            f"d2275={2275-rstep:+4d} | @2275={vals[2275]:+.5f} {tag(vals[2275])} | "
            f"@2280={vals[2280]:+.5f} {tag(vals[2280])} | @2285={vals[2285]:+.5f} {tag(vals[2285])} | @2290={vals[2290]:+.5f} {tag(vals[2290])}"
        )
    # Check expected pairwise pass assertions
    for st in (2285, 2290):
        if f_stats[st]["pw420"] < limit:
            failures.append(f"pairwise vs #420 at {st} fell below 0.004: {f_stats[st]['pw420']}")
    pw_at_2275_expected = {"PR #419 (open)", "PR #408 (open)", "PR #395 (open, n=33)", "PR #395 (open, n=39)",
                           "PR #384 (open)", "PR #398 (open)", "Record #46 (logs)", "Record #46 (README)",
                           "Record #36 (Muon base)"}
    for label, rstep, rmu_s, rn, _ in PUBLISHED:
        if label in pw_at_2275_expected:
            v = pairwise(D(rmu_s), rstep, rn, f_stats[claim_step]["mu"], claim_step, 16, slope_100)
            if v < limit:
                failures.append(f"pairwise vs {label} at {claim_step} fell below 0.004: {v}")

    # 6. Same-step comparisons (no slope extrapolation)
    print("\n=== 3. Direct Same-Step Comparisons (no slope extrapolation, n=16 vs 16) ===")
    denom_16 = (D(2) / D(16)).sqrt()
    for st, r_ref in PR420_SAME_STEP_RAW.items():
        r_ours = sum(formal[s]["raw"][st] for s in sorted(formal)) / D(16)
        diff = r_ours - r_ref
        print(f"  vs PR #420 RAW @ {st}: ours={r_ours:.8f}, #420={r_ref}, diff={diff:+.8f}, pw={(-diff)/denom_16:+.5f}")
    for st, e_ref in PR420_SAME_STEP_EMA.items():
        e_ours = f_stats[st]["mu"]
        diff = e_ours - e_ref
        print(f"  vs PR #420 EMA @ {st}: ours={e_ours:.8f}, #420={e_ref:.8f}, diff={diff:+.8f}, pw={(-diff)/denom_16:+.5f}  [note: TAIL_START 2060 vs 2143]")
    for st, e_ref in PR424_SAME_STEP.items():
        e_ours = f_stats[st]["mu"]
        diff = e_ours - e_ref
        print(f"  vs PR #424 EMA @ {st}: ours={e_ours:.8f}, #424={e_ref:.8f}, diff={diff:+.8f}, pw={(-diff)/denom_16:+.5f}")
    print(f"  Raw-weight check: ours raw @ 2280 = {f_stats[2280]['rmu']:.8f} vs PR #420 raw @ 2310 = {PR420_RAW_2310:.8f} (diff={f_stats[2280]['rmu']-PR420_RAW_2310:+.8f})")

    # 7. Pooled n=19 & dev n=3 & host breakdown
    pooled = {**dev, **formal}
    p_stats = summarize_cohort(pooled, [2270, 2275, 2280, 2285, 2290], target, slope_100)
    d_stats = summarize_cohort(dev, [2275, 2280, 2290], target, slope_100)
    print("\n=== 4. Cohort Sensitivity & Host Breakdown ===")
    for st in (2270, 2275, 2280, 2285, 2290):
        x = p_stats[st]
        print(f"  Pooled n=19 (2..20) @ {st}: mean={x['mu']:.8f} sd={x['sd']:.6f} margin={x['margin']:+.8f} ({'PASS' if x['margin']>=limit else 'fail'}) pw#420={x['pw420']:+.5f}")
    if p_stats[2275]["margin"] < limit:
        failures.append("pooled n=19 at 2275 failed threshold")
    print(f"  Dev-only n=3 (2..4) @ 2275: mean={d_stats[2275]['mu']:.8f} sd={d_stats[2275]['sd']:.6f} margin={d_stats[2275]['margin']:+.8f}")
    for host in ("c1", "d2", "b1"):
        hs = [s for s in sorted(formal) if HOST_MAP[s][0] == host]
        vs = [formal[s]["ema"][2275] for s in hs]
        mu = sum(vs) / D(len(vs))
        sd = (sum((v - mu) ** 2 for v in vs) / D(len(vs) - 1)).sqrt() if len(vs) > 1 else D("0")
        print(f"  Host {host} @ 2275: n={len(hs):2d} seeds={hs} mean={mu:.8f} sd={sd:.6f}")

    # 8. Timing
    t2275 = [float(formal[s]["ttime"][2275]) for s in sorted(formal)]
    t2290 = [float(formal[s]["ttime"][2290]) for s in sorted(formal)]
    pre = [float(formal[s]["ttime"][1125]) / 1125.0 for s in sorted(formal)]
    cool = [float(formal[s]["ttime"][2290] - formal[s]["ttime"][1250]) / 1040.0 for s in sorted(formal)]
    print("\n=== 5. Timing (1x H100 80GB HBM3, mbs=64; excludes step:0 eval compile & validation, includes step 0..124 train-graph compile) ===")
    print(f"  to 2275: mean={sum(t2275)/16:.1f}s ({sum(t2275)/16/60:.2f} min, {sum(t2275)/16/2275:.3f}s/step), range=[{min(t2275):.1f}s, {max(t2275):.1f}s]")
    print(f"  to 2290: mean={sum(t2290)/16:.1f}s ({sum(t2290)/16/60:.2f} min, {sum(t2290)/16/2290:.3f}s/step), range=[{min(t2290):.1f}s, {max(t2290):.1f}s]")
    print(f"  phase rates: pre-1200 (0..1125)={sum(pre)/16:.3f}s/step | cooldown (1250..2290)={sum(cool)/16:.3f}s/step")

    # 9. Paired ablation vs controls_headmd2300 + identical-prefix GPU jitter
    if ctrl:
        print("\n=== 6. Verified Paired Ablation: lookahead2290 - headmd2300 (from controls_headmd2300/) ===")
        c_all = {st: sum(ctrl[s]["ema"][st] for s in range(7)) / D(7) for st in (2275, 2280, 2290, 2300)}
        print(f"  headmd2300 mean (s0..6, n=7): 2275={c_all[2275]:.8f} 2280={c_all[2280]:.8f} 2290={c_all[2290]:.8f} 2300={c_all[2300]:.8f}")
        c_t2275 = [float(ctrl[s]["ttime"][2275]) for s in range(7)]
        c_pre = [float(ctrl[s]["ttime"][1125]) / 1125.0 for s in range(7)]
        c_cool = [float(ctrl[s]["ttime"][2290] - ctrl[s]["ttime"][1250]) / 1040.0 for s in range(7)]
        print(f"  headmd2300 timing (n=7): to 2275={sum(c_t2275)/7:.1f}s ({sum(c_t2275)/7/60:.2f} min, {sum(c_t2275)/7/2275:.3f}s/step), pre={sum(c_pre)/7:.3f}, cool(1250..2290)={sum(c_cool)/7:.3f}")
        paired_dev = cfg["claim"]["paired_dev_seeds"]
        paired_all = cfg["claim"]["paired_all_seeds"]
        paired_heldout = [s for s in paired_all if s not in paired_dev]
        for st in (2275, 2280, 2290):
            for tag, seeds in (("dev s2..4", paired_dev), ("held-out s5..6", paired_heldout), ("all paired s2..6", paired_all)):
                for kind in ("ema", "raw"):
                    diffs = [float(pooled[s][kind][st] - ctrl[s][kind][st]) for s in seeds]
                    n = len(diffs)
                    mu = sum(diffs) / n
                    sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
                    sem = sd / math.sqrt(n) if n > 1 else 0.0
                    tv = mu / sem if sem > 0 else float("nan")
                    wins = sum(1 for x in diffs if x < 0)
                    print(f"  @{st} {kind:3s} {tag:16s}: mean={mu:+.6f} sem={sem:.6f} t={tv:+.3f} wins={wins}/{n} per_seed={[round(x, 6) for x in diffs]}")
        print("\n=== 7. Within-Seed Identical-Prefix GPU Non-Determinism (s2..6, code identical <= 1732) ===")
        for st in (0, 250, 500, 1000, 1250, 1500, 1625, 1750, 1875, 2000, 2125, 2250, 2275):
            diffs = [float(pooled[s]["raw"][st] - ctrl[s]["raw"][st]) for s in paired_all]
            rms = math.sqrt(sum(x * x for x in diffs) / len(paired_all))
            sig = rms / math.sqrt(2.0)
            regime = "identical" if st <= 1732 else "diverged "
            print(f"  step {st:4d} [{regime}]: mean={sum(diffs)/len(paired_all):+.6f} RMS={rms:.6f} sigma_run~={sig:.6f}")

    # 10. Tail-EMA & Anchor-EMA geometry
    print("\n=== 8. Exact EMA Weight Geometry ===")
    for label, start, tau, ev in (
        ("Ours/#424 tail_ema (2060, 65)", 2060, 65.0, 2275),
        ("headmd2300 tail_ema (2134, 75)", 2134, 75.0, 2275),
        ("PR #420 tail_ema (2143, 75)", 2143, 75.0, 2310),
        ("Ours anchor_ema (1780, 100)", 1780, 100.0, 2110),
    ):
        g = tail_geometry(start, tau, ev)
        print(f"  {label:32s} @ {ev}: K={g['k']:3d} w_init={g['w_init']*100:5.2f}% w_last={g['w_last']*100:4.2f}% CoM={g['com']:.1f} (lag={g['lag']:.1f}) N_eff={g['neff']:.1f}")

    # 11. Summary.tsv write or byte-exact check
    header, rows = build_summary_rows(formal, dev)
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    expected_summary_bytes = buf.getvalue().encode("utf-8")
    if args.write_summary:
        SUMMARY_PATH.write_bytes(expected_summary_bytes)
        print(f"\nWrote {SUMMARY_PATH.name} ({len(rows)} rows, {len(expected_summary_bytes)} bytes).")
    elif SUMMARY_PATH.is_file():
        if SUMMARY_PATH.read_bytes() != expected_summary_bytes:
            failures.append("summary.tsv does not match recomputed bytes (run with --write-summary)")
        else:
            print(f"\nsummary.tsv matches recomputed output byte-for-byte ({len(rows)} rows, {len(expected_summary_bytes)} bytes).")
    else:
        failures.append("summary.tsv missing")

    if failures:
        print("\nCLAIM CHECK FAILED:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(
        f"\nALL CHECKS PASSED: formal claim = {claim_step} steps "
        f"(n=16, seeds 5..20, mean={f_stats[claim_step]['mu']:.8f}, "
        f"margin={f_stats[claim_step]['margin']:+.8f} >= {limit}); "
        f"pooled n=19 at {claim_step} mean={p_stats[claim_step]['mu']:.8f} "
        f"(margin={p_stats[claim_step]['margin']:+.8f} >= {limit})."
    )
    print("Note: checks audit the supplied logs; they do not rerun GPU training or prove external provenance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

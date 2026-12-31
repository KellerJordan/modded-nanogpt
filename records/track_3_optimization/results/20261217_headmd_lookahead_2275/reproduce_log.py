#!/usr/bin/env python3
"""Extract the embedded trainer from a submitted logfile and prepare its
reproduction launcher in a new directory (does NOT launch GPU training).

Standard-library only. Inspired by PR #388's ``reproduce_log.py``.

Usage:
    python3 reproduce_log.py H100_seed5.txt /tmp/repro-seed5
    NPROC_PER_NODE=1 bash /tmp/repro-seed5/run.sh
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shlex
import sys

SEP = b"=" * 100
HERE = Path(__file__).resolve().parent


def extract(logfile: Path, output_dir: Path) -> tuple[Path, str, dict]:
    raw = logfile.read_bytes()
    if SEP not in raw:
        raise ValueError(f"{logfile}: missing 100-'=' separator line")
    idx = raw.index(SEP)
    # The trainer emits `print0(code)` followed by `print0("=" * 100)`,
    # adding one trailing newline when `code` already ends with `\n`.
    source_bytes = raw[:idx]
    if source_bytes.endswith(b"\n\n"):
        source_bytes = source_bytes[:-1]
    source_text = source_bytes.decode("utf-8")
    ast.parse(source_text)
    digest = hashlib.sha256(source_bytes).hexdigest()

    body_lines = raw[idx:].decode("utf-8").splitlines()
    protocol = None
    for ln in body_lines:
        if ln.startswith("[Protocol] "):
            protocol = json.loads(ln[len("[Protocol] "):])
            break
    if protocol is None:
        raise ValueError(f"{logfile}: missing [Protocol] JSON line")
    if protocol.get("sha256") != digest:
        raise ValueError(
            f"{logfile}: extracted SHA-256 {digest} != protocol sha256 {protocol.get('sha256')}"
        )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)  # refuse to overwrite existing directory

    script = out / "train_from_log.py"
    script.write_bytes(source_bytes)
    (out / "trainer.sha256").write_text(f"{digest}  train_from_log.py\n", encoding="utf-8")
    (out / "resolved_protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    cmd_args = [
        str(script),
        "--seed", str(protocol["seed"]),
        "--stop-step", str(protocol["stop_step"]),
        "--train-steps", str(protocol["train_steps"]),
        "--val-every", "125",
    ]
    if not protocol.get("compiled", True):
        cmd_args.append("--no-compile")

    repo_root = HERE.parents[3] if len(HERE.parents) >= 4 else Path.cwd()
    launcher = out / "run.sh"
    default_mbs = int(protocol["mbs"])
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"cd -- {shlex.quote(str(repo_root))}\n"
        'exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-'
        + str(protocol["world_size"])
        + '}" '
        + shlex.join(cmd_args)
        + f' --mbs "${{MBS:-{default_mbs}}}" "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher, digest, protocol


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("logfile", type=Path, help="Path to a submitted logfile (root, dev_ablation_logs/, or controls_headmd2300/)")
    ap.add_argument("output_dir", type=Path, help="New output directory (must not exist)")
    args = ap.parse_args()
    try:
        launcher, digest, proto = extract(args.logfile, args.output_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Extracted recipe : {proto.get('recipe')} (seed={proto.get('seed')})")
    print(f"Verified SHA-256 : {digest}")
    print(f"Prepared launcher: bash {shlex.quote(str(launcher))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

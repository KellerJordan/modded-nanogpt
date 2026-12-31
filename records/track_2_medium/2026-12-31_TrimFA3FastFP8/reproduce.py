"""Stage an immutable pair (default), or run the staged trainers on an 8xH100 node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
base = "3eddb98237217c1dfe83aa81ea1024f2885a249a"
history = "records/track_2_medium/2026-12-29_FusedQKMedium/candidate-X/historical/source"
plan = json.loads((here / "plan.json").read_text())


def stage(path, arm):
    path.mkdir(parents=True)
    for file, expected in plan["sources"][arm].items():
        if arm == plan["trial"]:
            src = (here.parents[2] / file).read_bytes()
        else:
            name = f"{history}/{file}" if arm == "record18" else file
            src = subprocess.check_output(["git", "show", f"{base}:{name}"], cwd=here)
        if hashlib.sha256(src).hexdigest() != expected:
            raise ValueError(f"{arm}/{file} differs from the tested copy")
        compile(src, file, "exec")
        (path / file).write_bytes(src)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True, help="new directory for this pair")
    p.add_argument("--historical", action="store_true", help="run only the separate Record 18 control")
    p.add_argument("--run", action="store_true", help="actually launch torchrun")
    p.add_argument("--data-path", type=Path, help="directory containing data/fineweb10B/")
    args = p.parse_args()
    if not 0 <= args.seed < 2**32:
        p.error("seed must be in [0, 2**32)")
    if args.run:
        if os.environ.get("DISABLE_FP8") or not __debug__:
            p.error("unset DISABLE_FP8 and run Python with assertions enabled")
        if not args.data_path:
            p.error("--run requires --data-path")
        data = args.data_path.resolve(strict=True)
        if not (data / "data/fineweb10B/fineweb_val_000000.bin").is_file():
            p.error("missing validation file")
    args.out.mkdir(parents=True)
    arms = ["src", plan["trial"]]
    if args.seed % 2 == 0:
        arms.reverse()
    if args.historical:
        arms = ["record18"]
    for arm in arms:
        stage(args.out / arm, arm)
    print("Staged", args.seed, arms, flush=True)
    if not args.run:
        return
    for arm in arms:
        run = args.out / arm
        env = dict(os.environ, T2_SEED=str(args.seed), T2_ARM=arm,
                   DATA_PATH=str(data), OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        with (run / "console.log").open("xb") as f:
            subprocess.run(["torchrun", "--standalone", "--nproc_per_node=8", "train_gpt_medium.py"],
                           cwd=run, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        log, = (run / "logs").glob("*.txt")
        lines = [s for s in log.read_text().splitlines() if s.startswith("step:") and " val_loss:" in s]
        assert lines[-1].startswith("step:4740/4740 " if args.historical else "step:4150/4150 ")
        print(arm, lines[-1], flush=True)


if __name__ == "__main__":
    main()

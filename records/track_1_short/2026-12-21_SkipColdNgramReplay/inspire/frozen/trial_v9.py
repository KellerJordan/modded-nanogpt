"""One matched #435 experiment, with baseline seeds split around the candidate."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SERIES = "pr435_replay"

def groups(first, reverse=False):
    seeds = list(range(first, first + 4))
    if reverse:
        return [("before", "replay", seeds[:2]), ("middle", "base", seeds), ("after", "replay", seeds[2:])]
    return [("before", "base", seeds[:2]), ("candidate", "replay", seeds), ("after", "base", seeds[2:])]

def run(output, first, reverse=False):
    for block, arm, seeds in groups(first, reverse):
        dest = output / block
        dest.mkdir()
        settings = [dict(name=f"{arm}_s{s}", seed=s, gains=[0.25, 1]) for s in seeds]
        env = dict(os.environ, TRAIN_SEED=str(seeds[0]), NUM_SCHEDULED_ITERATIONS="1455",
                   SCREEN_SETTINGS=json.dumps(settings), TRACK1_OUTPUT_DIR=str(dest), SCREEN_SERIES=SERIES)
        print("BEGIN", block, arm, *seeds, time.ctime(), flush=True)
        logs = Path(arm, "logs")
        old = set(logs.glob("*.txt"))
        rc = subprocess.call(["sh", "run.sh"], cwd=arm, env=env)
        for log in set(logs.glob("*.txt")) - old:
            shutil.copy(log, dest)
        (dest / "exit").write_text(str(rc))
        if rc:
            raise SystemExit(rc)
        for trial in settings:
            r = json.loads((dest / (trial["name"] + ".json")).read_text())
            if (r["label"],r["source"],r["series"],r["seed"],r["steps"],r["tokens"],r["env"]) != (
                trial["name"],arm,SERIES,trial["seed"],1499,411566080,trial):
                raise RuntimeError(f"Unexpected record: {r}")
        print("END", block, time.ctime(), flush=True)

if __name__ == "__main__":
    arm, output, seed, steps = sys.argv[1:]
    if arm not in ("replay", "reverse") or steps != "1499":
        raise SystemExit("expected #435 replay at the unmodified budget")
    run(Path(output).resolve(), int(seed), reverse=arm=="reverse")

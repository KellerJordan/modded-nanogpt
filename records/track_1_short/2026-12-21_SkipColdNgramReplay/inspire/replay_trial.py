"""One matched #435 experiment, with baseline seeds split around the candidate."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def groups(first):
    # Two consecutive matched blocks, eight seeds per order. Separate processes
    # keep each seed at the same position after graph capture in both arms.
    early = list(range(first, first + 8))
    late = list(range(first + 8, first + 16))
    return [("a1", "base", early), ("b1", "replay", early),
            ("b2", "replay", late), ("a2", "base", late)]


def run(output, first):
    series = "pr435_balance"
    for block, arm, seeds in groups(first):
        dest = output / block
        dest.mkdir()
        settings = [dict(name=f"{arm}_s{s}", seed=s, gains=[0.25, 1]) for s in seeds]
        env = dict(os.environ, TRAIN_SEED=str(seeds[0]), NUM_SCHEDULED_ITERATIONS="1455",
                   SCREEN_SETTINGS=json.dumps(settings), TRACK1_OUTPUT_DIR=str(dest), SCREEN_SERIES=series)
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
                trial["name"],arm,series,trial["seed"],1499,411566080,trial):
                raise RuntimeError(f"Unexpected record: {r}")
        print("END", block, time.ctime(), flush=True)

if __name__ == "__main__":
    arm, output, seed, steps = sys.argv[1:]
    if (arm, seed, steps) != ("balance", "650", "1499"):
        raise SystemExit("Expected v12 paired pilot on unchanged #435")
    run(Path(output).resolve(), int(seed))

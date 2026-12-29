"""Diagnostics only. Never use these timings in the speed comparison."""
from pathlib import Path
import json
import math
import os
import shutil
import subprocess
import sys
import time

def check(ok, message):
    if not ok:
        raise ValueError(message)

def launch(root, arm, settings):
    dest = root / arm
    dest.mkdir()
    env = dict(os.environ, TRAIN_SEED="612", NUM_SCHEDULED_ITERATIONS="1455",
               SCREEN_SETTINGS=json.dumps(settings), TRACK1_OUTPUT_DIR=str(dest),
               SCREEN_SERIES="diagnostic_only_pr435")
    print("BEGIN_DIAGNOSTIC", arm, time.ctime(), flush=True)
    rc=subprocess.call(["sh","run.sh"],cwd=arm,env=env)
    for p in (Path(arm)/"logs").glob("*.txt"):
        shutil.copy(p,dest)
    (dest/"exit").write_text(str(rc))
    if rc:
        raise SystemExit(rc)
    return dest

def run(root):
    dest=launch(root,"shadow",[dict(name="shadow_s612", seed=612, gains=[0.25,1])])
    proof=json.loads((dest/"shadow_check.json").read_text())
    for key,value in dict(diagnostic_only=True,seed=612,steps=1499,ranks=8,
                          merge_per_rank=458,mismatches=0,final_table_equal=True).items():
        check(proof[key]==value,key)
    check(0 < proof["prefetch_per_rank"] <= 458, "prefetch count")
    print("END_DIAGNOSTIC shadow",time.ctime(),flush=True)
    # Fixed independent resets within one compiled upstream process. Include all four v7 seeds.
    trials=[dict(name=f"base_{rep}_s{seed}",seed=seed,gains=[0.25,1])
            for rep in ("a","b") for seed in range(612,616)]
    dest=launch(root,"base",trials)
    losses = {}
    for env in trials:
        rec=json.loads((dest/(env["name"]+".json")).read_text())
        for key,value in dict(series="diagnostic_only_pr435",source="base",env=env,
                              steps=1499,tokens=411566080,seed=env["seed"],label=env["name"]).items():
            check(rec[key]==value,key)
        check(math.isfinite(rec["nll"]) and rec["nll"]>0,"nll")
        losses[rec["label"]]=rec["nll"]
    rows=[dict(seed=s,a=losses[f"base_a_s{s}"],b=losses[f"base_b_s{s}"]) for s in range(612,616)]
    data=json.dumps(rows)
    (root/"aa.json").write_text(data)
    print("AA_RESULTS",data,flush=True)
    print("END_DIAGNOSTIC base",time.ctime(),flush=True)

if __name__=="__main__":
    arm,out,seed,steps=sys.argv[1:]
    check((arm,seed,steps)==("shadow","612","1499"),"protocol")
    run(Path(out).resolve())

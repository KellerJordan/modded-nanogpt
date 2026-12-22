"""Recompute the fixed-budget Track 3 tables from the 16 embedded-source logs."""
from decimal import Decimal as D
from pathlib import Path
from statistics import mean, stdev
from hashlib import sha256
import json, re

methods = ("dense", "fact", "pre", "densepre")
steps = [*range(0, 4860, 125), *range(4875, 5401, 25)]
seeds = range(4)

def read(path):
    hashes = json.loads((path / "sources.json").read_text())
    curves = {}
    envs = set()
    for method in methods:
        for seed in seeds:
            name = f"{method}-{seed}"
            code, env, data = (path / (name + ".txt")).read_text().split("\n" + "="*100 + "\n")
            if sha256(code.encode()).hexdigest() != hashes[name]:
                raise ValueError("source mismatch " + name)
            envs.add(env)
            header, *lines = data.splitlines()
            if header != f"seed:{seed}" or len(lines) != len(steps):
                raise ValueError("seed or count mismatch " + name)
            curve = {}
            for step, line in zip(steps, lines):
                m = re.fullmatch(rf"step:{step}/5400 val_loss:(\d+\.\d+) train_time:\d+\.\d+s step_avg:(?:nan|\d+\.\d+)ms", line)
                if not m:
                    raise ValueError(f"invalid validation {name} step {step}")
                curve[step] = D(m[1])
            curves[method,seed] = curve
    if len(envs) != 1:
        raise ValueError("inconsistent environment")
    return curves, envs.pop()

def tables(curves):
    summary = {}
    for method in methods:
        means = {k: mean(curves[method,s][k] for s in seeds) for k in steps}
        first = next((k for k,v in means.items() if (D("3.28")-v)*2 >= D(".004")), None)
        vals = [curves[method,s][5400] for s in seeds]
        summary[method] = (first, means.get(first), means[5400], stdev(vals), vals)
    contrasts = {}
    for a,b in [("fact","dense"), ("pre","fact"), ("densepre","dense"), ("pre","densepre")]:
        diff = summary[a][2] - summary[b][2]
        contrasts[a,b] = (diff, abs(diff)/D(".5").sqrt() >= D(".004"))
    interaction = contrasts["pre","fact"][0] - contrasts["densepre","dense"][0]
    return summary, contrasts, interaction

if __name__ == "__main__":
    curves, env = read(Path(__file__).resolve().parent)
    print(env)
    results, diffs, interaction = tables(curves)
    for method,(k,loss,final,sd,vals) in results.items():
        print(method, "first", k, loss, "final", final, "sd", round(sd,7), *vals)
    for (a,b),(d,passed) in diffs.items():
        print(a, "minus", b, d, "clears absolute difference threshold", passed)
    print("difference of order effects", interaction)

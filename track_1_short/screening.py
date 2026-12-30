"""Set up a training trial and write its result after the clock stops."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from . import fast_spec


def should_run_trial(study, device):
    allowed = torch.empty(1, device=device, dtype=torch.int32)
    if dist.get_rank() == 0:
        allowed.fill_(int(not (study / "stop").exists()))
    dist.broadcast(allowed, src=0)
    return bool(allowed.item())


def apply_rates(manager, rates, study):
    optimizer = manager.optimizer
    optimizer.monitor = fast_spec.Monitor()
    os.environ["SPEC_RECORD"] = str(study / rates["name"])
    for label, bank in optimizer.banks.items():
        if label in fast_spec.BANKS:
            large, small = rates.get(label, rates["gains"])
            bank.spectral_large.fill_(large)
            bank.spectral_small.fill_(small)


def record(study, series, rates, seed, schedule, nll, ms):
    label = rates["name"]
    tokens = sum(schedule.lookup(step)[0].batch_size for step in range(schedule.total_steps))
    result = {
        "label": label,
        "series": series,
        "source": Path(__file__).resolve().parents[1].name,
        "env": rates,
        "steps": schedule.total_steps,
        "seed": seed,
        "tokens": tokens,
        "nll": nll,
        "ms": round(ms),
    }
    with (study / f"{label}.json").open("x") as file:
        json.dump(result, file)
    print("SCREEN_RESULT " + json.dumps(result), flush=True)

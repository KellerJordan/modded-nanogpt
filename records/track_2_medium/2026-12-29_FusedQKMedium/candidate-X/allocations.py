"""Secondary checks for reused hosts and sequential pairs. Never changes the eight-pair test."""
from pathlib import Path
import csv
import json
import statistics as s
from check_logs import inspect
from pairs import describe


def sensitivity(rows, group):
    labels = sorted(set(group.values()))
    assert len(labels) >= 2
    gains = []
    losses = []
    outside = []
    for label in labels:
        within = [r for r in rows if group[r['seed']] == label]
        excluded = [r for r in rows if group[r['seed']] != label]
        assert within and excluded
        gains.append(s.mean(r['saved_ms'] for r in within) / 1000)
        losses.append(s.mean(r['trial_loss'] for r in within))
        outside.append({
            'omit': label,
            'n_remaining': len(excluded),
            'gain_s': s.mean(r['saved_ms'] for r in excluded) / 1000,
            'trial_loss': s.mean(r['trial_loss'] for r in excluded),
        })
    return {'mean_by_group_s': describe(gains, 0),
            'candidate_loss_by_group': describe(losses, 2.92, True),
            'omit_group': outside}


def run(d):
    with (d / 'allocations.csv').open(newline='') as f:
        timeline = list(csv.DictReader(f))
    assert [int(x['seed']) for x in timeline] == list(range(901, 909))
    by_alloc = {}
    by_host = {}
    observed = []
    for item in timeline:
        seed = int(item['seed'])
        row, _ = inspect(d / 'confirmation' / str(seed), d / 'source')
        assert row['seed'] == seed
        observed.append(row)
        by_alloc[seed] = item['allocation']
        by_host[seed] = item['host']
        assert by_alloc[seed] and by_host[seed]
    for key in set(by_alloc.values()):
        which = [x for x in timeline if x['allocation'] == key]
        assert sorted(int(x['position']) for x in which) == list(range(1, len(which) + 1))
        assert len({x['host'] for x in which}) == 1
        subset = [x for x in observed if by_alloc[x['seed']] == key]
        assert len({x['driver'] for x in subset}) == 1
    return {'equal_weight_per_allocation': sensitivity(observed, by_alloc),
            'equal_weight_per_host': sensitivity(observed, by_host)}


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))

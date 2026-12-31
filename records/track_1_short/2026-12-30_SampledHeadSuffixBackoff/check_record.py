"""Reproduce the saved statistics and group sensitivity, or check the two trainer trees before launch."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics as st

HERE = Path(__file__).resolve().parent


def match(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            match(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            match(x, y)
    else:
        assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12), (a, b)


BASE = [0, 1, 399, 400, 401, 402, 414, 415, 416, 417, 647, 648, 649, 650, 881, 882, 883, 884, 923, 924, 925, 926, 1134, 1135, 1136, 1137, 1196, 1197, 1198, 1199, 1223, 1224, 1225, 1226, 1252, 1253, 1254, 1255, 1437, 1438, 1439, 1440, 1473, 1474, 1475, 1476, 1477, 1478]

def check_graphs(log, n_runs, unified_stage2):
    # With a single candidate width throughout Stage 2 the 1254 transition disappears.
    steps = [i for i in BASE if not (unified_stage2 and 1252 <= i <= 1255)]
    graphs = 11 if unified_stage2 else 12
    (row,) = re.findall(r'Sampling steps (\[[0-9, ]+\]) for warmup; ([0-9]+) step-graph configurations '
                        r'\(warmup visits (\[[0-9, ]+\])\)',log)
    assert json.loads(row[0]) == steps and int(row[1]) == graphs and json.loads(row[2]) == [4]*graphs
    assert log.count(f'CUDA graphs sealed: {graphs*2} step, 4 optimizer, 5 fp8 refresh; addresses unchanged across the reset') == n_runs
    for rank in range(8):
        assert log.count(f'[graph:step] rank {rank} self-check') == graphs

def validate(root):
    import statistics_track1 as scoring
    from scipy.stats import t

    def interval(values):
        avg = st.mean(values)
        margin = float(t.ppf(.975, len(values) - 1)) * st.stdev(values) / math.sqrt(len(values))
        return [avg - margin, avg + margin]

    records = scoring.audit(root)
    match(scoring.analyze(records), json.loads((root / 'statistics.json').read_text()))
    with (root / 'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    assert [int(p['seed']) for p in pairs] == scoring.SEEDS
    for row in pairs:
        seed = int(row['seed'])
        assert row['order'] == scoring.DIRECTIONS[seed]
        for field in ('ms', 'nll'):
            a, b = [records[arm, seed][field] for arm in ('base', 'cand')]
            assert [float(row[arm + '_' + field]) for arm in ('base', 'cand', 'delta')] == [a, b, b - a]
    groups = []
    for i, (arm, seeds) in enumerate(scoring.ORDER, 1):
        log = (root / scoring.ARMS[arm] / f'{arm}_block{i}.stdout.txt').read_text()
        check_graphs(log, len(seeds), arm == 'cand' and False)
        if i % 2:
            block = [p for p in pairs if int(p['seed']) in seeds]
            assert len(block) == len(seeds)
            groups.append([st.mean(float(p[k]) for p in block) for k in ('delta_ms', 'delta_nll')])
    result = {'n': len(pairs), 'groups': groups, 'paired_nll_ci95': interval([float(p['delta_nll']) for p in pairs]),
              'group_ms_ci95': interval([g[0] for g in groups]),
              'group_nll_ci95': interval([g[1] for g in groups])}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trees', type=Path)
    ap.add_argument('--record', type=Path, default=HERE)
    args = ap.parse_args()
    if args.trees:
        from runner import code_hash
        blocks = json.loads((args.record / 'provenance.json').read_text())['blocks']
        for arm in ('base', 'cand'):
            actual = code_hash(args.trees / arm)
            assert {b['tree_sha256'] for b in blocks if b['arm'] == arm} == {actual}
            print(arm, actual)
    else:
        validate(args.record)

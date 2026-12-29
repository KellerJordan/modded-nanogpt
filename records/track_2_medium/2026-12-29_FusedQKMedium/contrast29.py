"""Combine only comparisons with the same purpose. No benchmark selection."""
from pathlib import Path
from statistics import mean
import argparse, sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'candidate-X'))
from check_logs import inspect
from audit_anchor import scan_archive

def compare(partial=False):
    groups = {}
    def study(key, variant, seeds, folder='pilot'):
        d = root / ('candidate-' + variant)
        rows = []
        for seed in seeds:
            q = d / folder / str(seed)
            if not q.is_dir() and partial:
                continue
            if folder == 'historical':
                row = scan_archive(q, d / 'historical/source', d / 'source/trial')
            else:
                row = inspect(q, d / 'source')[0]
            assert row['seed'] == seed and row['first'] == ('base' if seed % 2 == 0 else 'trial')
            rows.append(row)
        groups[key] = rows
    study('R vs parent', 'R', (878, 879))
    study('V vs parent', 'V', (878, 879))
    if (root/'candidate-S').is_dir():
        study('S vs parent', 'S', (923, 924))
    study('X vs parent, pilot', 'X', (889, 890))
    study('X vs view only', 'A', (899, 900))
    study('R vs record 18', 'R', (877,), 'historical')
    study('X vs record 18', 'X', (872, 873), 'historical')
    study('X vs parent, confirmation', 'X', range(901, 909), 'confirmation')
    if (root / 'time-control').exists():
        sys.path.insert(0, str(root / 'time-control'))
        from audit_budget import inspect as short
        rows = []
        for seed in (921, 922):
            q = root / 'time-control/pairs' / str(seed)
            if not q.exists() and partial:
                continue
            v = short(q, q.parents[1] / 'source')
            assert v['seed'] == seed
            rows.append(dict(seed=seed, first=v['first'], saved_ms=v['saved_ms'],
                             base_ms=v['short_ms'], trial_ms=v['full_ms'],
                             base_loss=v['short_loss'], trial_loss=v['full_loss']))
        groups['X vs shorter parent'] = rows
    return groups

def interaction(groups):
    keys = ('R vs parent', 'S vs parent', 'X vs parent, pilot', 'X vs view only')
    if not all(len(groups.get(k, [])) == 2 for k in keys):
        return []
    lines = ['', '## Interaction in the exploratory pairs', '',
        'The [exploratory plan](candidate-S/design.md) uses two estimates. Compare the extra saving from adding the kernel **with** the view (A) and **without** it (R). In the second estimate, subtract the parts R and S from the combined saving X in the two pilots. All values below are in seconds. X here excludes seeds 901–908.', '',
        '| Interval | Order | R | S | X | A | A − R | X − R − S |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for key, name in (('saved_ms', 'All updates'), ('steady_1250_4000_ms', '1,250–4,000')):
        for order in ('base','trial',None):
            def effect(k):
                arms = groups[k]
                assert {z['first'] for z in arms} == {'base','trial'}
                return mean(r[key] for r in arms if order is None or r['first']==order)/1000
            r,s,x,a = map(effect,keys)
            label={'base':'Control first','trial':'Candidate first',None:'Mean'}[order]
            lines.append('| '+name+' | '+label+' | '+' | '.join(
                f'{z:+.4f}' for z in (r,s,x,a,a-r,x-r-s))+' |')
    lines.extend(['', 'Within each column, control and candidate shared a node within each seed pair. Across columns the pairs come from different jobs and seeds. The two contrasts share R. Agreement is a consistency check, with no estimate of independence, per-kernel attribution or an interaction p-value.'])
    return lines

def render(groups):
    lines = ['# Distinct comparisons on eight H100s', '',
             'Only the 901–908 row tests the prespecified joint speed and loss claim. Each row averages paired observations. A positive time saving favors the candidate. A positive loss change favors the control. The clocks measure training time from the native logs. The two arms in a pair share a node. Comparisons in separate rows need not share a node, driver or random seed.', '',
             '| Candidate vs control | Seeds | Faster pairs | Control s | Candidate s | Saved s | Control loss | Candidate loss | Loss change |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, rows in groups.items():
        if not rows:
            continue
        def col(field):
            return mean(r[field] for r in rows)
        seeds = [r['seed'] for r in rows]
        seq = str(seeds[0]) if len(rows)==1 else f'{seeds[0]}–{seeds[-1]}' if seeds==list(range(seeds[0],seeds[-1]+1)) else ', '.join(map(str,seeds))
        lines.append('| {} | {} | {}/{} | {:.4f} | {:.4f} | {:+.4f} | {:.8f} | {:.8f} | {:+.8f} |'.format(
            name, seq, sum(r['saved_ms']>0 for r in rows), len(rows), col('base_ms')/1000, col('trial_ms')/1000,
            col('saved_ms')/1000, col('base_loss'), col('trial_loss'), col('trial_loss')-col('base_loss')))
    lines += ['', '## What the controls isolate', '',
              '- **R** changes the transform on every layer. **V** changes it only on four shifted layers. The same seeds were used in these two studies, in separate allocations. **X** combines the all-layer transform with singleton views at the FA3 call. The common parent is [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457).',
              '- **X vs view only** adds the custom transform while retaining the same view on both sides. These two seeds can support a marginal effect claim. The independent S pairs measure the effect of the same view change on the unmodified parent. The [layer experiment](layer-study/README.md) measures all four combinations with synthetic data and a different clock.',
              '- **Record 18** uses a historical 4,740-step trainer. It differs in many ways from the 4,150-step stack in X and R. The full difference includes other contributors’ work. The [direct patch](candidate-X/integration/from-457.patch) is narrower.',
              '- **Shorter parent** uses a preselected 4,065-step rescaled schedule. It has a similar target time budget. Actual time and quality can differ. See the [budget protocol](time-control/design.md). This is a sensitivity check with two seeds.',
              '', '## All observations', '',
              '| Study | Seed | First | Control s | Candidate s | Saved s | Control loss | Candidate loss | Loss change |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for name, rows in groups.items():
        for r in rows:
            seed = r['seed']
            arm = 'control' if r['first']=='base' else 'candidate'
            if name=='X vs shorter parent':
                path=f'time-control/pairs/{seed}'
            else:
                v = 'A' if name=='X vs view only' else name[0]
                f = 'historical' if 'record 18' in name else 'confirmation' if name.endswith('confirmation') else 'pilot'
                path=f'candidate-{v}/{f}/{seed}'
            lines.append(f"| {name} | [{seed}]({path}/scores.jsonl) | {arm} | {r['base_ms']/1000:.3f} | {r['trial_ms']/1000:.3f} | {r['saved_ms']/1000:+.3f} | {r['base_loss']:.8f} | {r['trial_loss']:.8f} | {r['trial_loss']-r['base_loss']:+.8f} |")
    return '\n'.join(lines+interaction(groups))+'\n'

if __name__=='__main__':
    if not __debug__:raise SystemExit('Keep Python assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    s=render(compare(a.partial))
    if a.partial:
        s='# Incomplete study\n\n'+s
    print(s,end='')

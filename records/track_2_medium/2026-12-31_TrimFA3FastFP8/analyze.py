"""Rebuild the paired results from published logs or fresh runs using Python >=3.9 and SciPy."""
from pathlib import Path
from statistics import mean, median, stdev
from math import sqrt
from hashlib import sha256
import argparse
import csv
import json
import re

from scipy import stats


def parse(path, seed, arm, kernel_hash):
    text = path.read_text()
    assert f"run_seed={seed} arm={arm} sha256_kernels={kernel_hash}" in text
    assert re.findall(r"^\|\s+([0-7])\s+NVIDIA H100 80GB HBM3", text, re.M) == list("01234567")
    assert "Running PyTorch 2.10.0+cu128 compiled for CUDA 12.8" in text
    assert "Running Triton version 3.6.0" in text
    steps = 4740 if arm == "record18" else 4150
    train = re.findall(rf"^step:(\d+)/{steps} train_time:(\d+)ms", text, re.M)
    assert [int(s) for s,_ in train] == list(range(1, steps+1))
    vals = re.findall(rf"^step:(\d+)/{steps} val_loss:([\d.]+) train_time:(\d+)ms", text, re.M)
    assert [int(s) for s,_,_ in vals] == [*range(0,steps,250),steps]
    assert all(int(b[2]) > int(a[2]) for a,b in zip(vals,vals[1:]))
    alloc = None
    if steps == 4150:
        assert "warmup_reset_verified model_tensors=17 optimizer_tensors=36 yarn=True sparse_mask=True" in text
        peak, = re.findall(r"^formal_peak_bytes allocated=(\d+) reserved=\d+ world_size=8$", text, re.M)
        alloc = int(peak)/2**30
    return dict(initial=float(vals[0][1]), loss=float(vals[-1][1]), seconds=int(vals[-1][2])/1000,
                peak_GiB=alloc, series=vals)


def summary(values):
    x, sd, n = mean(values), stdev(values), len(values)
    se = sd/sqrt(n)
    hw = float(stats.t.ppf(.975,n-1))*se
    return dict(mean=x, sd=sd, n=n, median=median(values), ci95=[x-hw,x+hw],
                upper99=x+float(stats.t.ppf(.99,n-1))*se)


def compare(rows):
    def field(k):
        return [r[k] for r in rows]
    a,b = field("base_s"),field("trial_s")
    u,v = field("base_loss"),field("trial_loss")
    gain = [a0-b0 for a0,b0 in zip(a,b)]
    changes = [v0-u0 for u0,v0 in zip(u,v)]
    t,p = stats.ttest_rel(a,b)
    wt,wp = stats.ttest_ind(a,b,equal_var=False)
    wins = sum(x>0 for x in gain)
    nonzero = sum(x!=0 for x in gain)
    paired = dict(summary(gain), percent=mean(gain)/mean(a)*100, wins=wins,
                  t=float(t), p_two_sided=float(p), welch_t=float(wt), welch_p_two_sided=float(wp),
                  sign_p=float(stats.binomtest(wins,nonzero,alternative="greater").pvalue) if nonzero else 1.0,
                  by_order={order:mean(x for x,r in zip(gain,rows) if r['order']==order)
                            for order in ('AB','BA')})
    if len(rows)>2:
        subsets = [summary(gain[:i]+gain[i+1:]) for i in range(len(rows))]
        paired['minimum_leave_one_out_mean'] = min(x['mean'] for x in subsets)
        paired['minimum_leave_one_out_lower95'] = min(x['ci95'][0] for x in subsets)
    def quality(x):
        test = stats.ttest_1samp(x,2.92,alternative='less')
        return dict(summary(x), t=float(test.statistic), p_one_sided=float(test.pvalue),
                    individual_le_2_92=sum(q<=2.92 for q in x))
    return dict(base_time=summary(a),trial_time=summary(b),saved_s=paired,
                base_loss=quality(u),trial_loss=quality(v),loss_change=summary(changes),
                base_peak_GiB=mean(field('base_GiB')),trial_peak_GiB=mean(field('trial_GiB')))


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(root, reruns=None):
    plan = json.loads((root/'plan.json').read_text())
    assert sha256((root/'design.md').read_bytes()).hexdigest()==plan['design_sha256']
    rows, segments, history = [], [], []
    assert plan['pairs']==[dict(seed=s,order='ab' if s%2 else 'ba') for s in range(911,919)]
    assert plan['history']==[911,918]
    if reruns is None:
        with (root/'sessions.csv').open() as f:
            sessions = list(csv.DictReader(f))
        order = [f"{p['seed']}-{'base' if a=='a' else 'trial'}.txt" for p in plan['pairs'] for a in p['order']]
        order += [f"{s}-record18.txt" for s in plan['history']]
        assert [r['log'] for r in sessions]==order
        # The public manifest records launch order. Device identities and wall clocks stay private.
        for i,row in enumerate(sessions,1):
            assert int(row['sequence'])==i
            assert sha256((root/'logs'/row['log']).read_bytes()).hexdigest()==row['sha256']
        with (root/'development/results.csv').open() as f:
            dev=list(csv.DictReader(f))
        assert len(dev)==6
        assert {r['log'] for r in dev}=={f'{s}-{a}.txt' for s in (1001,1002) for a in ('src','v03','v04')}
        for row in dev:
            path=root/'development'/row['log']
            assert sha256(path.read_bytes()).hexdigest()==row['sha256']
            r=parse(path,int(row['seed']),row['arm'],plan['sources']['src']['triton_kernels.py'])
            assert (r['seconds'],r['loss'])==(float(row['seconds']),float(row['loss']))
    checked = set()
    def read(seed,arm,tag):
        path = root/'logs'/f'{seed}-{tag}.txt'
        if reruns is not None:
            subdir = f'history-{seed}' if tag=='record18' else f'pair-{seed}'
            path, = (reruns/subdir/arm/'logs').glob('*.txt')
        assert path not in checked
        checked.add(path)
        hashes = plan['sources'][arm]
        text = path.read_text()
        # #460 embeds the trainer and helpers and records triton_kernels.py by hash.
        code = text.split('\n'+'='*100+'\nRunning Python ',1)[0]
        sections = re.split(r'\n# === ([a-z0-9_]+\.py) ===\n',code)
        files = {'train_gpt_medium.py':sections[0],**dict(zip(sections[1::2],sections[2::2]))}
        embedded = {k:sha256(v.encode()).hexdigest() for k,v in files.items()}
        assert {k:v for k,v in hashes.items() if k!="triton_kernels.py"} == embedded
        return parse(path,seed,arm,hashes['triton_kernels.py'])
    for pair in plan['pairs']:
        s=pair['seed']
        a=read(s,'src','base')
        b=read(s,plan['trial'],'trial')
        assert a['initial']==b['initial']
        rows.append(dict(seed=s,order=pair['order'].upper(),base_s=a['seconds'],trial_s=b['seconds'],
                         saved_s=round(a['seconds']-b['seconds'],3),initial_loss=a['initial'],
                         base_loss=a['loss'],trial_loss=b['loss'],loss_change=round(b['loss']-a['loss'],8),
                         base_GiB=a['peak_GiB'],trial_GiB=b['peak_GiB']))
        times=list(zip(a['series'],b['series']))
        for (a0,b0),(a1,b1) in zip(times,times[1:]):
            x,y=int(a1[2])-int(a0[2]),int(b1[2])-int(b0[2])
            segments.append(dict(seed=s,start=int(a0[0]),end=int(a1[0]),base_ms=x,trial_ms=y,
                                 saved_ms=x-y,base_loss=a1[1],trial_loss=b1[1]))
        if s in plan['history']:
            h=read(s,'record18','record18')
            history.append(dict(seed=s,record18_s=h['seconds'],trial_s=b['seconds'],
                                saved_s=round(h['seconds']-b['seconds'],3),
                                record18_loss=h['loss'],trial_loss=b['loss']))
    if reruns is None:
        assert checked==set((root/'logs').glob('*.txt'))
    else:
        root = reruns
    result=compare(rows)
    result['historical']=history
    last = [r for r in segments if r['end']==4150]
    assert len(last)==len(rows) and all(r['start']==4000 for r in last)
    result['last_150_updates'] = {
        'base_s': mean(r['base_ms'] for r in last)/1000,
        'trial_s': mean(r['trial_ms'] for r in last)/1000,
        'base_loss_at_4000': mean(float(r['base_loss']) for r in segments if r['end']==4000),
        'trial_loss_at_4000': mean(float(r['trial_loss']) for r in segments if r['end']==4000),
    }
    write_csv(root/'pairs.csv',rows)
    write_csv(root/'intervals.csv',segments)
    (root/'statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the audit")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--reruns',type=Path,help='audit fresh reproduce.py runs instead of the bundled logs')
    args=parser.parse_args()
    print(json.dumps(audit(args.root,args.reruns),indent=2))

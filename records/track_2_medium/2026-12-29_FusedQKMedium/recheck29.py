"""Offline review of the Medium evidence tree. No GPU, network or project settings."""
from pathlib import Path
import argparse, sys, json, re, math, statistics as stats, subprocess, shutil, tempfile, os, ast, csv

ROOT=Path(__file__).resolve().parent
PKG=('candidate-X','candidate-A','candidate-R','candidate-V','layer-study')
src=lambda x:ROOT/('candidate-'+x)/'source'
def run(d,*args):
    p=subprocess.run([sys.executable,'-IB', '-c',
        'import sys,runpy;sys.path.insert(0,".");sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")',*map(str,args)],cwd=d,capture_output=True,text=True)
    if p.returncode:raise RuntimeError((args,p.stderr[-1600:]))
    return p.stdout
def same(d,e,subset=False):
    assert d.is_dir() and e.is_dir()
    entries=lambda x:{p.name for p in x.iterdir() if p.name!='__pycache__'}
    assert (entries(d)<=entries(e) if subset else entries(d)==entries(e)),(d.name,e.name)
    assert all((d/n).is_file() and (d/n).read_bytes()==(e/n).read_bytes() for n in entries(d))
def links(d,root=ROOT):
    for p in d.rglob('*'):
        assert not p.is_symlink(),p.name
        if p.is_dir():continue
        assert p.stat().st_size < 3500000 and p.suffix not in ('.pt','.bin','.so','.o','.pyc','.whl','.z')
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.md':
            for u in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
                if u.startswith('https://'):continue
                q=(p.parent/u.split('#')[0]).resolve()
                assert not u.startswith('/')and q.is_relative_to(root.resolve()) and q.is_file(),(p.name,u)
def verify_sources(partial_run):
    for k in ('V','R'):same(src('X')/'base',src(k)/'base')
    same(src('A')/'trial',src('X')/'trial')
    for k in ('R','V'):
        assert (src(k)/'trial/shifted_rope.py').read_bytes()==(src('X')/'trial/shifted_rope.py').read_bytes()
    L=ROOT/'layer-study'
    same(L/'source/base',src('X')/'base')
    same(L/'source/trial',src('R')/'trial')
    same(L/'squeeze',src('A')/'base',True)
    same(L/'both',src('X')/'trial',True)
    for k,mode,view in (('X','all',True),('A','all',True),('R','all',False),('V','shifted',False)):
        d=src(k).parent
        run(d,'verify_integration.py','--mode',mode,*(['--squeeze']if view else []))
        run(d,'reproduce_medium.py','--seed',{'X':'901','R':'878','V':'879','A':'899'}[k])
        if k!='A':
            for f in ('verify_layout','check_scope','micro_analysis','test_medium_parser'):run(d,f+'.py')
    run(src('X').parent,'integration/verify.py')
    print(run(src('X').parent/'integration','check_streams.py').strip())
    print(run(src('X').parent,'check_math.py').strip())
    run(src('X').parent,'pairs.py','--test')
    run(src('X').parent,'check_related.py')
    print('PASS portable source preflights, order, AST, schedule, patches, test corruptions and layouts')
    for f in ('review_footnotes','audit_matrix','census','precision_schedule','predict'):run(L,f+'.py')
    print('PASS synthetic attention/layer benchmark, kernel variants, compiler census and projections')
    if (L/'placement/test.jsonl').is_file():
        run(L,'audit_placement.py')
        print('PASS separate K placement benchmark')
    if not partial_run or (L/'packing/test.jsonl').is_file():
        run(L,'audit_packing.py')
        print('PASS separate packed backward benchmark')
    if (L/'scales/bench.jsonl').is_file():
        run(L,'audit_scale_grad.py')
        print('PASS scale-gradient and document-boundary diagnostics')
def pairs(d,folder,expect,partial):
    items=sorted(q for q in (d/folder).glob('*') if q.is_dir() and q.name.isdigit())
    seeds=sorted(int(f.name)for f in items)
    if partial:assert set(seeds)<=set(expect)
    else:assert seeds==sorted(expect),(d.name,folder,seeds,expect)
    if not seeds:return []
    for f in items:
        files=sorted(p.name for p in f.iterdir())
        s=int(f.name)
        arms=('base','trial')if s%2==0 else ('trial','base')
        assert files==[f'00-{arms[0]}-{s}.txt',f'01-{arms[1]}-{s}.txt','scores.jsonl','status.txt']
    if folder=='historical':
        output=run(d,'audit_anchor.py',*items)
        values=[json.loads(x)for x in output.splitlines()]
        for folder in items:
            a,b=sorted(folder.glob('[01]*.txt'))
            def hw(f):
                env=f.read_text().split('\n'+'='*100+'\n')[-2]
                ids=re.findall(r'(?m)^\|\s+([0-7])\s+NVIDIA H100 80GB HBM3.*?\|\s+([0-9A-Fa-f:.]+) ',env)
                assert len(ids)==8 and len(set(y for x,y in ids))==8
                return ids,re.findall(r'Driver Version:\s+([.\d]+)',env)
            assert hw(a)==hw(b)
    else:
        run(d,'check_session.py',*items)
        output=run(d,'check_logs.py',*(['--fixed']if folder=='confirmation' and len(seeds)==8 else []),*items)
        values=json.loads(output)['pairs']
    assert seeds==[v['seed']for v in values]
    for v in values:
        assert v['saved_ms']==v['base_ms']-v['trial_ms']
        assert v['first']==('base' if v['seed']%2==0 else 'trial')
    return values
def time_control(partial):
    d=ROOT/'time-control'
    same(d/'source/trial',src('X')/'trial')
    with tempfile.TemporaryDirectory()as tmp:
        p=Path(tmp)/'short'
        shutil.copytree(src('X')/'base',p)
        subprocess.run(['git','apply','--whitespace=error-all',str(d/'from-457-short.patch')],cwd=p,check=True)
        same(p,d/'source/base')
    run(d,'test_budget_parser.py')
    for n in (921,922):
        run(d,'reproduce_medium.py','--seed',n)
        q=d/'pairs'/str(n)
        if not partial or q.exists():assert json.loads(run(d,'audit_budget.py',q))['seed']==n
    print('PASS exploratory time control preflight and available logs')
def main(partial):
    assert __debug__
    for k in PKG:links(ROOT/k)
    verify_sources(partial)
    for name,folder,expect in [('V','pilot',(878,879)),('R','pilot',(878,879)),('X','pilot',(889,890)),('A','pilot',(899,900)),('R','historical',(877,)),('X','historical',(872,873)),('X','confirmation',tuple(range(901,909)))]:
        d=src(name).parent
        rows=pairs(d,folder,expect,partial)
        if rows:print('PASS',name,folder,len(rows),'mean saving %.4f s'%(stats.mean(r['saved_ms']for r in rows)/1000),'mean loss %.8f'%stats.mean(r['trial_loss']for r in rows))
    if (ROOT/'candidate-S').is_dir():
        d=ROOT/'candidate-S'
        links(d)
        same(src('S')/'base',src('X')/'base')
        same(src('S')/'trial',src('A')/'base')
        run(d,'verify_integration.py','--mode','off','--squeeze')
        run(d,'reproduce_medium.py','--seed','923')
        rows=pairs(d,'pilot',(923,924),partial)
        print('PASS view-only comparison and observed pairs',len(rows))
    if (ROOT/'time-control').is_dir():
        links(ROOT/'time-control')
        time_control(partial)
    d=src('X').parent
    if not partial or (d/'analysis').is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'verification'
            shutil.copytree(d,p,ignore=shutil.ignore_patterns('analysis','__pycache__'))
            run(p,'report_medium.py')
            for filename in ('pairs.csv','boundaries.csv','paired.svg'):
                assert (p/'analysis'/filename).read_bytes()==(d/'analysis'/filename).read_bytes(),filename
            # Compare the published summary to a fresh computation from the logs.
            # The Student interval uses trigonometric functions from the host's libm.
            run(d,'robust_medium.py')
            if not partial or (p/'allocations.csv').is_file():
                run(p,'allocations.py')
            run(ROOT/'layer-study','predict.py','--confirm-X',p/'analysis/pairs.csv')
            print('PASS deterministic regeneration of CSV, summary and chart, robustness checks')
    if (ROOT/'comparisons.md').is_file():
        assert run(ROOT,'contrast29.py')==(ROOT/'comparisons.md').read_text()
        print('PASS deterministic comparison tables')
    print('PASS partial audit only'if partial else 'PASS complete offline audit')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true',help='Check only existing pairs while compute jobs finish')
    if not __debug__:raise SystemExit('Run without -O')
    main(p.parse_args().partial)

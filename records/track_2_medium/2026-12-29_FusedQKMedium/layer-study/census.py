"""Summarize compiler-generated wrapper call sites. This does not measure time."""
from pathlib import Path
import sys, json,re
def audit(file):
    rows=[json.loads(s)for s in file.read_text().splitlines()]
    assert [r["case"] for r in rows]==[[65536,False,True,False,False,False],[65536,True,True,True,False,False]]
    for r in rows:
        print('offset',r['case'][1])
        assert set(r['arm'])=={'base','trial','squeeze','both'}
        for arm, pair in r['arm'].items():
            assert len(pair)==2
            a,b=pair
            assert all(w['counts']['triton_calls']==len(w['triton']) and w['counts']['flash']>=1 for w in pair)
            assert all(w['counts'].get('custom_transform',0)==int(arm in ('trial','both'))for w in pair)
            t=b['triton']
            print(arm, 'Triton call sites fwd/bwd',len(a['triton']),len(t),'select_backward',sum('select_backward'in v for v in t),'slice_backward',sum('slice_backward'in v for v in t))
            for s in t:assert re.fullmatch(r'triton_[A-Za-z0-9_]+',s)
        a,b=(r['arm'][k][1]['triton']for k in ('trial','both'))
        def names(z):return [re.sub(r'_([0-9]+)$','',w)for w in z]
        def changes(a,b):
            t=names(b)
            for n in names(a):
                if n in t:t.remove(n)
                else:yield n
        print('R only',list(changes(a,b)))
        print('X only',list(changes(b,a)))
if __name__=='__main__':
    assert __debug__
    audit(Path(sys.argv[1])if sys.argv[1:]else Path(__file__).resolve().parent/'census/test.jsonl')

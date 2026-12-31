"""Verify scale-gradient results for synthetic layers used to test numerical sensitivity."""
from pathlib import Path
import json, math, statistics as s,sys,ast

def audit(f):
    source=Path(__file__).parent/'test_scale_grad.py'
    node,=[n for n in ast.walk(ast.parse(source.read_text()))if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='cases']
    cases=json.loads(json.dumps(ast.literal_eval(node.value)))
    rows=[json.loads(l)for l in f.read_text().splitlines()]
    assert len(rows)==30 and len(cases)==10
    m=['both-base','trial-base','squeeze-base','both-squeeze','both-trial']
    expected=[(c,s)for c in cases for s in [28741,28742,28743]]
    assert expected==[(row['case'],row['seed'])for row in rows]
    for row in rows:
        n,shift,long,ve,mudd,scales,mode=row['case']
        assert row['fp8']==(n>=49152 and long<=13)
        assert row['unmodified_view_output'] and row['prefix_cut']==1397 and row['shift_boundary']==shift
        assert set(row['comparisons'])==set(m)
        for name,report in row['comparisons'].items():
            assert set(report)=={'y','x','w','scalars'}
            for feat,val in report.items():
                assert all(math.isfinite(a)for a in val.values()) and min(val[k]for k in ('abs','rel','ref','test'))>=0
                assert math.isclose(val['rel'],val['abs']/max(1e-15,val['ref']),rel_tol=2e-6,abs_tol=1e-13)
                assert abs(val.get('cos',0))<=1.002
            x,y=[row['scale_grad'][k]for k in name.split('-')]
            assert len(x)==len(y)==2
            v=report['scalars']
            for k,num in [('test',math.hypot(*x)),('ref',math.hypot(*y)),('abs',math.dist(x,y))]:
                assert math.isclose(v[k],num,rel_tol=1e-6,abs_tol=1e-11)
            if name in ('both-trial','squeeze-base'):assert report['y']['abs']==0
    for kind in ('normal','small','zero_rows'):
        r=[q for q in rows if q['case'][-1]==kind]
        print(kind,len(r))
        for name in ('both-base','squeeze-base','both-squeeze','both-trial'):
            v=[q['comparisons'][name]for q in r]
            med=s.median(t['scalars']['rel'] for t in v)
            worst=max(v,key=lambda t:t['scalars']['rel'])
            z=worst['scalars']
            print(name,'peak rel y/x/w',*[round(max(t[k]['rel']for t in v),7)for k in ('y','x','w')],'scale median / max / abs@max / ref norm',*['%.6g'%a for a in [med,z['rel'],z['abs'],z['ref']]])
    return rows
if __name__=='__main__':
    assert __debug__
    audit(Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).parent/'scales/bench.jsonl')

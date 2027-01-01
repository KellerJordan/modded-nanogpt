"""Offline integrity tests for the single-GPU attribution table."""
from pathlib import Path
import json,math,sys
from verify_integration import complete
def run(root):
    src=root/'source'
    b,t,a,c=[(q/'train_gpt_medium.py').read_text() for q in (src/'base',src/'trial',root/'squeeze',root/'both')]
    assert [complete(s)[0] for s in (b,t,a,c)]==[('off',0),('all',0),('off',1),('all',1)]
    assert len(set(complete(s)[1]for s in (b,t,a,c)))==1
    rows=[json.loads(t)for t in (root/'matrix/test.jsonl').read_text().splitlines()]
    assert len(rows)==12 and rows[-1]['equal'] and rows[-1]['case'][-1]
    rs=rows[:-1]
    tab=[s[1:-1].strip().split('|')for s in (root/'README.md').read_text().splitlines() if s.startswith('| ')][1:]
    assert len(tab)==len(rs)
    ms=['base','trial','squeeze','both']
    count=dict.fromkeys(ms[:-1],0)
    for record,r in zip(rs,tab,strict=True):
        n,shift,fp8,ve,mudd,ev=record['case']
        assert not ev and record['prefix']
        assert [z.strip()for z in r[:4]]==[f'{n:,}',('Yes'if shift else 'No'), ('FP8'if fp8 else 'BF16'),('VE + MUDD' if mudd else 'VE'if ve else 'Plain')]
        b,t,a,c=[record['med_ms'][k]for k in ms]
        assert c<min(b,t,a)
        assert all(abs(x-float(y))<=.00005001 for x,y in zip((b,t,a,c),r[4:8],strict=True))
        assert abs(1000*(t+a-b-c)-float(r[-1]))<=.05001
        for k in count:
            count[k]+=sum(x<y for x,y in zip(record['times_ms']['both'],record['times_ms'][k],strict=True))
    assert count==dict(base=162,trial=157,squeeze=163)
    print('PASS 4 attention definitions, 11 timing rows, 1 evaluation, 165 rounds',count)
if __name__=='__main__':
    assert __debug__
    run(Path(__file__).resolve().parent)

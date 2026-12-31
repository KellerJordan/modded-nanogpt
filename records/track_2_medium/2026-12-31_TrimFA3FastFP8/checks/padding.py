"""CPU audit and minimal patch for FA3 cumulative-length padding only.

python padding.py --src src --patch > padding.patch
python padding.py --src src --candidate trial --tokens > padding-audit.json
Requires DATA_PATH/data/fineweb10B and NumPy for the audit. The optional
--tokens computes SHA-256 over the common sequence of raw uint16 token buffers.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if not __debug__:
    raise RuntimeError("Run this audit with Python assertions enabled")

insert='''
        if align_to_bos:
            # FA3 backward launches work per slot. Drop only unused terminal offsets.
            # Budget one slot per 512 tokens plus slack. Keep the original shape on overflow.
            slots = 32 + num_tokens_local // 512
            if len(cum_lengths) < slots:
                _cum_lengths = _cum_lengths[:slots]
'''
anchor='        _bigram_inputs = get_bigram_hash(_inputs)\n'
name='train_gpt_medium.py'
parser=argparse.ArgumentParser()
parser.add_argument('--src',type=Path,required=True)
parser.add_argument('--patch',action='store_true')
parser.add_argument('--candidate',type=Path)
parser.add_argument('--tokens',action='store_true')
options=parser.parse_args()
src=(options.src/name).read_text()
assert src.count(anchor)==1
changed=src.replace(anchor,anchor+insert)
compile(changed,name,'exec')
if options.patch:
    sys.stdout.writelines(difflib.unified_diff(src.splitlines(True),changed.splitlines(True),'a/'+name,'b/'+name))
    sys.exit()

import numpy as np
def data_code(text):
    return text[text.index('def _load_data_shard'):text.index('def get_ws(')]

# Only execute the verified #460 scheduling routines, never an arbitrary checkout.
assert hashlib.sha256(src.encode()).hexdigest()=='a96c2c8c60e5345f12ec555c8433a50ca6f56e11f1c090dd764c2ff6a3154a37'
actual=(options.candidate/name).read_text() if options.candidate else changed
assert actual==changed
assert data_code(actual)==data_code(changed)
assert data_code(actual).replace(insert,'')==data_code(src)
exec('class BOSFinder:\n'+src[src.index('    def next_batch('):src.index('class DataPreloader:')])
args=SimpleNamespace(num_scheduled_iterations=4125, train_bs_extension=524288,
                     train_bs_schedule=(131072,262144,393216)+(524288,)*9)
exec(src[src.index('def get_bs('):src.index('def get_ws(')])
exec(src[src.index('def next_multiple_of_n('):src.index('@dataclass',src.index('def next_multiple_of_n('))])
exec('def trim(_cum_lengths, cum_lengths, num_tokens_local, align_to_bos):\n'+insert+'        return _cum_lengths\n')
files=sorted((Path(os.environ['DATA_PATH'])/'data/fineweb10B').glob('fineweb_train_*.bin'))
cache={}
def load(i):
    if i not in cache:
        f=files[i]
        hdr=np.fromfile(f,dtype='<i4',count=256)
        a=np.memmap(f,dtype='<u2',offset=1024,mode='r')
        assert tuple(hdr[:2])==(20240520,1) and hdr[2]==len(a)
        cache[i]=a,np.flatnonzero(a==50256)
    data,bos=cache[i]
    b=BOSFinder()
    b.world_size=8
    b.i=b.batch_iter=0
    b.quickload=False
    b.bos_idx,b.size=bos,len(data)
    return b,data

# Deliberately overflow every proposed bucket without overflowing the original
# padded tensor. The fallback passes through exactly the original input.
for t in [16384,32768,49152,65536]:
    n=next_multiple_of_n(t//300,n=128)
    slots=32+t//512
    x=np.arange(n,dtype=np.int32)
    assert trim(x,range(slots),t,True) is x
    assert trim(x,range(slots-1),t,False) is x
    assert len(trim(x,range(slots-1),t,True))==slots

def sweep(steps):
    shard=0
    finder,tokens=load(0)
    h=hashlib.sha256()
    raw=hashlib.sha256()
    cu0,cu1=hashlib.sha256(),hashlib.sha256()
    lengths=defaultdict(list)
    removed=overflow=targets=0
    for j,s in enumerate(steps):
        t=get_bs(s)//8
        try:
            starts,ends=finder.next_batch(t,4096)
        except StopIteration:
            shard+=1
            finder,tokens=load(shard)
            starts,ends=finder.next_batch(t,4096)
        for r,(x,y) in enumerate(zip(starts,ends)):
            if j<5 and shard==0: assert y[-1]<4_000_000
            h.update(np.asarray([s,r,shard,len(x),*x,*y],dtype='<i8').tobytes())
            if options.tokens:
                buf=np.concatenate([tokens[a:b] for a,b in zip(x,y)])
                assert len(buf)==t+1 and buf.dtype==np.dtype('<u2')
                raw.update(buf)
            lens=np.subtract(y,x)
            lens[-1]-=1
            assert lens.sum()==t and lens.min()>=0
            cumulative=lens.cumsum()
            n=next_multiple_of_n(t//300,n=128)
            old=np.full(n,t,dtype='<i4')
            old[0]=0
            old[1:len(cumulative)+1]=cumulative
            new=trim(old,cumulative,t,True)
            assert len(new)>len(cumulative)
            assert new[-1]==old[-1]==t
            assert np.array_equal(new[1:len(cumulative)+1],cumulative)
            assert np.all(old[len(new):]==t)
            rebuilt=np.pad(new,(0,len(old)-len(new)),constant_values=t)
            assert np.array_equal(old,rebuilt)
            cu0.update(old)
            cu1.update(rebuilt)
            lengths[t].append(len(cumulative)+1)
            removed+=len(old)-len(new)
            overflow+=int(len(new)==len(old))
            targets+=t
    assert cu0.digest()==cu1.digest()
    return dict(steps=len(steps),rank_batches=8*len(steps),targets=targets,
                slots={t:dict(old=next_multiple_of_n(t//300,n=128),proposed=32+t//512,
                              max_used=max(v),min_used=min(v)) for t,v in lengths.items()},
                overflow_fallbacks=overflow,unused_terminal_entries_removed=removed,
                common_source_spans_sha256=h.hexdigest(),
                common_token_buffers_sha256=raw.hexdigest() if options.tokens else None,
                original_offsets_sha256=cu0.hexdigest(),restored_offsets_sha256=cu1.hexdigest())

warmup=[0,1,343,344,345,687,688,689,1031,1032,1033,1374,1375,1376,2406,2407,2408,
        3093,3094,3095,3437,3438,3439,3781,3782,3783]
print(json.dumps(dict(source_checked=bool(options.candidate),val_passthrough=True,
                      synthetic_overflow_checks=4,train=sweep(range(4150)),warmup=sweep(warmup)),indent=2))

"""Optional local comparison against the referenced Medium entry points in a Git object store."""
import ast
import collections
import csv
import os
from pathlib import Path
import re
import subprocess
import sys

def classify(source):
    t = ast.parse(source)
    attention, = [x for x in t.body if isinstance(x,ast.ClassDef) and x.name == 'CausalSelfAttention']
    calls = [x for x in ast.walk(attention) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='flash_attn_varlen_func']
    assert len(calls) == 1
    fa3=[ast.unparse(arg) for arg in calls[0].args[:3]]
    conditional,=[node for node in ast.walk(attention) if isinstance(node,ast.If) and ast.unparse(node.test)=='key_offset']
    assignments=[node for node in conditional.body if isinstance(node,ast.Assign) and ast.unparse(node.targets[0]).startswith('k[:, 1:,')]
    assert len(assignments)==2
    targets=[ast.unparse(x.targets[0]) for x in assignments]
    values=[ast.unparse(x.value).removesuffix('.clone()') for x in assignments]
    assert targets==['k[:, 1:, :, self.head_dim // 4:self.head_dim // 2]', 'k[:, 1:, :, 3 * self.head_dim // 4:]']
    assert values==[x.replace('1:,',':-1,')for x in targets]
    assert fa3 == ['q[0]','k[0]','v[0]']
    copies=sum(ast.unparse(x.value).endswith('.clone()')for x in assignments)
    return copies

def main(repository=None):
    rows=list(csv.DictReader((Path(__file__).resolve().parent/'related.csv').read_text().splitlines()))
    sets=collections.defaultdict(set)
    env={k:v for k,v in os.environ.items()if not k.startswith('GIT_')}
    env.update(GIT_NO_LAZY_FETCH='1',GIT_TERMINAL_PROMPT='0',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
    def run(*args):
        return subprocess.check_output(['git','-C',str(repository),*args],env=env)
    checked={}
    missing=0
    assert len(rows)==350
    entries=set()
    for r in rows:
        pr=int(r['pr'])
        commit=r['commit']
        blob=r['trainer_blob']
        assert 1<=pr<=459 and re.fullmatch('[a-f0-9]{40}',commit)
        assert pr not in entries
        entries.add(pr)
        if repository is not None:
            line=run('ls-tree',commit,'train_gpt_medium.py').decode().split()
            assert (line[2] if line else '')==blob
        mode=r['scope']
        if mode=='absent':
            assert not blob and not r['clone_calls']
            missing+=1
            continue
        assert re.fullmatch('[a-f0-9]{40}',blob)
        assert mode in ('two_slices','no_detected_shift')
        copies=r['clone_calls']
        if mode=='two_slices':
            assert copies in ('0','2')
        else:
            assert not copies
        sets[blob].add((mode,copies))
        if repository is not None and blob not in checked:
            source=run('cat-file','blob',blob).decode()
            if mode=='two_slices':
                assert str(classify(source))==copies
            else:
                t=ast.parse(source)
                c,=[a for a in t.body if isinstance(a,ast.ClassDef) and a.name=='CausalSelfAttention']
                assert 'k[:, 1:,' not in ast.unparse(c)
                assert not re.search('stationary|key_offset|offset_key|k_shift|shift_k|shifted keys|qkv_rope|shifted_rope|key_shift|key offset',source,re.I)
            checked[blob]=mode
    assert all(len(v)==1 for v in sets.values())
    assert len(sets)==25 and missing==55 and len(entries)==350
    assert sum(('two_slices','2') in v for v in sets.values())==4
    assert sum(('two_slices','0') in v for v in sets.values())==8
    print('PASS',len(entries),'PR snapshots,',missing,'no root Medium file,',len(sets),'unique trainers,',len(checked),'source bodies read locally')
    examples=list(csv.DictReader((Path(__file__).resolve().parent/'short-examples.csv').read_text().splitlines()))
    assert len(examples)==len({x['blob'] for x in examples})==10
    for e in examples:
        c=e['commit']
        assert any(r['commit']==c and r['pr']==e['pr'] for r in rows)
        assert re.fullmatch('[a-zA-Z0-9_./-]+[.]py',e['source']) and '..' not in e['source'] and not e['source'].startswith('/')
        assert re.fullmatch('[a-f0-9]{40}',e['blob'])
        if repository is None: continue
        blob=run('ls-tree',c,'--',e['source']).decode().split()[2]
        assert e['blob']==blob
        tree=ast.parse(run('cat-file','blob',blob).decode())
        fun,=[q for q in tree.body if isinstance(q,ast.FunctionDef)and q.name==e['function']]
        load,=[n for n in ast.walk(fun) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='x_previous' and 'tl.load(' in ast.unparse(n)]
        assert load.lineno==int(e['load_line'])
        assert 'previous_token' in ast.unparse(load)
        assert 'previous_rstd' in ast.unparse(fun)
    if repository is not None:print('PASS ten short-track forward kernel examples read the previous key')
    records=list(csv.DictReader((Path(__file__).resolve().parent/'medium-examples.csv').read_text().splitlines()))
    assert len(records)==len({r['blob'] for r in records})==64
    assert collections.Counter(Path(r['source']).suffix for r in records)=={'.py':34,'.md':23,'.patch':7}
    assert len({r['source'].split('/')[2] for r in records})==21
    assert sum(int(r['matches'])>0 for r in records)==17
    matching=[r for r in records if int(r['matches'])==9]
    assert len(matching)==8 and sum(r['blob'] in sets for r in matching)==4
    hints=re.compile(r'\bshift(?:ed)?[ _-]?(?:key|k|rope)|\b(?:key|k)[ _-]?(?:offset|shift)|qkv?_rope|qk[^\n]*(?:fuse|rotary|norm|rope)|truncat[^\n]*rope|squeeze\(\s*0\s*\)|select_backward|previous_rstd|next[_ -]?(?:key|tok)|stationary|producer[_-]side',re.I)
    counts=[]
    for r in records:
        assert any(q['pr']==r['pr'] and q['commit']==r['commit'] for q in rows)
        assert re.fullmatch('[0-9a-f]{40}',r['blob']) and '..' not in r['source']
        assert re.fullmatch('records/track_2_medium/[a-zA-Z0-9_./+ -]+',r['source'])
        if repository is None:continue
        assert run('ls-tree',r['commit'],'--',r['source']).decode().split()[2]==r['blob']
        body=run('cat-file','blob',r['blob']).decode()
        hits=[j for j,s in enumerate(body.splitlines(),1) if hints.search(s)]
        assert len(hits)==int(r['matches']) and ' '.join(map(str,hits[:8]))==r['first_lines']
        if len(hits)==9:counts.append(classify(body))
    if repository is not None:
        assert sorted(counts)==[0]+[2]*7
        print('PASS 64 Medium record sources, eight matching attention definitions use two partial assignments')
    if repository is None:print('Source check skipped. Supply a local git repository containing the listed objects to verify the scan.')

if __name__=='__main__':
    if not __debug__: raise SystemExit('Enable assertions')
    if len(sys.argv)>2: raise SystemExit('Provide at most one repository')
    main(sys.argv[1]if len(sys.argv)==2 else None)

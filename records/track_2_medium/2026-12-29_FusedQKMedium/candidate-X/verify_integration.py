"""Check each attention branch and the additive patches without importing PyTorch."""
from pathlib import Path
import ast, sys, tempfile, subprocess, shutil
def complete(s):
    def b(v):return ast.parse(v).body
    def dump(v):return ast.dump(v,include_attributes=False)
    def att(t):
        c,=[f for f in t.body if isinstance(f,ast.ClassDef)and f.name=="CausalSelfAttention"]
        f,=[f for f in c.body if isinstance(f,ast.FunctionDef)and f.name=="forward"]
        return f
    tree=ast.parse(s)
    f=att(tree)
    branch=[i for i,n in enumerate(f.body) if isinstance(n,ast.If)and "HeadTransform.apply" in ast.unparse(n)]
    view=[i for i,n in enumerate(f.body) if isinstance(n,ast.If)and 'q.squeeze' in ast.unparse(n)]
    t=0
    if view:
        i,=view
        alt,=b('if self.training:\n q,k,v=q.squeeze(0),k.squeeze(0),v.squeeze(0)\nelse:\n q,k,v=q[0],k[0],v[0]')
        assert dump(f.body[i])==dump(alt)
        nxt=f.body[i+1]
        assert ast.unparse(nxt.value.func)=='flash_attn_interface.flash_attn_varlen_func'
        assert [ast.unparse(q) for q in nxt.value.args]==list('qkv')
        nxt.value.args=b('q[0],k[0],v[0]')[0].value.elts
        f.body.pop(i)
        t=1
    a='off'
    if branch:
        i,=branch
        n=f.body[i]
        assert dump(n.body[0])==dump(b('q,k,v=HeadTransform.apply(qkv,cos,sin,key_offset)')[0])
        assert len(n.body)==1 and len(n.orelse)==4
        a={'self.training':'all','self.training and key_offset':'shifted'}[ast.unparse(n.test)]
        assert ast.unparse(f.body[i+1].test)=='is_mudd'
        f.body[i:i+2]=n.orelse[:1]+[f.body[i+1]]+n.orelse[1:]
        allowed=b('from shifted_rope import HeadTransform\n'+r'code += "\n# === shifted_rope.py ===\n"+Path(__file__).with_name("shifted_rope.py").read_text()')
        for node in allowed:
            match,=[n for n in tree.body if dump(n)==dump(node)]
            tree.body.remove(match)
    return (a,t),dump(tree)
def compare(root,expected):
    base=root/'base'
    trial=root/'trial'
    f='train_gpt_medium.py'
    a,b=(folder.joinpath(f).read_text()for folder in (base,trial))
    old,g=complete(a)
    changes,h=complete(b)
    assert old==('off',0) and expected==changes
    assert g==h and a[a.index('class GPT('):]==b[b.index('class GPT('):]
    for p in base.iterdir():
        if p.is_file()and p.name!=f:assert (trial/p.name).read_bytes()==p.read_bytes()
    assert (trial/'shifted_rope.py').is_file()==(expected[0]!='off')
    print('PASS attention scope, transform',changes[0],'FA3 view',changes[1])
def check_patch(source,patch):
    with tempfile.TemporaryDirectory()as d:
        work=Path(d)/'clean'
        shutil.copytree(source/'base',work,ignore=shutil.ignore_patterns('__pycache__'))
        subprocess.run(['git','apply','-p2','--whitespace=error-all',str(patch.resolve())],cwd=work,check=True)
        def snap(path):return {p.name:p.read_bytes() for p in path.iterdir() if p.is_file()}
        assert snap(work)==snap(source/'trial')
    print('PASS incremental patch on the PR #457 root layout')
if __name__=='__main__':
    assert __debug__
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,nargs='?',default=Path(__file__).parent/'source')
    p.add_argument('--mode',choices=['all','shifted','off'],default='all')
    p.add_argument('--squeeze',action='store_true')
    p.add_argument('--patch',type=Path,default=Path(__file__).parent/'delta.patch')
    a=p.parse_args()
    compare(a.source,(a.mode,int(a.squeeze)))
    check_patch(a.source,a.patch)

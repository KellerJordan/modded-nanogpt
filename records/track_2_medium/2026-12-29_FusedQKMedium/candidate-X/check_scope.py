"""Fail unless the Medium pair has the planned training-only head transform.
This test does not run the trainer or need a GPU.
"""
from pathlib import Path
import sys, ast, collections, argparse, types, dataclasses
from itertools import groupby
from operator import itemgetter

def same(a,b):
    return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)

def main(source):
    parent,child=source/'base', source/'trial'
    for name in ['LICENSE','shape_aware_fp8_mlp.py','selective_fp8_mlp.py','triton_kernels.py']:
        assert (parent/name).read_bytes()==(child/name).read_bytes(),name
    assert not (parent/'shifted_rope.py').exists()
    module=ast.parse((child/'shifted_rope.py').read_text())
    assert not any(isinstance(v,ast.ImportFrom) and v.module!='torch' for v in ast.walk(module))
    assert all(d.name in ('torch','triton','triton.language') for v in ast.walk(module) if isinstance(v,ast.Import) for d in v.names)
    assert not any(isinstance(v,ast.Name) and v.id in ('open','eval','exec','compile','__import__','targets','target_seq','labels','training_time_ms') for v in ast.walk(module))
    assert not any(isinstance(v,ast.Attribute) and v.attr in ('compile','_inductor','config','dynamo','load_state_dict','cuda_synchronize')for v in ast.walk(module))
    fname='train_gpt_medium.py'
    a,b=((p/fname).read_text()for p in (parent,child))
    # Require byte-exact training, optimization, schedules, data and timers after attention.
    assert a[a.index('class GPT('):]==b[b.index('class GPT('):]
    # Restore the one attention fragment from the parent's own AST nodes.
    old=ast.parse(a)
    new=ast.parse(b)
    removed=0
    for stmt in list(new.body):
        if (isinstance(stmt,ast.ImportFrom) and stmt.module=='shifted_rope' and len(stmt.names)==1 and stmt.names[0].name=='HeadTransform')or(
            isinstance(stmt,ast.AugAssign) and isinstance(stmt.target,ast.Name) and stmt.target.id=='code'
            and 'shifted_rope.py' in ast.unparse(stmt)):
            removed+=1
            new.body.remove(stmt)
    assert removed==2
    def forward(tree):
        impl,=[node for node in ast.walk(tree)if isinstance(node,ast.FunctionDef)and node.name=='forward'and 'attn_args' in [a.arg for a in node.args.args]]
        return impl
    original=forward(old)
    patched=forward(new)
    index,=[i for i,stmt in enumerate(patched.body) if isinstance(stmt,ast.If) and ast.unparse(stmt.test)=='self.training'and 'HeadTransform.apply' in ast.unparse(stmt)]
    gate=patched.body[index]
    assert len(gate.body)==1
    assert same(gate.body[0],ast.parse('q,k,v=HeadTransform.apply(qkv, cos, sin, key_offset)').body[0])
    assert len(gate.orelse)==4
    # The independent V branch is now common to both paths.
    assert ast.unparse(patched.body[index+1].test)=='is_mudd'
    patched.body[index:index+2]=gate.orelse[:1]+[patched.body[index+1]]+gate.orelse[1:]
    # Only the singleton view at the training FA3 boundary may change.
    from verify_integration import compare
    compare(source,('all',1))
    i,=[k for k,stmt in enumerate(patched.body) if isinstance(stmt,ast.If) and 'q.squeeze' in ast.unparse(stmt)]
    nxt=patched.body[i+1]
    assert ast.unparse(nxt.value.func)=='flash_attn_interface.flash_attn_varlen_func'
    assert [ast.unparse(q) for q in nxt.value.args]==list('qkv')
    nxt.value.args=ast.parse('q[0], k[0], v[0]').body[0].value.elts
    patched.body.pop(i)
    assert same(patched,original), 'evaluation differs'
    assert same(new,old), 'unexpected trainer edits'
    # Execute only the audited, unchanged scalar schedules. Extract literal class defaults.
    args=types.SimpleNamespace()
    klass,=[k for k in old.body if isinstance(k,ast.ClassDef)and k.name=='Hyperparameters']
    for node in klass.body:
        if not isinstance(node,ast.AnnAssign):continue
        if node.target.id not in {'num_scheduled_iterations','num_extension_iterations','train_bs_schedule','train_bs_extension','ws_schedule','ws_final','val_batch_size','val_tokens','val_loss_every','train_max_seq_len'}:continue
        assert all(type(e) in (ast.Constant,ast.BinOp,ast.Mult,ast.Load,ast.Tuple) for e in ast.walk(node.value))
        setattr(args,node.target.id,eval(compile(ast.Expression(node.value),'schedule','eval'),{'__builtins__':{}}))
    env={'__builtins__':{},'int':int,'len':len,'min':min,'max':max,'args':args}
    nodes=[k for k in old.body if isinstance(k,ast.FunctionDef) and k.name in {'get_ws','get_bs'}]
    assert len(nodes)==2
    assert all(isinstance(a.func,ast.Name) and a.func.id in env for f in nodes for a in ast.walk(f)if isinstance(a,ast.Call))
    exec(compile(ast.Module(nodes,type_ignores=[]),'schedule','exec'),env)
    n=args.num_scheduled_iterations+args.num_extension_iterations
    assert n==4150
    assert (args.val_tokens,args.val_batch_size,args.val_loss_every)==(10485760,2097152,250)
    cfg=[(env['get_bs'](i),env['get_ws'](i)) for i in range(n+1)]
    assert all(b%8==0 and b//8%16==0 for b,_ in cfg)
    assert sum(b for b,_ in cfg[:-1])==1905262592
    print('PASS parent-equivalent AST outside the training transform, singleton FA3 views, two import/logging statements and independent V branch')
    print('PASS all',len(cfg),'schedule boundaries, per-rank token counts',sorted(collections.Counter(b//8 for b,_ in cfg[:-1]).items()))
    print('PASS fixed 10,485,760-target evaluation and 1,905,262,592 training targets')
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,nargs='?',default=Path(__file__).parent/'source')
    main(p.parse_args().source)


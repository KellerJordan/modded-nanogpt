"""Compare syntax trees for selected upstream data and evaluation paths. CPU only."""
from pathlib import Path
import argparse
import ast
import tempfile

from verify import git, here, master

root = here.parent
name = 'train_gpt_medium.py'


def node(tree, symbol):
    found, = [s for s in tree.body if getattr(s, 'name', None) == symbol]
    return found


def dump(tree):
    return ast.dump(tree, include_attributes=False)


def anchored():
    # Recover the trainer in the pinned combined patch. Do this only in a new directory.
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve()
        for p in (root/'source/trial').iterdir():
            (work/p.name).write_bytes(p.read_bytes())
        git(work, ['apply', '--whitespace=nowarn', '--reverse'], (here/'from-master.patch').read_bytes())
        assert sorted(p.name for p in work.iterdir()) == ['LICENSE', name]
        assert (work/name).read_bytes() != (root/'source/trial'/name).read_bytes()
        return (work/name).read_bytes()


def original_record(repo):
    path = 'records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/354be270-7d41-44b7-8064-f040923f024f.txt'
    record = git(repo.resolve(), ['show', master+':'+path])
    source, sep, _ = record.partition(b'='*100+b'\n')
    assert sep and source.endswith(b'dist.destroy_process_group()\n\n')
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve()
        f = work/'record18.py'
        f.write_bytes(source)
        git(work, ['apply', '--whitespace=nowarn'], (root/'historical/upstream440.patch').read_bytes())
        assert f.read_bytes() == (root/'historical/source'/name).read_bytes()
    print('PASS original Record 18 trainer prefix plus compatibility patch')


def settings(tree):
    return {a.target.id: dump(a.value) for a in node(tree,'Hyperparameters').body if isinstance(a, ast.AnnAssign)}


def inputs(tree):
    names = ('BOS_ID', 'data_path', 'args.train_files', 'args.val_files',
             'grad_accum_steps', 'train_loader', 'val_loader', 'training_time_ms', 't0')
    items = [dump(e) for e in tree.body if isinstance(e,ast.Assign)
             and ast.unparse(e.targets[0]) in names]
    assert len(items) == 10
    return items


def generator(tree, has_feature):
    g = node(tree, 'distributed_data_generator')
    if has_feature:
        fn = node(tree, 'get_bigram_hash')
        # This inherited function copies inputs. No targets or subsequent positions.
        assert dump(fn) == dump(ast.parse('''
def get_bigram_hash(x):
    rand_int_1 = 36313
    rand_int_2 = 27191
    mod = args.bigram_vocab_size - 1
    x = x.to(torch.int32)
    out = torch.empty_like(x, pin_memory=True)
    out.copy_(x)
    out[0] = mod
    out[1:] = torch.bitwise_xor(rand_int_1 * out[1:], rand_int_2 * out[:-1]) % mod
    return out
''').body[0])
        loop, = [s for s in g.body if isinstance(s, ast.While)]
        pos, = [j for j,s in enumerate(loop.body) if ast.unparse(s) == '_bigram_inputs = get_bigram_hash(_inputs)']
        y = loop.body[pos + 1].value
        assert isinstance(y, ast.Yield) and isinstance(y.value, ast.Tuple)
        assert len(y.value.elts) == 5
        assert [ast.unparse(v) for v in y.value.elts[3:]] == [
            "_bigram_inputs.to(device='cuda', non_blocking=True)", '_bigram_inputs.numpy()']
        del y.value.elts[3:]
        del loop.body[pos]
    return dump(g)


def validation(tree, has_feature):
    loop, = [s for s in tree.body if isinstance(s,ast.For) and ast.unparse(s.target)=='step'
             and 'step_avg' in ast.unparse(s)]
    test = loop.body[2]
    assert isinstance(test, ast.If) and 'args.val_loss_every' in ast.unparse(test.test)
    if has_feature:
        unpack, use = test.body[8].body[0].body
        assert [ast.unparse(a) for a in unpack.targets[0].elts[3:]] == ['bigram_inputs', '_']
        assert ast.unparse(use.value.args[3]) == 'bigram_inputs'
        del unpack.targets[0].elts[3:]
        del use.value.args[3]
    # Old root displays four decimals. Both measured versions report eight.
    fmt, = [p for p in ast.walk(test) if isinstance(p,ast.FormattedValue)
            and ast.unparse(p.value)=='val_loss']
    spec, = fmt.format_spec.values
    assert spec.value in ('.4f', '.8f')
    spec.value = '.8f'
    assert 'dist.reduce(val_loss, 0, op=dist.ReduceOp.AVG)' in ast.unparse(test)
    assert ast.unparse(test).count('torch.cuda.synchronize()') == 2
    return dump(ast.Module(body=loop.body[:3], type_ignores=[]))


def ce(tree, transposed):
    gpt = node(tree, 'GPT')
    f = node(gpt,'forward')
    case, = [k for k in f.body if isinstance(k,ast.If) and ast.unparse(k.test)=='not self.training'
             and 'F.cross_entropy' in ast.unparse(k)]
    assert 'reduction=' in ast.unparse(case)
    if transposed:
        logits = case.body[1].body[0]
        product = logits.value.func.value
        assert isinstance(product,ast.BinOp) and isinstance(product.op, ast.MatMult)
        assert ast.unparse(product.right)=='self.lm_head.weight.bfloat16()'
        # Only compare call structure here. Shapes and model weights differ across records.
        logits.value.func.value = ast.Call(ast.parse('F.linear',mode='eval').body,
                                          [product.left,product.right],[])
    return dump(case)


def compiler(folder):
    configs = []
    for file in folder.glob('*.py'):
        for k in ast.walk(ast.parse(file.read_bytes())):
            if isinstance(k,ast.Call) and ast.unparse(k.func)=='torch.compile':
                assert len(k.args) <= 1
                assert [ast.unparse(x) for x in k.keywords] in (
                    [],['dynamic=False','fullgraph=True'],['fullgraph=True'])
            if isinstance(k,ast.Attribute) and isinstance(k.ctx,ast.Store):
                if '.config.' in ast.unparse(k):
                    assert ast.unparse(k)=='dynamo.config.recompile_limit'
            if isinstance(k,ast.Assign) and '.config.' in ast.unparse(k.targets[0]):
                configs.append(ast.unparse(k))
    assert configs == ['dynamo.config.recompile_limit = 64']


def check():
    assert __debug__
    dirs = (root/'historical/source',root/'source/base',root/'source/trial')
    for d in dirs:
        compiler(d)
    text = [(d/name).read_bytes() for d in dirs]
    trees = [ast.parse(s) for s in [anchored(), *text]]
    for key in ('_load_data_shard','BOSFinder','DataPreloader','get_bs','next_multiple_of_n'):
        assert len({dump(node(t,key)) for t in trees}) == 1, key
    assert all(inputs(t)==inputs(trees[0]) for t in trees)
    a, b, c, d = map(settings, trees)
    assert a == b and c == d
    assert c['val_tokens'] == dump(ast.parse('10485760', mode='eval').body)
    assert c['val_batch_size'] == dump(ast.parse('4*64*1024*8', mode='eval').body)
    assert c.keys() - a.keys() == {'bigram_vocab_size'} and not a.keys()-c.keys()
    assert {k for k in a if a[k]!=c[k]} == {'num_scheduled_iterations',
                                             'num_extension_iterations','ws_schedule','ws_final'}
    for test in (generator,validation,ce):
        assert len({test(t,i>=2) for i,t in enumerate(trees)}) == 1, test.__name__
    print('PASS loader, input-only bigrams, validation reduction, clock and direct compiler settings')
    end = 0
    for step in range(5):
        for rank in range(8):
            first = 1 + step*2097152 + rank*262144
            assert first == end+1
            end = first + 262144 - 1
    assert end == 10485760
    print('PASS contiguous validation target indices 1 through',end)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master-repo',type=Path,help='Optional local checkout containing the pinned historical log')
    options = parser.parse_args()
    check()
    if options.master_repo:
        original_record(options.master_repo)

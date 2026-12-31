"""Synthetic tests only. No real scores, GPUs or network are involved."""
from pathlib import Path
import tempfile,sys,os,hashlib,json
from audit_medium import parse,scan,analyze
from reproduce_medium import checked_sources
from check_scope import main
def synthetic(src,work,seed):
    work.mkdir(mode=0o700)
    order=['base','trial']if seed%2==0 else ['trial','base']
    for i,arm in enumerate(order):
        folder=src/arm
        source=(folder/'train_gpt_medium.py').read_text()
        for name in ["shifted_rope.py","selective_fp8_mlp.py","shape_aware_fp8_mlp.py"]:
            if (folder/name).is_file():source+=f"\n# === {name} ===\n"+(folder/name).read_text()
        source+='\n'+'='*100+'\nRunning PyTorch synthetic\nRunning Triton synthetic\nH100\n'
        source+=f"run_seed={seed} arm={arm} sha256_kernels="+hashlib.sha256((folder/'triton_kernels.py').read_bytes()).hexdigest()+'\n'
        source+='warmup_reset_verified model_tensors=0 optimizer_tensors=0 yarn=True sparse_mask=True\n'
        scale=3 if arm=='trial' else 4
        lines=[]
        for j in range(4151):
            if j:lines.append(f'step:{j}/4150 train_time:{j*scale}ms step_avg:0.00ms')
            if j%250==0 or j==4150:lines.append(f'step:{j}/4150 val_loss:9.00000000 train_time:{j*scale}ms step_avg:0.00ms')
        source+='\n'.join(lines)+'\nformal_peak_bytes allocated=1 reserved=2 world_size=8\n'
        (work/('%02d-%s-%d.txt'%(i,arm,seed))).write_text(source)
        z=dict(order=i,arm=arm,seed=seed,steps=4150,tokens=1905262592,initial=9.,loss=9.,train_ms=4150*scale,peak=1)
        with (work/'scores.jsonl').open('a')as f:print(json.dumps(z),file=f)
        changes=[('world_size=8','world_size=7'),('step:10/4150','x:10/4150'),('step:2750/4150 val_loss','xx:2750/4150 val_loss'),('sha256_kernels=', 'sha256_kernels=wrong'),('warmup_reset_verified model_tensors=0','removed'),('import os','import os # changed')]
        for a,b in changes:
            test=source.replace(a,b)
            assert test!=source
            try:parse(test,folder,seed,arm)
            except AssertionError:pass
            else:raise RuntimeError('missed '+a)
    (work/'status.txt').write_text('1 done\n')
    return scan(work,src)[0]
if __name__=='__main__':
    assert __debug__
    root=Path(sys.argv[1])if sys.argv[1:]else Path(__file__).parent/'source'
    checked_sources(root)
    if (root/'trial/shifted_rope.py').exists():main(root)
    with tempfile.TemporaryDirectory() as tmp:
        rows=[synthetic(root,Path(tmp)/str(i),i)for i in [0,1]]
        y=analyze(rows)
        assert y['n']==2 and y['saving_ms']['mean']==4150 and y['trial_over']==2
    print('PASS synthetic pairs in both orders and 24 rejected corruptions')

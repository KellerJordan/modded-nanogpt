"""Exercise both control orders with synthetic temporary data, never training logs."""
import sys,re,hashlib, tempfile, json, shutil
from pathlib import Path
from audit_budget import check_arm, inspect
from reproduce_medium import consume
def mock(root,tag,arm,seed,t):
    wd=root/tag
    shutil.copytree(Path(__file__).resolve().parent/'source'/arm,wd)
    logd=wd/'logs';logd.mkdir()
    header=(wd/'train_gpt_medium.py').read_text()
    for k in ('shifted_rope.py','selective_fp8_mlp.py','shape_aware_fp8_mlp.py'):
        if (wd/k).is_file():header+='\n# === '+k+' ===\n'+(wd/k).read_text()
    mark='\n'+'='*100+'\n'
    header+=mark+'Synthetic unit test | Running PyTorch 2.10.0+cu128\nRunning Triton version 3.6.0\nDriver Version: 0.0\n'
    header+='\n'.join(f'| {i} NVIDIA H100 80GB HBM3 | {i}:00.0 |' for i in range(8))+mark
    header+=f"run_seed={seed} arm={arm} sha256_kernels="+hashlib.sha256((wd/'triton_kernels.py').read_bytes()).hexdigest()+'\n'
    k=[0,337,674,1010,1347,2357,3030,3367,3704] if t==4065 else [0,344,688,1032,1375,2407,3094,3438,3782]
    warm=[x+e for x in k for e in [-1,0,1]if x+e>=0]
    header+=f'Sampling steps {warm} for warmup\nResetting Model\nwarmup_reset_verified model_tensors=17 optimizer_tensors=36 yarn=True sparse_mask=True\n'
    timer=[]
    for i in range(t+1):
        if i>0:timer.append(f'step:{i}/{t} train_time:{i*10}ms step_avg:10.00ms')
        if i%250==0 or i==t:timer.append(f'step:{i}/{t} val_loss:9.00000000 train_time:{i*10}ms step_avg:{10 if i else 0}.00ms')
    contents=header+'\n'.join(timer)+'\nformal_peak_bytes allocated=1 reserved=2 world_size=8\n'
    (logd/'synthetic.txt').write_text(contents)
    for a,b in (('world_size=8','world_size=7'),('step:10/','x:10/'),('sha256_kernels=','sha256_kernels=bad'),('warmup_reset_verified model_tensors=17','missing'),('import os','import os # invalid'),('Sampling steps [0,','Sampling steps [3,')):
        change=contents.replace(a,b)
        assert change!=contents
        try:check_arm(change,wd,seed,arm)
        except AssertionError:pass
        else:raise ValueError(a)
def test(s):
    with tempfile.TemporaryDirectory()as tmp:
        root=Path(tmp)
        text=['0 hardware 8 NVIDIA H100 80GB HBM3, 0.0']
        for i,a in enumerate(['base','trial'] if s%2==0 else ['trial','base']):
            tag=f'{i:02d}-{a}-{s}'
            text.append(f'{100*i} begin {tag}')
            mock(root,tag,a,s,4065 if a=='base' else 4150)
            consume(root,a,i,s,100.)
        (root/'status.txt').write_text('\n'.join(text+['200 done'])+'\n')
        row=inspect(root,Path(__file__).resolve().parent/'source')
        assert row['saved_ms']==-850 and row['loss_delta']==0
if __name__=='__main__':
    assert __debug__
    for s in (921,922):test(s)
    print('PASS both short controls and 24 synthetic rejection tests')

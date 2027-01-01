"""Relay public runtime/data assets through a task-owned global spool until the fixed experiment completes."""
from pathlib import Path
import hashlib,json,shutil,struct,tarfile,time,traceback

COURSE=Path('/inspire/qb-ilm2/project/convex-and-nonlinear-optimization')
ASSETS=COURSE/'260108090044/nanogpt-record-20261222/runtime-assets'
DATA=COURSE/'public/fineweb10B'
RELAY=Path('/inspire/hdd/global_user/260108090044/nanogpt-final-compat-relay-20261224')
OLD_DATA=RELAY.parent/'sr17-tmp/data'
RELAY.mkdir(exist_ok=True)
state={'started_epoch':time.time(),'complete':False,'gpu_used':False,'files':[]}
def save(name,data):
    p=RELAY/name;t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(data,indent=2));t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def wait_ack(name,sha):
    p=RELAY/'acks'/name
    while True:
        if p.is_file():
            try:
                if json.loads(p.read_text())['sha256']==sha:return
            except ValueError:pass
        time.sleep(1)
try:
    assert not (RELAY/'producer-state.json').exists(),'Relay already started; reconcile before retry'
    save('producer-state.json',state)
    fa3=json.loads((ASSETS/'fa3-stage-state.json').read_text());assert fa3['complete']
    py310=json.loads((ASSETS/'py310-wheel-state.json').read_text());assert py310['complete']
    native=json.loads((RELAY.parent/'nanogpt-study-20261223/native-py310-dependencies.json').read_text());assert native['complete']
    assert any(name.startswith('tomli-') for name in native['wheels']) and any(name.startswith('exceptiongroup-') for name in native['wheels'])
    for name,sha in native['wheels'].items():assert digest(RELAY.parent/'nanogpt-study-20261223/native-py310-wheels'/name)==sha
    archive=RELAY/'runtime-assets.tgz'
    if archive.exists():
        info=json.loads((RELAY/'runtime-manifest.json').read_text())
        assert info['archive']==str(archive) and digest(archive)==info['sha256']
        assert archive.stat().st_size==info['bytes']
    else:
        archive=RELAY/'runtime-assets.tgz';part=archive.with_suffix('.part')
        with tarfile.open(part,'w:gz',compresslevel=1) as tar:
            for p in sorted((Path('/inspire/hdd/global_user/260108090044/nanogpt-study-20261223/native-py310-wheels')).glob('*.whl')):
                tar.add(p,arcname=str(Path('runtime-assets/wheels')/p.name),recursive=False)
            base=ASSETS/'hf-cache/hub/kernels--devenpzak--flash-attn3-12864/snapshots/64c1e6d1f2780e7931839f41426ddcdb564a7cb9'
            for name,v in fa3['files'].items():
                p=base/name;assert digest(p)==v['sha256']
                tar.add(p,arcname=str(Path('runtime-assets/hf-cache/hub/kernels--devenpzak--flash-attn3-12864/snapshots/64c1e6d1f2780e7931839f41426ddcdb564a7cb9')/name),recursive=False)
            for name in ['fa3-stage-state.json','py310-wheel-state.json']:
                tar.add(ASSETS/name,arcname='runtime-assets/'+name,recursive=False)
        part.replace(archive);assert archive.stat().st_size<1_500_000_000
        info={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest(archive)}
    save('runtime-manifest.json',info);state['runtime_archive']=info;save('producer-state.json',state)
    wait_ack('runtime.json',info['sha256']);archive.unlink()
    staged=RELAY/'staged';staged.mkdir(exist_ok=True)
    for name in [*(f'fineweb_train_{i:06d}.bin' for i in range(1,41)),'fineweb_val_000000.bin']:
        src=DATA/name;assert src.is_file()
        with src.open('rb') as f:header=list(struct.unpack('<3i',f.read(12)))
        assert header[0]==20240520 and header[1]==1
        sha=digest(src)
        identity=json.loads((RELAY.parent/'nanogpt-study-20261223/public-dataset-identity.json').read_text())
        expected=next(v for v in identity['files'] if v['name']==name)
        assert sha==expected['upstream_sha256'] and src.stat().st_size==expected['upstream_bytes']
        candidate=staged/name;temp=candidate.with_suffix('.part');shutil.copyfile(src,temp)
        assert digest(temp)==sha;temp.replace(candidate)
        reused=False
        fileinfo={'name':name,'bytes':src.stat().st_size,'header':header,'sha256':sha,
                  'relay_path':str(candidate),'reused_existing_readonly':reused}
        state['files'].append(fileinfo);save('producer-state.json',state)
        save('data-manifest.json',{'complete':False,'files':state['files']})
        wait_ack(name+'.json',sha)
        if candidate.parent==staged:candidate.unlink()
    save('data-manifest.json',{'complete':True,'files':state['files']})
    state.update(complete=True,finished_epoch=time.time());save('producer-state.json',state)
except Exception as e:
    state.update(error_class=type(e).__name__,error=str(e),finished_epoch=time.time());save('producer-state.json',state)
    raise

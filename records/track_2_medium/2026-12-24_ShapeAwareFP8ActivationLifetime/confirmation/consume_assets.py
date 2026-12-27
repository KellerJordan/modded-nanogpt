"""Copy verified public assets into a separate Public Research study directory."""
from pathlib import Path
import hashlib,json,shutil,tarfile,time

ROOT=Path('/inspire/hdd/global_user/260108090044/nanogpt-final-compat-20261224/assets')
LOCAL=Path('/tmp/ngpt-final-compat-1224');LOCAL.mkdir(parents=True,exist_ok=True)
RELAY=Path('/inspire/hdd/global_user/260108090044/nanogpt-final-compat-relay-20261224')
ROOT.mkdir(parents=True,exist_ok=True);(RELAY/'acks').mkdir(parents=True,exist_ok=True)
state={'started_epoch':time.time(),'complete':False,'gpu_used':False,'copied_data':[]}
def save(path,data):
    t=path.with_name(path.name+'.tmp');t.write_text(json.dumps(data,indent=2));t.replace(path)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read_when_ready(p):
    while True:
        try:return json.loads(p.read_text())
        except (OSError,ValueError):time.sleep(1)
try:
    assert not (ROOT/'asset-state.json').exists(),'Asset consumer already started'
    save(ROOT/'asset-state.json',state)
    runtime=read_when_ready(RELAY/'runtime-manifest.json');src=Path(runtime['archive'])
    assert src.parent==RELAY and digest(src)==runtime['sha256']
    archive=LOCAL/'runtime-assets.tgz';shutil.copyfile(src,archive);assert digest(archive)==runtime['sha256']
    with tarfile.open(archive,'r:gz') as tar:
        for item in tar:
            rel=Path(item.name);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[0]=='runtime-assets'
            assert item.isfile(),item.name
            target=LOCAL/rel;target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_name(target.name+'.part')
            with tar.extractfile(item) as f,temp.open('wb') as out:shutil.copyfileobj(f,out,8*1024*1024)
            temp.replace(target)
    fa3=json.loads((LOCAL/'runtime-assets/fa3-stage-state.json').read_text())
    base=LOCAL/'runtime-assets/hf-cache/hub/kernels--devenpzak--flash-attn3-12864/snapshots/64c1e6d1f2780e7931839f41426ddcdb564a7cb9'
    assert all(digest(base/n)==v['sha256'] for n,v in fa3['files'].items())
    save(RELAY/'acks/runtime.json',{'sha256':runtime['sha256']});archive.unlink()
    state['local_root']=str(LOCAL);state['runtime_ready']=True;save(ROOT/'asset-state.json',state)
    data=LOCAL/'data/fineweb10B';data.mkdir(parents=True,exist_ok=True)
    while True:
        manifest=read_when_ready(RELAY/'data-manifest.json')
        for f in manifest['files']:
            name=f['name']
            if name in state['copied_data']:continue
            src=Path(f['relay_path']);assert src.is_relative_to(RELAY.parent)
            target=data/name;temp=target.with_suffix('.part')
            shutil.copyfile(src,temp);assert digest(temp)==f['sha256'];temp.replace(target)
            state['copied_data'].append(name);save(ROOT/'asset-state.json',state)
            save(RELAY/'acks'/(name+'.json'),{'sha256':f['sha256']})
        if manifest['complete']:
            assert len(state['copied_data'])==41
            save(ROOT/'data-manifest.json',manifest)
            state.update(complete=True,finished_epoch=time.time());save(ROOT/'asset-state.json',state);break
        time.sleep(1)
except Exception as e:
    state.update(error_class=type(e).__name__,error=str(e),finished_epoch=time.time());save(ROOT/'asset-state.json',state)
    raise

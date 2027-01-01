"""Check isolated application and reversal with git. No checkout writes or network."""
from pathlib import Path
import sys, subprocess, argparse, tempfile, os
here=Path(__file__).resolve().parent
source=here.parent/'source'
master='4ea6b937337a4889b8cfe3f38a93d120048d8f71'
parent='63a7343e5ab799b313be503cc3bd1c39ed424115'
def read(d):
    assert d.is_dir()and not d.is_symlink()
    assert all(f.is_file()and not f.is_symlink()for f in d.iterdir())
    return {f.name:f.read_bytes() for f in d.iterdir()}
def git(cwd,args,data=None):
    # Ensure even a caller inside another checkout cannot affect the apply step.
    env={k:v for k,v in os.environ.items()if not k.startswith('GIT_')}
    env.update(GIT_CEILING_DIRECTORIES=str(cwd.parent),GIT_NO_LAZY_FETCH='1',
               GIT_TERMINAL_PROMPT='0',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(['git',*args],cwd=cwd,env=env,check=True,input=data,stdout=subprocess.PIPE).stdout
def repo_snapshot(d,rev,names):
    return {n:git(d,['show',rev+':'+n])for n in sorted(names)}
def verify(old,patch,trial,inherited=False):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        for k,v in old.items():(root/k).write_bytes(v)
        payload=(here/patch).read_bytes()
        cmd=['apply','--whitespace='+('nowarn' if inherited else 'error-all'),'-p1']
        git(root,cmd+['--check'],payload)
        git(root,cmd,payload)
        assert read(root)==trial
        for f in root.glob('*.py'):compile(f.read_bytes(),f.name,'exec')
        git(root,['apply','-p1','--reverse','--whitespace=nowarn','--check'],payload)
        git(root,['apply','-p1','--reverse','--whitespace=nowarn'],payload)
        assert read(root)==old
        print('PASS',patch,'exact candidate, Python syntax, exact reversal')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--master-repo',type=Path,help='Local Git checkout containing the pinned master revision')
    p.add_argument('--parent-repo',type=Path,help='Optional Git checkout containing the pinned parent PR')
    a=p.parse_args()
    base=read(source/'base')
    trial=read(source/'trial')
    assert base.keys()<=trial.keys()
    assert {k for k,v in trial.items() if base.get(k)!=v}=={'train_gpt_medium.py','shifted_rope.py'}
    if a.parent_repo:
        assert base==repo_snapshot(a.parent_repo.resolve(),parent,base)
        print('PASS baseline matches pinned #457 root')
    verify(base,'from-457.patch',trial)
    if a.master_repo:
        d=a.master_repo.resolve()
        names={'LICENSE','train_gpt_medium.py'}
        files=set(git(d,['ls-tree','--name-only',master]).decode().splitlines())
        assert files&trial.keys()==names
        verify(repo_snapshot(d,master,names),'from-master.patch',trial,True)
    else:
        print('SKIP combined patch without the pinned master checkout')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions enabled')
    main()

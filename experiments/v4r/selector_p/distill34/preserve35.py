"""Copy only completed research evidence into a named, verified local vault.
This command never moves or removes source files. Existing different artifacts stop the copy.
"""
from bench import *
import argparse
import population

def ensure_location(dest):
    dest=Path(dest).resolve()
    check(dest.name=='P34_research_20261229' and dest.parent.is_dir() and dest!=VAULT.resolve(),
          'separate local evidence directory required')
    mark=dest/'identity.json'
    if not dest.exists():dest.mkdir(exist_ok=False)
    check(mark.exists() or not any(dest.iterdir()),'unrelated location')
    save(mark,dict(p=lock.LOCK,research='distill34',index=sha((population.BASE/'index.json').read_bytes()),
                   protocol=sha((D/'protocol.md').read_bytes())))
    return dest

def copy_seal(dest,k):
    check(k.isidentifier(),'run name')
    source=D/'runs'/k
    uid,r=verified(k)
    manifest=dest/'index'/k
    for tag in ('plan','seal','records'):
        atom(manifest/(tag+'.json'),(source/(tag+'.json')).read_bytes())
    if (manifest/'copied.json').exists():
        check(read(manifest/'copied.json')==dict(n=len(r),uid=uid,records=digest(r)),'different run')
    for key,u in r.items():
        check(key==u['key'],'wrong receipt')
        original=vault_file(uid,key)
        target=dest/original.relative_to(VAULT)
        if not target.is_file():
            check(shutil.disk_usage(dest).free>700*2**20,'destination low on space')
            b=original.read_bytes()
            check(sha(b)==u['sha'],'source mismatch '+key)
            atom(target,b)
        check(sha(target.read_bytes())==u['sha'],'destination mismatch '+key)
    save(manifest/'copied.json',dict(n=len(r),uid=uid,records=digest(r)))
    print('copied and verified',k,len(r),sum(z['size'] for z in r.values()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('names',nargs='*')
    args=p.parse_args()
    dest=ensure_location(args.directory)
    for name in args.names or sorted(f.parent.name for f in (D/'runs').glob('*/seal.json')):
        copy_seal(dest,name)

if __name__=='__main__':main()

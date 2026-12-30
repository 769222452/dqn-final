"""Produce a local snapshot from a clean Git commit. No upload or simulation.

Evidence files stay in the original vault. Validate all sealed run IDs, file
lengths and checksums before writing the final inventory. Never overwrite a
different snapshot or change the source repository.
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import zipfile
from bench import D, VAULT, digest, read, sha, verified, check, save


ROOT=D.parents[3]
SCOPE='experiments/v4r/selector_p'


def git(*args):
    env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_TERMINAL_PROMPT='0')
    return subprocess.check_output(['git','-C',str(ROOT),*args],env=env)


def file_digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
    return h.hexdigest()


def oid(data):
    # Compare against the local Git blob IDs; independent SHA-256 is recorded too.
    return hashlib.sha1(b'blob '+str(len(data)).encode('ascii')+b'\0'+data).hexdigest()


def tree(commit):
    out={}
    for raw in git('ls-tree','-r','-z',commit,'--',SCOPE).split(b'\0'):
        if not raw: continue
        header,name=raw.split(b'\t',1)
        mode,typ,blob=header.decode('ascii').split(' ')
        check(typ=='blob' and mode in ('100644','100755'),'nonregular file')
        name=name.decode('utf-8')
        check(name.startswith(SCOPE+'/') and '..' not in PurePosixPath(name).parts and
              name not in out and '\\' not in name,'scope')
        out[name]=blob
    check(all(SCOPE+'/distill34/'+k in out for k in (
        'freeze/confirm.json','RESULT_ZH.md','reports/crosscheck71/confirm/receipt.json')),'required reports')
    return out


def inspect(path,manifest,commit):
    records={}
    with zipfile.ZipFile(path) as z:
        check(z.comment.decode('ascii')==commit,'wrong zip commit')
        for item in z.infolist():
            if item.is_dir():continue
            k=item.filename
            check(k in manifest and k not in records,'unexpected or duplicate path')
            data=z.read(item)
            check(oid(data)==manifest[k],'git blob mismatch '+k)
            records[k]=dict(bytes=len(data),sha256=sha(data))
    check(set(records)==set(manifest),'missing files')
    return dict(bytes=path.stat().st_size,sha256=file_digest(path),files=records)


def vault_inventory(done):
    proofs={}
    check(read(VAULT/'identity.json')['p']==sha((D.parent/'retained.json').read_bytes()),'wrong vault')
    check(read(VAULT/'identity.json')['protocol']==sha((D/'protocol.md').read_bytes()),'protocol')
    folders=[p.parent for p in (D/'runs').glob('*/seal.json')]
    if done:
        check({p.parent.name for p in (D/'runs').glob('*/plan.json')}=={p.name for p in folders},
              'unsealed run')
        check('attribution56' in {p.name for p in folders},'final panel incomplete')
    for folder in sorted(folders):
        name=folder.name
        uid,s=verified(name,True)
        idx=VAULT/'index'/name
        check(all((idx/(k+'.json')).read_bytes()==(folder/(k+'.json')).read_bytes()
              for k in ('plan','seal','records')),'index mismatch '+name)
        check(read(idx/'copied.json')==dict(n=len(s),uid=uid,records=digest(s)),'copy '+name)
        check(all((VAULT/uid[:20]/(k+'.xz')).stat().st_size==v['size'] for k,v in s.items()),
              'evidence length')
        proofs[name]=dict(uid=uid,n=len(s),bytes=sum(u['size']for u in s.values()),records=digest(s))
    check(len({r['uid'][:20]for r in proofs.values()})==len(proofs),'ID collision')
    cloud={f.name:dict(bytes=f.stat().st_size,sha256=file_digest(f))for f in sorted((VAULT/'cloud52').glob('p52_*_delivered.tar'))}
    check(len(cloud)==3,'cloud receipts')
    return dict(runs=proofs,cloud=cloud,objects=sum(r['n']for r in proofs.values()),
                bytes=sum(r['bytes']for r in proofs.values()))


def local_zip(root,commit,ids):
    """Pack only checked-out files that match Git, avoiding partial-clone network reads."""
    raw=io.BytesIO()
    root=Path(root).resolve()
    with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.comment=commit.encode('ascii')
        for name,expected in sorted(ids.items()):
            p=root/name
            check(p.resolve().is_relative_to(root) and not p.is_symlink()and p.is_file()
                  and not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts and
                  '\\' not in name,'invalid archive path')
            content=p.read_bytes()
            check(oid(content)==expected,'worktree byte mismatch '+name)
            z.writestr(name,content)
    return raw.getvalue()


def snapshot():
    commit=git('rev-parse','HEAD').decode().strip()
    check(not git('status','--porcelain=v1','--',SCOPE).strip(),'dirty tree')
    m=tree(commit)
    check(git('rev-parse','--show-object-format').strip()==b'sha1','unexpected git format')
    status=vault_inventory(True)
    check(shutil.disk_usage(VAULT).free>700*2**20+sum((ROOT/k).stat().st_size for k in m),'free space')
    check(git('rev-parse','HEAD').decode().strip()==commit,'HEAD changed')
    stem='P34_'+commit[:12]
    path=VAULT/(stem+'.zip')
    if not path.exists():
        content=local_zip(ROOT,commit,m)
        with path.open('xb') as f:
            f.write(content)
        del content
    evidence=inspect(path,m,commit)
    ref=VAULT/(stem+'.manifest.json')
    save(ref,dict(commit=commit,scope=SCOPE,archive=path.name,zip=evidence,vault=status))
    print(commit,len(m),evidence['bytes'],evidence['sha256'])
    print(status['objects'],status['bytes'],len(status['runs']),sorted(status['cloud']))
    print(path,ref,file_digest(ref))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=('audit','snapshot'))
    if a.parse_args().mode=='snapshot':
        snapshot()
    else:
        vault=vault_inventory(False)
        print(len(vault['runs']),vault['objects'],vault['bytes'],vault['cloud'])

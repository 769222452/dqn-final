"""Pack only the early-intervention evidence. No SSH configuration or unrelated figures."""
from results76 import *
import subprocess, zipfile, datetime, io, re
import recount86

BASE='1c5246c07c9ccf5032b60833b4ee9f77d47787f0'
BASE_HASH='545cfa4eeb61c6be08a5d588dd7d6e768d9df095b9013a7df0caf593057de6d4'
PARENT='p52_audit_441aa9d842ecf3.tgz'
PARENT_HASH='cd1f3ee63b06e4e12be702b4f716178e79b0c578b1ecdfe9607e4a0ceecc9f79'
def git(*args):
    return subprocess.check_output(['git',*args],cwd=D,encoding='utf8').strip()
def make(tags,testfile,final=True):
    head=git('rev-parse','HEAD')
    check(not git('status','--porcelain','--','.') if final else True,'uncommitted')
    manifest={};ids=[];n=0;runlist=[]
    stream=io.BytesIO()
    def add(name,raw):
        check(name not in manifest and '..'not in name and not name.startswith(('/','\\')),'archive filename')
        if name.endswith(('.json','.txt','.csv','.md','.py','.out','.err')):
            check(not re.search(rb'-{5}BEGIN (OPENSSH|RSA|EC|PRIVATE)|gh[pousr]_|github[_]pat_',raw),'sensitive content '+name)
        manifest[name]=sha(raw)
        info=zipfile.ZipInfo(name,(2026,12,30,0,0,0))
        z.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED)as z:
        paths=git('diff','--relative','--name-only','--diff-filter=ACM',BASE,'HEAD','--','.').splitlines()
        omit=('brief79','maps79','mapextras79','extract82','paired82','pairs84','style82','outcomes82','pack82','journal')
        for name in paths:
            if name.startswith(omit):continue
            check(re.fullmatch('[a-zA-Z0-9_./-]+',name),'path')
            if name.startswith('reports/'):
                if not name.startswith('reports/stage76/'):continue
                if not final and name=='reports/stage76/refine.json':continue
            elif not name.endswith(('.py','.md','.json.gz')):raise ValueError(name)
            add(name,(D/name).read_bytes())
        for name in ('recount86.py','bundle86.py','freeze/confirm.json'):
            if name not in manifest:add(name,(D/name).read_bytes())
        test=(STORE/testfile).read_bytes()
        check(b'Ran 'in test and test.decode('utf-8-sig').strip().endswith('OK'),'test status')
        add('tests/'+testfile,test)
        parent=(VAULT/'cloud52'/PARENT).read_bytes()
        check(sha(parent)==PARENT_HASH and sha((VAULT/'P34_1c5246c07c9c.zip').read_bytes())==BASE_HASH,'parent')
        add('platform/'+PARENT,parent)
        for tag in tags:
            spec,d=bundle(tag);key=d['key']
            ids.append(key);n+=d['n']
            for ext in ('.json','.tgz','_receipts.tar'):
                add('receipts/'+key+ext,(STORE/(key+ext)).read_bytes())
            for p in sorted(STORE.glob(key+'_*.tar')):
                if p.name.endswith('_receipts.tar'):continue
                check(re.fullmatch(re.escape(key)+r'_[a-z0-9_]+\.tar',p.name),'auxiliary')
                with tarfile.open(p)as raw:
                    check(all(m.isfile()and re.fullmatch(r'raw/[0-9a-f]{20}/[0-9]+_[a-zA-Z0-9_]+\.xz',m.name)for m in raw),'raw member')
                add('receipts/'+p.name,p.read_bytes())
            with tarfile.open(STORE/(key+'_receipts.tar'))as f:
                done=json.load(f.extractfile('result/complete.json'))
                runlist.append(dict(study=tag,job=done['job'],verified=done['total'],uid=done['uid'],
                   path=key+'/raw/'+done['uid'][:20]+'/',size=done['raw_bytes'],seconds=done['elapsed']))
        payload=dict(revision=head,parent=BASE,base_archive=BASE_HASH,path='experiments/v4r/selector_p/distill34',
            runs=ids,n=n,raw=runlist,files=manifest)
        z.writestr('manifest.json',enc(payload),compress_type=zipfile.ZIP_DEFLATED)
    raw=stream.getvalue()
    print(len(manifest),len(raw),sha(raw))
    recount86.audit(io.BytesIO(raw))
    if final:
        dst=STORE/('P76_'+head[:12]+'_evidence.zip')
        check(shutil.disk_usage(STORE).free>len(raw)+90*1024**2,'not enough free space on USB')
        atom(dst,raw)
        check(sha(dst.read_bytes())==sha(raw),'archive verification')
        atom(dst.with_suffix('.sha256'),(sha(raw)+'  '+dst.name+'\n').encode())
        print(dst)
if __name__=='__main__':
    check(sys.argv[1] in ('dry','final'),'command')
    make(sys.argv[3:],sys.argv[2],sys.argv[1]=='final')

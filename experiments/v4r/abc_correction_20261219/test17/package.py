"""Seal this experiment's code delta, logs, inputs and flight evidence, leaving production intact."""
from .stats import *

from ars17.archive import scan,verify as check_archive
import hashlib,subprocess,zipfile
import gzip

def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC).decode().strip()
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    verify()
    check((R/'实验总结.html').is_file(),'missing report')
    check(not git('status','--porcelain','--','.'),'commit review first')
    revision=git('rev-parse','HEAD')
    output=ROOT.parent/('Center17_'+JOB+'_'+RESUME+'_'+revision[:8]+'.zip')
    if output.exists():
        check_archive(output)
    else:
        f=output.with_suffix('.tmp')
        files={}
        for folder,prefix in [(ROOT,'results'),(SRC,'test17')]:
            for file in folder.rglob('*'):
                if not file.is_file()or '__pycache__' in file.parts:continue
                check(not file.is_symlink(),'symbolic link')
                files[prefix+'/'+file.relative_to(folder).as_posix()]=file
        files['frozen/ars17.json']=cloud.OUT/'policies/final.json'
        files['frozen/early17.json']=old.ROOT/'frozen.json'
        files['frozen/heads.json']=g.SRC/'heads.json'
        files['prior/confirm.json']=HIST/'protocol.json'
        members={}
        with zipfile.ZipFile(f,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as z:
            for name,p in sorted(files.items()):
                data=p.read_bytes()
                if p.suffix.lower() not in ('.png','.pdf'):
                    if name.startswith(('results/flights/','confirm/flights/')):
                        check(sha(data)==checks[name],'receipt hash')
                    else:scan(name,data)
                members[name]=sha(data)
                z.writestr(name,data,compress_type=zipfile.ZIP_STORED if p.suffix in ('.gz','.png','.pdf')else zipfile.ZIP_DEFLATED)
            z.writestr('manifest.json',json.dumps(dict(job=JOB,resume=RESUME,controller_commit=REV,commit=revision,protocol=KEY,prior_protocol=CONF,core_repo="dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd",members=members),
                sort_keys=True,ensure_ascii=False,indent=2).encode())
        check_archive(f);f.rename(output)
    c.atom(Path(str(output)+'.sha256'),(file_sha256(output)+'  '+output.name+'\n').encode())
    print(output,output.stat().st_size,file_sha256(output))
if __name__=='__main__':
    checks={f"results/flights/{m}/{r['seed']}.json.gz":r['sha256']for tag in TAGS
            for m,group in records(tag).items()for r in group}
    main()

from pathlib import Path
import os,hashlib,subprocess,tarfile,io
from ars17.archive import scan
DIR=Path(__file__).resolve().parent
O=Path(os.environ['COURSE17_ROOT']).parent
def sha(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':
    names=['__init__.py','design.py','flight.py','runner.py','checks.py','inside.sh','job.sbatch']
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=DIR)
    q={'course17/'+n:(DIR/n).read_bytes()for n in names}
    q['course17/revision.txt']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=DIR)
    q['course17.sha256']=''.join(sha(b)+'  '+k+'\n'for k,b in sorted(q.items())).encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w')as t:
        for name,b in q.items():
            scan(name,b)
            f=tarfile.TarInfo(name);f.size=len(b);f.mode=0o600;f.mtime=1760000000
            t.addfile(f,io.BytesIO(b))
    body=buf.getvalue();dest=O/('course17_'+sha(body)[:12]+'.tar')
    if not dest.exists():dest.write_bytes(body)
    assert dest.read_bytes()==body
    print(sha(body))
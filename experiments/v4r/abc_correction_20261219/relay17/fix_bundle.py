"""Build a delta against the original sealed cloud deployment."""
from pathlib import Path
import os,hashlib,subprocess,tarfile,io,json
from ars17.archive import scan
DIR=Path(__file__).resolve().parent
O=Path(os.environ['RELAY17_ROOT']).parent
def sha(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':
    assert not subprocess.check_output(['git','status','--porcelain','--','policy.py','predictor.py','warning.json','search.py','run.py','__init__.py','fix.sbatch','fix.sh','repair.py','checks.py'],cwd=DIR)
    q={'relay17/'+f.name:f.read_bytes()for f in DIR.iterdir()if f.name in ('policy.py','predictor.py','warning.json','search.py','run.py','__init__.py','fix.sbatch','fix.sh','repair.py','checks.py')}
    q['relay17/revision.txt']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=DIR)
    q['refit.sha256']=''.join(sha(b)+'  '+k+'\n'for k,b in sorted(q.items())).encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w')as t:
        for name,b in q.items():
            scan(name,b)
            f=tarfile.TarInfo(name);f.size=len(b);f.mode=0o600;f.mtime=1760000000
            t.addfile(f,io.BytesIO(b))
    body=buf.getvalue();dest=O/('refit_'+sha(body)[:12]+'.tar')
    if not dest.exists():dest.write_bytes(body)
    assert dest.read_bytes()==body
    print(sha(body))

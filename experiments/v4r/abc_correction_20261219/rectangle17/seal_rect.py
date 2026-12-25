import hashlib,sys,tarfile,subprocess,io,gzip
from pathlib import Path
P=Path(__file__).parent.resolve()
def git(*args): return subprocess.check_output(['git',*args],cwd=P)
def sha(d):return hashlib.sha256(d).hexdigest()
assert not git('status','--porcelain','--','.')
prefix=git('rev-parse','--show-prefix').decode().strip()
rev=git('rev-parse','HEAD').decode().strip()
names=('rectangle.py','test_rectangle.py','README_ZH.md','inside.sh','job.sbatch','plot_rectangle.py')
files={n:git('show',rev+':'+prefix+n) for n in names}
assert all(b'\r' not in files[k] for k in ('inside.sh','job.sbatch'))
files['revision.txt']=(rev+'\n').encode()
files['survey.sha256']=''.join(f'{sha(files[k])}  {k}\n' for k in sorted(files)).encode()
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w') as t:
 for k,v in files.items():
  i=tarfile.TarInfo(k)
  i.size=len(v)
  i.mode=0o600
  t.addfile(i,io.BytesIO(v))
b=gzip.compress(buf.getvalue(),mtime=0)
path=Path(sys.argv[1])/(rev[:12]+'.tgz')
if not path.exists():
 with path.open('xb') as f:f.write(b)
assert path.read_bytes()==b
with tarfile.open(path,'r:gz') as t:
 assert len(t.getmembers())==len(files) and all(i.isfile() and t.extractfile(i).read()==files[i.name] for i in t.getmembers())
print(rev,sha(b),len(b))

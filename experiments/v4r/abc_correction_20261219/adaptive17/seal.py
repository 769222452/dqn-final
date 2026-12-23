"""Build the deployment tarball only from Git blobs. No simulation."""
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile

from ars17.archive import scan

BASE = Path(__file__).resolve().parents[1]
INCLUDE = ['adaptive17','center17.py','app/*.py','inputs/core_history.json','inputs/center17.yaml',
           'ars17/*.py','early17/__init__.py','early17/learning.py','early17/policy.py']


def git(*args):
    return subprocess.check_output(['git', *args], cwd=BASE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seal(out):
    if git('status', '--porcelain', '--', *INCLUDE):
        raise ValueError('uncommitted deployment source')
    rev = git('rev-parse', 'HEAD').strip()
    prefix = git('rev-parse', '--show-prefix').decode().strip()
    items = {n:rev+b'\n' for n in ('revision.txt', 'DRIVER_COMMIT')}
    for f in git('ls-files', '-z', '--', *INCLUDE).decode().split('\0'):
        if not f:
            continue
        path = BASE/f
        if f in items or path.is_symlink() or not path.is_file() or '..' in Path(f).parts:
            raise ValueError(f)
        data=git('show',rev.decode()+':'+prefix+f)
        scan(f,data)
        if f.endswith(('.sh','.sbatch')) and b'\r' in data:
            raise ValueError('shell files must use LF')
        items[f]=data
    for name in ('adaptive17/job.sbatch','adaptive17/inside.sh','adaptive17/baselines/v15.json',
                 'adaptive17/baselines/final.json','inputs/core_history.json','app/center_actors.py',
                 'ars17/search.py','early17/policy.py'):
        if name not in items:
            raise ValueError(name)
    items['adaptive.sha256']=''.join(f'{sha(data)}  {n}\n' for n,data in sorted(items.items())).encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tf:
        for name,data in sorted(items.items()):
            info=tarfile.TarInfo(name)
            info.size=len(data)
            info.mode=0o600
            tf.addfile(info,io.BytesIO(data))
    raw=gzip.compress(buf.getvalue(),mtime=0)
    path=out/('adaptive17_'+rev.decode()[:12]+'.tgz')
    out.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError('existing deployment differs')
    with tarfile.open(path,'r:gz') as tf:
        if len(tf.getmembers())!=len(items) or any(
                not i.isfile() or tf.extractfile(i).read()!=items[i.name] for i in tf.getmembers()):
            raise ValueError('deployment readback differs')
    print(path.name,sha(raw),len(items),len(raw))


if __name__=='__main__':
    seal(Path(sys.argv[1]).resolve())

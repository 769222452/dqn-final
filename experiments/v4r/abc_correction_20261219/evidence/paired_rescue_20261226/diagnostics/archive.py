"""Package only the isolated diagnostic flights, not caches or training workspaces."""
import re,hashlib,os,json,gzip,zipfile
from pathlib import Path
root=Path(os.environ['ADAPTIVE17_ROOT'])
dest=Path('evidence/paired_rescue_20261226')
scope={}
for path in root.rglob('*'):
    if path.is_file() and path.suffix in ('.gz','.json'):
        scope[path.relative_to(root).as_posix()]=path
assert len([k for k in scope if k.startswith('raw/')])==206
def sha(v):return hashlib.sha256(v).hexdigest()
manifest={}
with zipfile.ZipFile(dest/'flights.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for k,f in sorted(scope.items()):
        v=f.read_bytes()
        data=gzip.decompress(v) if k.endswith('.gz') else v
        assert not re.search(br'BEGIN [A-Z ]*PRIVATE KEY|gh[psoaru]_[A-Za-z0-9_]{28,}|github_pat_[A-Za-z0-9_]{35,}|https://[^/ ]+:[^/ ]+@github.com|BSCC_SSH_PASSWORD|[a-zA-Z]:[\\/]+Users',data),k
        json.loads(data)
        z.writestr(k,v)
        manifest[k]=sha(v)
with zipfile.ZipFile(dest/'flights.zip') as z:
    assert z.testzip() is None and {k:sha(z.read(k)) for k in z.namelist()}==manifest
(dest/'archive_sha256.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
print(len(manifest),(dest/'flights.zip').stat().st_size,sha((dest/'flights.zip').read_bytes()))

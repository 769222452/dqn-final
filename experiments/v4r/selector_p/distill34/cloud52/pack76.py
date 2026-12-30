"""Ship only allowlisted overlay files, keeping the pinned parent archive unchanged."""
from design52 import *
import tarfile,re,subprocess
import pulse76
PARENT='p52_audit_441aa9d842ecf3.tgz'
SOURCE='cd1f3ee63b06e4e12be702b4f716178e79b0c578b1ecdfe9607e4a0ceecc9f79'
ROOT=D/'reports/stage76'
def pack(tag,work,cache,more=()):
    check(re.fullmatch('[a-z][a-z0-9_]+',tag),'bad stage')
    z=read(ROOT/(tag+'.json'))
    check(z['name']==tag and z['parent']==pulse76.FROZEN,'wrong stage')
    src=cache/PARENT
    check(sha(src.read_bytes())==SOURCE,'archive drift')
    with tarfile.open(src,'r:gz') as arc:
        base={q.name:arc.extractfile(q).read()for q in arc.getmembers()}
    check(sha(base.pop('bundle.sha256'))=='441aa9d842ecf34b32d0fef851a539166b218e885ea293e3330c78b7bdbe706c','parent manifest')
    pulse76.verify_parent(json.loads(base['distill34/freeze/confirm.json']))
    for k,b in base.items():
        if k.startswith('distill34/'):
            check((B/k).read_bytes()==b,'platform copy drift '+k)
    inside=base['inside.sh'].replace(b'cloud52/run52.py',b'cloud52/run76.py')
    sb=base['run52.sbatch'].replace(b'run52.sbatch',b'run76.sbatch').replace(b'p52_audit',b'p76_'+tag.encode())
    sb=sb.replace(b'04:00:00',b'01:00:00' if len(z['tasks'])*len(z['arms'])<4000 else b'03:00:00')
    check(b'run76.py'in inside and b'--cpus-per-task=48' in sb and b'run76.sbatch'in sb,'T6 entrypoint')
    check(('recipes' in z)==('cloud52/run78.py' in more),'incorrect experiment runner')
    if 'recipes' in z:
        inside=inside.replace(b'cloud52/run76.py',b'cloud52/run78.py')
        check(b'cloud52/run78.py'in inside,'deployment entrypoint')
    files={'inside.sh':inside,'run76.sbatch':sb,'study76.json':enc(z)}
    for name in ['pulse76.py','cloud52/run76.py','safety63.py',*more]:
        check(re.fullmatch(r'[\w/-]+\.(py|json|npz|gz)',name) and not name.startswith('/') and
              'distill34/'+name not in base,'unapproved overlay source')
        files['distill34/'+name]=(D/name).read_bytes()
    for k,b in files.items():
        check(not any(x in b for x in (b'PRIVATE KEY',b'BSCC_SSH',b'paracloud.com')),'unexpected file')
    base.update(files)
    files['bundle.sha256']=''.join(sha(base[k])+'  '+k+'\n' for k in sorted(base)).encode()
    bundle=sha(files['bundle.sha256'])
    key='p76_'+tag+'_'+bundle[:12]
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w')as tar:
        for k,b in sorted(files.items()):
            e=tarfile.TarInfo(k); e.mode=0o600; e.size=len(b)
            tar.addfile(e,io.BytesIO(b))
    blob=gzip.compress(buf.getvalue(),mtime=0)
    atom(work/(key+'.tgz'),blob)
    receipt=dict(key=key,bundle=bundle,source=SOURCE,tar=sha(blob),study=digest(z),name=tag,
                 n=len(z['tasks'])*len(z['arms']),bytes=len(blob),extra=list(more))
    save(work/(key+'.json'),receipt)
    print(json.dumps(receipt))
if __name__=='__main__':pack(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4:])

"""Create an allowlisted, deterministic package for a separate T6 job."""
from design52 import *
import ast,tarfile
C=Path(__file__).resolve().parent
def scripts(cache,stage):
    inside=(cache/'inside.sh').read_bytes()
    slurm=(cache/'compare.sbatch').read_bytes()
    check(sha(inside)=='3984ee348595715171731ced5dc7dead02eb8f09a320350889512d49bd57094d'
      and sha(slurm)=='a1d84ab8d4ea7e66b66fee52c762496e7d4f317923b39066a1857b228b772992','templates')
    inside=inside.decode().replace('test "$1" = run\n','')
    inside=inside.replace('"$PY" -B "$X/compare.py"', '''export P34_DATA="$X/raw" ADAPTIVE17_KERNEL_DIR="$X/kernels" ADAPTIVE17_AERO=native
"$PY" -B "$X/fast_aero.py" "$X/kernels"
"$PY" -B "$X/distill34/cloud52/run52.py" "$1"''')
    slurm=slurm.decode().replace('compare.sbatch','run52.sbatch').replace('sel32_17_m48','p52_'+stage).replace('SEL32','P52')
    slurm=slurm.replace('00:45:00','00:15:00' if stage=='bridge' else '04:00:00')
    check('run52.py' in inside and 'compare.py' not in inside and '--cpus-per-task=48' in slurm,'entry')
    return {'inside.sh':inside.encode(),'run52.sbatch':slurm.encode()}

def pack(stage,cache,fast):
    files=scripts(cache,stage)
    if stage=='pilot':
        import panel54,pilot54
        spec=panel54.registry()
        check(spec==read(panel54.HOME/'design.json'),'panel not registered')
        gate=panel54.conditions()
        check(gate['ok'] and gate==read(panel54.HOME/'permission.json'),'did not qualify')
        group=list(pilot54.read_models(spec).values())
        b=group[0]
        total=len(spec['roles'])*len(spec['tasks'])
        files['inside.sh']=files['inside.sh'].replace(b'cloud52/run52.py',b'cloud52/pilot54.py')
        files['run52.sbatch']=files['run52.sbatch'].replace(b'04:00:00',b'02:00:00')
    else:
        spec=manifest(stage)
        b=check_spec(spec)
        group=[b]
        total=sum(3*len(t) for t in spec['panels'].values())
    files['spec52.json']=enc(spec)
    for name in list(lock.verify_profile()['files'])+['retained.py','retained.json']:
        files[name]=(B/name).read_bytes()
    for name in ['fast_aero.py','fast_aero_kernel.c']:
        files[name]=(fast/name).read_bytes()
    check(sha(files['fast_aero_kernel.c'])==b['binding']['backend']['build']['source_sha256'],'kernel')
    def include(p):
        k=p.relative_to(B).as_posix()
        if k in files:return
        files[k]=p.read_bytes()
        if p.suffix=='.py':
            for t in ast.walk(ast.parse(files[k])):
                for name in ([q.name for q in t.names] if isinstance(t,ast.Import) else
                             [t.module] if isinstance(t,ast.ImportFrom) and t.module else []):
                    alt=D/(name.split('.')[0]+'.py')
                    if alt.exists():include(alt)
    for model in group:
        for mod in model['modules']:include(D/(mod+'.py'))
        include(D/'freeze'/(model['name']+'.json'))
    for name in ('run52.py','design52.py'):include(C/name)
    for name in ['protocol.md','cohorts/index.json','freeze/'+b['name']+'.json']:include(D/name)
    if stage=='pilot':
        include(C/'pilot54.py')
        for name in ('PILOT54_ZH.md','supplement54/design.json','supplement54/permission.json'):include(D/name)
    else:
        for g in spec['panels']:include(D/'cohorts'/(('development' if g=='bridge52'else g)+'.json'))
    for name,content in files.items():
        check(not any(x in content for x in (b'PRIVATE KEY',b'BSCC_SSH',b'paracloud.com')) and not
             any(x in name for x in ('..',' ',':','\\')) and not name.startswith('/'),'unexpected payload '+name)
    files['bundle.sha256']=''.join(sha(files[k])+'  '+k+'\n' for k in sorted(files)).encode()
    bundle=sha(files['bundle.sha256'])
    key='p52_'+stage+'_'+bundle[:14]
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w')as tar:
        for k,r in sorted(files.items()):
            entry=tarfile.TarInfo(k)
            entry.size=len(r)
            entry.mode=0o600
            tar.addfile(entry,io.BytesIO(r))
    payload=gzip.compress(buf.getvalue(),mtime=0)
    atom(cache/(key+'.tgz'),payload)
    u=dict(key=key,bundle=bundle,tar=sha(payload),files=len(files),size=len(payload),stage=stage,
           total=total,model=digest(b)if stage!='pilot'else digest(spec['models']))
    save(cache/(key+'.json'),u)
    print(json.dumps(u))
if __name__=='__main__':pack(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

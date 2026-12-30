"""One complete zero-start flight per key. Reuse the verified, isolated T6 machine of P52.
The research job cannot change the original code, models, records, or output directory.
"""
from run52 import *
import pulse76,safety63
DEST=B/'result'
def exp():
    z=read(B/'study76.json')
    check(z['version']=='P76-1' and z['parent']==pulse76.FROZEN,'invalid manifest')
    ids=[x['seed'] for x in z['tasks']]
    check(all(normalized(x)==x for x in z['tasks']) and len(ids)==len(set(ids))>0,'case integrity')
    check(len(set(z['arms']))==len(z['arms'])>0 and all(a.replace('_','').isalnum()for a in z['arms']),'arm integrity')
    return z
@lru_cache(None)
def actor76(arm):
    _,b,j=inputs()
    m=pulse76.verify_parent(b)
    return pulse76.option(j,m,arm)
def lineage():
    return dict(study=digest(exp()),bundle=sha((B/'bundle.sha256').read_bytes()),platform=digest(identity()))
def calc76(uid,x,arm,trace):
    start=time.monotonic()
    check(not (B/'STOP').exists() and not (DEST/'STOP').exists(),'stopped')
    if arm in ('I','T'):
        def run():return ref(x,arm)
        def test(u):ref(x,arm,u)
    else:
        actor=actor76(arm)
        def run():return student34.fly(x,actor)
        def test(u):
            check(u['restart_s']==0,'no restart')
            student34.validate(x,actor,u)
    key=x['seed']+'_'+arm
    capture=[]
    def compute():
        u=run()
        capture.append(u)
        return u
    def cached(u):
        test(u)
        capture.append(u)
    r=record(uid,key,x,arm,compute,cached,extra=pulse76.FROZEN)
    u,=capture
    s=safety63.evidence(u)
    data=u['data']
    out=dict(r,**s)
    out.update(sim_s=data['row']['wall_s'],extra_s=u.get('actor_extra_s',0.),
         task=x['task'],sequence=digest([data[k]for k in ('plans','requests','execution','steps')]),
         actions=digest(data['plans']),plant=digest(data['steps']),
         effort_s=time.monotonic()-start,worker=os.getpid(),stamp=time.time())
    if arm in trace:
        out['obs']=[[q['obs'],q['action'],q['base']]for q in u['decisions']]
        out['events']=u.get('events34',[])
    return out

def study():
    z=exp()
    for arm in z['arms']:
        if arm not in ('I','T'):actor76(arm)
    meta=identity();stamp=lineage();uid=digest(stamp)
    VAULT.mkdir(parents=True,exist_ok=True)
    check_space()
    total=len(z['arms'])*len(z['tasks'])
    if sys.argv[1]=='check':
        print('P76_PREFLIGHT',z['name'],total,uid,stamp['platform'])
        return
    check(sys.argv[1]=='run' and os.environ['SLURM_CPUS_PER_TASK']=='48','allocation')
    check(all(os.environ.get(k)=='1'for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'nested threads')
    cpu=sorted(os.sched_getaffinity(0))
    check(len(cpu)>=48,'affinity')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    save(DEST/'linux.json',meta);save(DEST/'identity.json',stamp)
    save(DEST/('machine_'+job+'.json'),dict(time=time.time(),cpus=cpu,job=job,host=platform.node()))
    path=DEST/('log_'+job+'.jsonl')
    pairs=[(x,a) for x in z['tasks']for a in z['arms']]
    todo=iter(pairs);pending={};done={};workers=Counter()
    print('P76_START',z['name'],total,job,len(cpu),uid,flush=True)
    with ProcessPoolExecutor(48,mp_context=get_context('spawn'),initializer=setup,initargs=(stamp['platform'],)) as pool,path.open('xb')as log:
        def add():
            q=next(todo,None)
            if q is not None:
                x,a=q
                key=x['seed']+'_'+a
                pending[pool.submit(calc76,uid,x,a,z.get('trace',[]))]=key
        for _ in range(96):add()
        try:
            while pending:
                fs,_=wait(pending,return_when=FIRST_COMPLETED)
                for f in fs:
                    r=f.result();key=pending.pop(f)
                    check(r['key']==key and key not in done,'duplicate or mismatched')
                    workers[r['worker']]+=1
                    log.write(enc(r)+b'\n');log.flush()
                    done[key]=r
                    if len(done)==1 or len(done)%96==0 or len(done)==total:
                        print('P76_DONE',len(done),total,round(time.monotonic()-tic,1),len(workers),flush=True)
                    add()
        except BaseException:
            for f in pending:f.cancel()
            raise
    check(len(done)==total and set(done)=={x['seed']+'_'+a for x,a in pairs},'incomplete')
    for k,r in done.items():
        check(sha(vault_file(uid,k).read_bytes())==r['sha'],'raw receipt mismatch')
    buf=gzip.compress(enc(done),compresslevel=3,mtime=0)
    atom(DEST/'records.json.gz',buf)
    save(DEST/'complete.json',dict(stamp=stamp,job=job,uid=uid,total=total,elapsed=time.monotonic()-tic,
        records=digest(done),workers=workers,raw_bytes=sum(r['size']for r in done.values()),
        gz=sha(buf),log=sha(path.read_bytes())))
    print('P76_SEALED',total,round(time.monotonic()-tic,1),len(workers),sha(buf),flush=True)
if __name__=='__main__':study()

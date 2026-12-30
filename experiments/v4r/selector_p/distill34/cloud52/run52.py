"""Run only in an isolated T6 package. A single dynamic queue for the three arms."""
from design52 import *
import anchor, bench, student34, importlib, scipy

@lru_cache(1)
def inputs():
    spec=read(B/'spec52.json')
    b=check_spec(spec)
    mod=importlib.import_module(b['entry'])
    check(Path(mod.__file__).resolve()==D/(b['entry']+'.py'),'wrong actor module')
    return spec,b,mod.actor(b['policy'])

def identity():
    import base30 as v, fast_aero as eng
    spec,b,_=inputs()
    ref=v.identity()
    z=spec['training_binding']
    native=eng.identity()
    check(native['mode']=='native' and native['build']['system']=='Linux'
          and native['build']['source_sha256']==z['backend']['build']['source_sha256']
          and native['build']['abi']==z['backend']['build']['abi'],'aerodynamics')
    check([ref['binding'][key] for key in ('physics','cfg','driver','teacher','actor','opening')]==
          [z[key] for key in ('physical','cfg','driver','teacher','model','open')],'plant drift')
    return dict(backend=native,driver=ref,platform='Linux',python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,threads=1,workers=48,
                data_binding='training provenance only; simulation uses this Linux identity')

@lru_cache(1)
def native_runtime():
    import base30 as v, fast_aero as eng, selector32 as m
    native=eng.identity()
    v.boot()
    sim=v.f.ca.runtime()
    a=eng.install(sim,morph=True,expected=native)
    check(a is not None and v.f.MORPH and v.f.PAIRED and len(sim.db.candidates)==2091,'flight profile')
    check(v.c.CFG['actions']['morph_levels']==lock.verify_profile()['levels'],'level rule')
    return v,m,a,native

def setup(identity_sha):
    check(digest(identity())==identity_sha,'worker identity')
    bench.runtime=student34.runtime=native_runtime
    native_runtime()

def one(name,uid,x,role):
    t=time.monotonic()
    check(not (B/'STOP').exists() and not (B/'result/STOP').exists(),'stop')
    if role in ('T','I'):
        rec=anchor.baseline(uid,x,role)
    else:
        check(role=='J','unexpected branch')
        spec,b,policy=inputs()
        def run():
            u=student34.fly(x,policy)
            u['frozen_id']=spec['frozen_id']
            return u
        def verify(u):
            check(u['frozen_id']==spec['frozen_id'] and u['restart_s']==0,'candidate')
            student34.validate(x,policy,u)
        rec=record(uid,x['seed']+'_J',x,'J',run,verify,extra=spec['frozen_id'])
    return name,rec,os.getpid(),time.monotonic()-t

def run():
    s,b,_=inputs()
    meta=identity()
    VAULT.mkdir(exist_ok=True,parents=True)
    check_space()
    batch=batches(s,b,meta)
    if sys.argv[1]=='check':
        # Package, imports and compiled kernel only. No flights on the login node.
        print('PREFLIGHT',s['stage'],sum(1 for _ in order(batch)),digest(meta),meta['backend']['build']['sha256'])
        return
    check(sys.argv[1]=='run' and os.environ['SLURM_CPUS_PER_TASK']=='48','allocation')
    check(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'nested threads')
    n=48
    cpus=sorted(os.sched_getaffinity(0))
    check(len(cpus)>=n,'affinity')
    job=os.environ['SLURM_JOB_ID']
    dest=B/'result'
    start=time.monotonic()
    logs=dest/('work_'+job+'.jsonl')
    save(dest/'linux.json',meta)
    save(dest/('machine_'+job+'.json'),dict(job=job,start=time.time(),hostname=platform.node(),cpus=cpus,workers=n))
    m={k:lockset(k,p) for k,p in batch.items()}
    results={k:{} for k in m}
    counter=Counter()
    todo=list(order(batch))
    count=0
    print('START52',s['stage'],job, len(todo),len(cpus),digest(meta),flush=True)
    # Keep all three members in one Slurm allocation. No inference sees an
    # anchor result. Every new seed starts from t=0 using the exact same case.
    tasks=iter(todo)
    with ProcessPoolExecutor(n,mp_context=get_context('spawn'),initializer=setup,initargs=(digest(meta),)) as pool, logs.open('xb') as log:
        pending={}
        def submit():
            q=next(tasks,None)
            if q is not None:
                group,x,tag=q
                fut=pool.submit(one,group,m[group][1],x,tag)
                pending[fut]=(group,x['seed']+'_'+tag)
        for _ in range(2*n):submit()
        try:
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for fut in done:
                    k,r,pid,wall=fut.result()
                    key=r['key']
                    check(pending.pop(fut)==(k,key) and key not in results[k],'unexpected reply')
                    results[k][key]=r
                    counter[pid]+=1
                    count+=1
                    receipt=dict(group=k,n=count,stamp=time.time(),worker=pid,elapsed=wall,**r)
                    log.write(enc(receipt)+b'\n')
                    log.flush()
                    if count==1 or count%96==0 or count==len(todo):
                        print('DONE52',count,len(todo),round(time.monotonic()-start,2),len(counter),flush=True)
                    submit()
        except BaseException:
            for f in pending:f.cancel()
            raise
    check(count==len(todo),'missing records')
    seals={}
    for k,(folder,uid) in m.items():
        rows=results[k]
        expected={x['seed']+'_'+r for x in batch[k]['tasks'] for r in batch[k].get('roles',['J'])}
        check(set(rows)==expected,'incomplete panel')
        seal=dict(uid=uid,n=len(rows),records=digest(rows))
        save(folder/'records.json',rows)
        save(folder/'seal.json',seal)
        verified(k,True)
        seals[k]=seal
    save(dest/'complete.json',dict(job=job,spec=digest(s),platform=digest(meta),seals=seals,
            workers=counter,total=count,elapsed_s=time.monotonic()-start,log=sha(logs.read_bytes())))
    print('SEALED52',count,round(time.monotonic()-start,2),len(counter),flush=True)

if __name__=='__main__':run()

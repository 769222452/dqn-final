"""Additional controlled pilot. Never load the principal confirmation outcomes."""
from design52 import *
import importlib,anchor,bench,student34,run52,scipy,panel54

ROLES=['I','T','physical','hold460','late768','soft912']
def read_models(reg):
    check(reg['roles']==ROLES and reg['tasks']==panel54.generate() and
          reg['registration']==sha((D/'PILOT54_ZH.md').read_bytes()) and
          reg['code']==sha((D/'panel54.py').read_bytes()),'supplement design')
    models={n:read(D/'freeze'/(n+'.json'))for n in ROLES[2:]}
    p=lock.verify_profile()
    check(set(reg['models'])==set(models),'set of actors')
    z=models['physical']['binding']
    check([z[k]for k in ('model','open','p','cfg','rule','physical','driver','teacher')]==
          [p['model'],p['opening'],lock.LOCK,p['cfg'],'P',p['physics'],p['driver'],reg['teacher_policy']],'baseline')
    check(z['files']['bench.py']==sha((D/'bench.py').read_bytes()) and
          z['files']['retained.py']==sha((B/'retained.py').read_bytes()),'common modules')
    for n,b in models.items():
        check(digest(b)==reg['models'][n] and n==b['name'] and ev.codebook(b['modules'])==b['modules']
              and b['entry'] in b['modules'] and b['binding']==z and b['policy_sha']==digest(b['policy'])
              and b['cohorts']==sha((population.BASE/'index.json').read_bytes())
              and b['protocol']==sha((D/'protocol.md').read_bytes()),'controller identity')
    check(models['late768']['policy']==dict(priority=models['physical']['policy'],
            extra=models['hold460']['policy']['controller'],start=16),'nested controller')
    check(models['soft912']['policy']==dict(priority=models['physical']['policy'],tick=19,arm='soft'),'timing reference')
    return models

@lru_cache(1)
def actors():
    reg=read(D/'supplement54/design.json')
    permission=read(D/'supplement54/permission.json')
    check(permission['ok'] and permission['training_net']>0 and permission['fresh_net']>=0 and
          not permission['harmed'] and not permission['new_losses_on_original'],'budget gate')
    models=read_models(reg)
    acts={}
    for n,b in models.items():
        module=importlib.import_module(b['entry'])
        check(Path(module.__file__).resolve()==D/(b['entry']+'.py'),'entry path')
        acts[n]=module.actor(b['policy'])
    return reg,permission,models,acts

def platform_id():
    import fast_aero as eng,base30 as v
    reg,_,models,_=actors()
    b=models['physical']['binding']
    native=eng.identity()
    ref=v.identity()
    z=ref['binding']
    check(native['mode']=='native' and native['build']['system']=='Linux' and
          native['build']['source_sha256']==b['backend']['build']['source_sha256'] and
          native['build']['abi']==b['backend']['build']['abi'],'native')
    check([z[k] for k in ('physics','cfg','driver','teacher','actor','opening')]==
          [b[k] for k in ('physical','cfg','driver','teacher','model','open')],'driver')
    return dict(backend=native,driver=ref,platform='Linux',python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,threads=1,workers=48)

def setup(expected):
    check(digest(platform_id())==expected,'worker platform')
    bench.runtime=student34.runtime=run52.native_runtime
    run52.native_runtime()

def fly(uid,x,name):
    start=time.monotonic()
    check(not (B/'STOP').exists() and not (B/'result/STOP').exists(),'stopped')
    if name in ('T','I'):
        result=anchor.baseline(uid,x,name)
    else:
        reg,_,_,pol=actors()
        actor=pol[name]
        frozen=reg['models'][name]
        def create():
            u=student34.fly(x,actor)
            u['frozen_id']=frozen
            return u
        def verify(u):
            check(u['frozen_id']==frozen and u['restart_s']==0,'invalid rollout')
            student34.validate(x,actor,u)
        result=record(uid,x['seed']+'_'+name,x,name,create,verify,extra=frozen)
    return result,os.getpid(),time.monotonic()-start

def main():
    reg,permit,_,_=actors()
    meta=platform_id()
    check(len(reg['tasks'])==544,'denominator')
    target=len(reg['tasks'])*len(ROLES)
    if sys.argv[1]=='check':
        print('PREFLIGHT pilot',target,digest(meta),meta['backend']['build']['sha256'])
        return
    check(sys.argv[1]=='run' and os.environ['SLURM_CPUS_PER_TASK']=='48' and len(os.sched_getaffinity(0))>=48,'allocation')
    check(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'thread count')
    VAULT.mkdir(parents=True,exist_ok=True)
    check_space()
    dest=B/'result';job=os.environ['SLURM_JOB_ID']
    begin=time.monotonic()
    name='extension54'
    root,uid=lockset(name,dict(registry=digest(reg),gating=digest(permit),platform=meta,roles=ROLES))
    save(dest/'linux.json',meta)
    save(dest/('machine_'+job+'.json'),dict(job=job,start=time.time(),hostname=platform.node(),cpus=sorted(os.sched_getaffinity(0)),workers=48))
    # Rotate execution order without changing membership; no selected-prefix shortcuts.
    it=iter((q,ROLES[(i+j)%len(ROLES)])for i,q in enumerate(reg['tasks'])for j in range(len(ROLES)))
    log=dest/('work_'+job+'.jsonl')
    print('START52 pilot',job,target,digest(meta),flush=True)
    replies={};counts=Counter()
    with ProcessPoolExecutor(48,mp_context=get_context('spawn'),initializer=setup,initargs=(digest(meta),)) as pool, log.open('xb') as f:
        pending={}
        def submit():
            task=next(it,None)
            if task is not None:
                x,arm=task
                pending[pool.submit(fly,uid,x,arm)]=x['seed']+'_'+arm
        for i in range(96):submit()
        try:
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for fut in done:
                    result,pid,wall=fut.result()
                    k=pending.pop(fut)
                    check(result['key']==k and k not in replies,'duplicate')
                    replies[k]=result
                    counts[pid]+=1
                    n=len(replies)
                    f.write(enc(dict(n=n,stamp=time.time(),worker=pid,elapsed=wall,**result))+b'\n')
                    f.flush()
                    if n==1 or n%96==0 or n==target:
                        print('DONE52',n,target,round(time.monotonic()-begin,2),len(counts),flush=True)
                    submit()
        except BaseException:
            for fut in pending:fut.cancel()
            raise
    check(set(replies)=={q['seed']+'_'+r for q in reg['tasks'] for r in ROLES},'incomplete')
    save(root/'records.json',replies)
    seal=dict(uid=uid,n=target,records=digest(replies))
    save(root/'seal.json',seal)
    verified(name,True)
    save(dest/'complete.json',dict(job=job,spec=digest(reg),platform=digest(meta),seals={name:seal},
         workers=counts,total=target,elapsed_s=time.monotonic()-begin,log=sha(log.read_bytes())))
    print('SEALED52',target,round(time.monotonic()-begin,2),len(counts),flush=True)

if __name__=='__main__':main()

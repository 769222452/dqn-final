"""Frozen paired evaluation on a separate Linux allocation. No new optimization on these panels."""
import os, sys, time, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import center17 as c
from . import verify_pairs as audit
from .engine import save,load,check,digest,ca,pc,PARENT,file_sha256,PANELS,CASES,ids
D=c.BASE
INPUT=D/'sealed'
OUT=Path(os.environ['ARS17_ROOT'])
N=96
ACTIVE={}
def prepare():
    cohorts,cfg=audit.setup(INPUT)
    check(cohorts==PANELS and c.CFG==cfg,'scenario or config mismatch')
    src=load(INPUT/'protocol.json')
    for f,h in src['code'].items():
        check(file_sha256(D/f.replace('\\','/'))==h,'source differs '+f)
    check(file_sha256(D/'ars17/search.py')==load(INPUT/'search_design.json')['script'],'search protocol drift')
    check(digest(load(INPUT/'search_design.json'))==audit.SEARCH,'identity')
    p=load(INPUT/'policies/v15.json')
    pc.verify_policy(p,cfg=cfg)
    check(p['sha256']==PARENT and p['drag_model']['sha256']==c.teacher_model()['sha256'],'parent model drift')
    ca.runtime()
    m=c.identity(cohorts,N,False)
    check(m['physics']['sha256']==src['archived_physics'],'cloud physics differs from gen15')
    return dict(schema='ars17-cloud-eval/1',identity=m,training_protocol=audit.SEAL,search=audit.SEARCH,
                evaluation=file_sha256(INPUT/'eval_design.json'),workers=N,os=platform.system(),
                scheduler='one spawn pool, fit 243, hold 80, dev 240',
                checkpoint='round04',test_used=False)
def models():
    final=load(INPUT/'policies/final.json')
    frozen=load(INPUT/'frozen.json')
    parent,_=audit.model_check(final,load(INPUT/'search_design.json'),frozen)
    check(parent==load(INPUT/'policies/v15.json'),'parent differs')
    for p in (parent,final):pc.verify_policy(p,cfg=c.CFG)
    return {'final':final,'reload':final,'v15':parent}

def init(ident):
    ACTIVE.update(ident=ident,models=models())
    ca.runtime()

def flight(item):
    role,k=item;case=CASES[k];p=ACTIVE['models'][role]
    f=OUT/'flights'/role/(str(k)+'.json.gz')
    check(not f.exists() and not (OUT/'STOP').exists(),'unexpected record or stop')
    c.clear()
    d=ca.fly(case,c.NET,p,True)
    r=ca.validate_record(d,case,c.NET,p['sha256'],True)
    c.validate_outcome(r,cfg=c.CFG)
    check(not d['labels'] and r['level']=='L2' and r['seed']==k,'mode')
    for name in ('oracle_attempts','oracle_accepted'):
        check(r['evidence_stats'][name]==0,'oracle event')
    check(not any(r['evidence_stats']['oracle_solver_calls'].values()),'solver used')
    z=dict(protocol=ACTIVE['ident'],case=case,model=p['sha256'],role=role,data=d,digest=digest(d))
    save(f,z)
    check(load(f)==z,'incomplete receipt')
    return role,k,r['hit'],r['G'],r['failure_category'],r['wall_s'],os.getpid(),file_sha256(f)
def evaluate():
    check(int(os.environ['SLURM_CPUS_PER_TASK'])==N and len(os.sched_getaffinity(0))>=N,'CPU grant')
    runtime=prepare()
    check(digest(load(D/'preflight.json'))==digest(runtime),'runtime drift')
    pol=models()
    allocation=dict(runtime=runtime,slurm=os.environ['SLURM_JOB_ID'],allowed=sorted(os.sched_getaffinity(0)),
                    policies={k:p['sha256']for k,p in pol.items()},freeze=digest(load(INPUT/'frozen.json')))
    check(not OUT.exists(),'output already exists')
    save(OUT/'platform.json',allocation)
    key=digest(allocation)
    perf=time.perf_counter()
    workers=set();record=[]
    with ProcessPoolExecutor(max_workers=N,initializer=init,initargs=(key,),mp_context=get_context('spawn'))as pool:
        for s in ('fit','hold','dev'):
            jobs=[(role,k)for k in ids(s)for role in ('v15','final')]
            if s=='fit':jobs.extend(('reload',k)for k in ids('fit')[:3])
            fs=[pool.submit(flight,j)for j in jobs]
            try:
                panel=[]
                for f in as_completed(fs):
                    r=f.result()
                    workers.add(r[-2])
                    panel.append(r);record.append(r)
                    print(len(record),563,s,r[:7],round(time.perf_counter()-perf,1),flush=True)
                    check(not (OUT/'STOP').exists(),'stopped')
            except BaseException:
                for f in fs:f.cancel()
                raise
            check(sorted((r[0],r[1])for r in panel)==sorted(jobs),'panel missing')
            save(OUT/(s+'_receipt.json'),dict(protocol=key,rows=panel,elapsed=time.perf_counter()-perf))
            print('PANEL',s,'workers',len(workers),flush=True)
    check(len(record)==563,'incomplete')
    save(OUT/'done.json',dict(protocol=key,n=len(record),workers=len(workers),elapsed=time.perf_counter()-perf,
                               results=digest(record)))
    print('COMPLETE',len(record),len(workers),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='preflight':
        m=prepare()
        save(D/'preflight.json',m)
        print('READY',digest(m),m['identity']['physics']['sha256'])
    elif sys.argv[1]=='check':
        pol=models()
        print('CHECKPOINT',pol['final']['sha256'])
    elif sys.argv[1]=='run':evaluate()
    else:raise ValueError('unknown mode')

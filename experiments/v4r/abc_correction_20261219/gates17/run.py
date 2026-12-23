"""One immutable panel experiment, without policy adoption or use of the formal test set."""
import sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from .policy import *
from math import fsum

MAIN=['all','long','seven','dense','guard']
SINGLE=['w2','w4','w6','w8','w10']
HIGH=['high'+a+str(i) for a in ['old','new'] for i in [6,8,10]]
PROBES=['half','physical']
SPEC=dict(schema='gates17/v1',seed=17,regularization=.25,
    actuator='normalize the adjusted equal-lift scores on the feasible set. retain LEVEL_KEEP for nonzero requests.',
    always='zero',control='legacy',main=MAIN,single=SINGLE,pulse=HIGH,lift=PROBES,
    rare='first plan channel 3 fixed in both arms for 48s, then standard ARS feedback with actual memory. Train only, every fifth case.',
    clock=[SEVEN,DENSE],score='max normalized terminal absolute errors; on beyond 1 if preferred, off below .7 or lower off risk by >.15, otherwise hold',
    lift_guard='half blend when original frozen t0 range error estimate >5 km, then refresh the onboard prediction',
    tie='longest among identical per-neighbor gain vectors at the original decision',
    calibration=digest(model()),fresh=dict(targets=60,n=120,sampling_seed=2026122317,field_start=45427000),
    exclusions='Only single-tier pairs with no request for that tier are exact copies of zero by construction. Mark separately.',
    test=False,selector_training=False,primary='fresh; empirical paired hit delta and original G, interrupted cases count; compare switches',
    diagnostics='fit and reused dev, same controller on full L2 chain. No retuning.')
def schedule():
    return {k:ids(k) for k in PANELS}
def plan(tag,base=None):
    if tag=='anchors':return {m:list(CASES)for m in ['zero','legacy']}
    name=tag
    ks=ids(name)
    d={m:ks for m in MAIN}
    for m in SINGLE:
        level=int(m[1:])//2
        d[m]=[k for k in ks if base[k]['levels'][level]>0]
    if name=='fit':
        for m in PROBES:d[m]=ks
        for m in HIGH:d[m]=ks[::5]
    return d
def code():
    return {n:file_sha256(SRC/n)for n in ('__init__.py','policy.py','calibrate.py','heads.json','run.py','checks.py','inside.sh','job.sbatch')}
def prepare():
    q=cloud.prepare()
    p=cloud.models()['final']
    check(p['sha256']==PARENT and p['seed']==17 and p['phases']==[400.,800.] and c.CFG['hit']==dict(range_km=5.,speed_mps=25.),'parent')
    check(len(CASES)==360 and all(len(a)==120 for a in PANELS.values()),'panel')
    check(LEVELS==[0.,.2,.4,.6,.8,1.] and ca.runtime().db.LEVEL_KEEP==.02,'tiers')
    return dict(schema='gates17/1',parent=PARENT,cohorts=digest(PANELS),spec=SPEC,workers=96,
        run_source=(SRC/'revision.txt').read_text().strip(),files=code(),physics=q['identity']['physics']['sha256'],
        history=q,design=digest(SPEC),early=file_sha256(c.BASE/'early.sha256'))
def summary(k,d,h):
    r=d['row'];g=d['gate']
    levels=[sum(q['requested_w']==w for q in d['requests'])for w in LEVELS]
    return dict(seed=k,hit=r['hit'],G=r['G'],failed=r['failed'],physical=r['physical_violation'],
             category=r['failure_category'],seconds=r['wall_s'],dd=r['dD_km'],dv=r['dV_mps'],sha256=h,levels=levels,
             switches=r['n_switches'],duration=r['t_end'],calls=g['counts'],changed=g['changes'],blend=g['lift'][4],
             active=g['state'],toggles=g['toggles'],decisions=len(g['decisions']))
def flight_path(role,k):return ROOT/'flights'/role/f'{k}.json.gz'
MEM={}
def init(key):
    MEM.update(key=key,p=cloud.models()['final'])
    ca.runtime()
def work(item):
    name,k=item
    check(not (ROOT/'STOP').exists() and k in CASES,'shutdown or case')
    path=flight_path(name,k);p=MEM['p']
    if path.exists():
        z=load(path);d=z['data']
        check(z['case']==CASES[k] and z['key']==MEM['key'] and z['role']==name and z['digest']==digest(d),'old record')
        validate(d,p,name,k)
    else:
        d=run_flight(p,name,k);validate(d,p,name,k)
        z=dict(role=name,key=MEM['key'],case=CASES[k],backbone=PARENT,data=d,digest=digest(d))
        save(path,z)
        check(load(path)==z,'receipt differs')
    return name,k,summary(k,d,file_sha256(path)),os.getpid()
def execute():
    check(int(os.environ['SLURM_CPUS_PER_TASK'])==96 and len(os.sched_getaffinity(0))>=96,'allocation')
    spec=prepare()
    check(load(c.BASE/'preflight_gates.json')==spec,'environment changed')
    key=digest(spec)
    if ROOT.exists():
        check(load(ROOT/'protocol.json')==spec and not (ROOT/'complete.json').exists(),'completed or wrong run')
    save(ROOT/'protocol.json',spec);save(ROOT/'cohorts.json',PANELS)
    job=os.environ['SLURM_JOB_ID']
    save(ROOT/f'allocation_{job}.json',dict(job=job,affinity=sorted(os.sched_getaffinity(0)),protocol=key))
    start=time.perf_counter()
    tally=set();workers=set()
    def batch(tag,who):
        save(ROOT/'queues'/f'{tag}.json',who)
        tasks=[(m,k)for m,ks in who.items()for k in ks]
        check(len(tasks)==len(set(tasks)) and not set(tasks)&tally,'duplicates')
        records={m:{}for m in who}
        print('START',tag,len(tasks),flush=True)
        fs=[pool.submit(work,item)for item in tasks]
        try:
            for j,f in enumerate(as_completed(fs),1):
                name,k,row,pid=f.result()
                check(not (ROOT/'STOP').exists()and k not in records[name],'stopped or repeated')
                workers.add(pid);tally.add((name,k));records[name][k]=row
                print('FLIGHT',tag,j,len(tasks),len(tally),name,k,int(row['hit']),row['category'],pid,round(row['seconds'],2),round(time.perf_counter()-start,2),flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
        check(all(set(records[m])==set(v)for m,v in who.items()),'coverage')
        save(ROOT/'receipts'/f'{tag}.json',dict(tag=tag,protocol=key,records={m:[a[k]for k in who[m]]for m,a in records.items()}))
        for m,a in records.items():
            q=list(a.values())
            print('END',tag,m,sum(t['hit']for t in q),len(q),round(fsum(t['G']for t in q)/max(1,len(q)),5),sum(t['failed']for t in q),sum(t['physical']for t in q),flush=True)
        return records
    with ProcessPoolExecutor(max_workers=96,mp_context=get_context('spawn'),initializer=init,initargs=(key,))as pool:
        zero=batch('anchors',plan('anchors'))['zero']
        for split in ('fit','dev','fresh'):
            batch(split,plan(split,zero))
    check(len(tally)==len(list((ROOT/'flights').glob('*/*.json.gz'))),'flight count')
    save(ROOT/'complete.json',dict(job=job,protocol=key,workers=len(workers),flights=len(tally),
         elapsed=time.perf_counter()-start,accessed_test=False))
    print('COMPLETE',len(tally),len(workers),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='preflight':
        spec=prepare();save(c.BASE/'preflight_gates.json',spec);print('READY',digest(spec),digest(SPEC))
    elif sys.argv[1]=='run':execute()
    else:raise ValueError('unknown command')

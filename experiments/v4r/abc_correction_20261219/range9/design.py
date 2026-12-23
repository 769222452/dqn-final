"""Fixed, role-based controls for an existence study. Only the student PLAN changes."""
import os,json,hashlib,gzip
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from time import perf_counter
import center17 as c
from ars17 import cloud96 as cloud,verify_pairs as audit
from ars17.engine import ca,pc,check,digest,load,save,file_sha256,CASES,ids
from center17 import np

ROOT=Path(os.environ['RANGE9_OUT'])
SRC=Path(__file__).resolve().parent
FINAL='10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47'
DEV=ids('dev')
HARD=[45314000+x for x in (3,10,30,67,70,78,104,111,113)]
OTHER=[45314000+x for x in (8,14,17,18,19,62,92,95,116,119)]
WIDE=['startW','hi']
NINE=['replay','startR','startRW','zeroW','maxR','first3','first6','first10','first17']
NINE+=['hold'+str(i)for i in (82,83,85,88,90)]
NINE+=['dip'+str(i)for i in range(680,861,10)]
NINE+=['brake'+str(i)for i in (16,19,21,22,23,24)]
NINE+=['lift'+str(i)for i in (4,7,11,15,19)]
OTHERS=['nudge'+str(i)+d for i in range(6) for d in ('p','m')]
def jobs():
    return [(m,k)for m in (NINE+WIDE)for k in (HARD if m in NINE else DEV)]+[(m,k) for m in OTHERS for k in OTHER]
def protocol():
    todo=jobs()
    check(len(todo)==len(set(todo))==756,'job count')
    check(set(HARD+OTHER)<=set(DEV) and len(set(HARD+OTHER))==19,'case IDs')
    return dict(version='range9-posthoc-1',policy=FINAL,prior='39771953',base='77419bb2f4a4cd831bac628c2c285234a1c084f7',
                source=file_sha256(Path(__file__)),selector='original v15 dD < -10 km; plus complementary final misses',
                cases=[CASES[k]for k in DEV],hard=HARD,other=OTHER,all120=WIDE,extra9=NINE,extra10=OTHERS,
                jobs=[list(x)for x in todo],random_sampling=False,selection='post hoc witnesses only',
                full_flight=True,permission='morph',test_used=False,training=False,
                no_low_level_override=True,step_s=48,execution_s=3,hold_s=12,transition_s=8)

def modify(m,n,raw,prev,lo,hi,delta):
    raw=np.asarray(raw,float)
    u=raw.copy()
    if (m=='startR' or m=='startRW') and n==0:u[0]=.95
    if (m=='startW' or m=='startRW') and n==0:u[3]=0.
    if m=='zeroW':u[3:]=0.
    if m=='maxR':u[:3]=.95
    if m=='hi' or m.startswith(('hold','dip','brake','lift')) or (m.startswith('first') and n<int(m[5:])):
        u[:3]=.95
        u[3:]=0.
        if m.startswith('hold'):u[:3]=int(m[4:])/100.
        if m.startswith('dip'):u[0]=min(.95,int(m[3:])/1000.+.079*abs(n-2))
        if m.startswith('brake') and n>=int(m[5:]):u[5]=min(1.,.29*(1+n-int(m[5:])))
        if m.startswith('lift'):
            ix=int(m[4:])
            u[:3]=min(.95,.76+.079*abs(n-ix))
    if m.startswith('nudge') and n==0:
        j=int(m[5]);u[j]+=(1 if m[-1]=='p' else -1)*(.075 if j<3 else .2)
    if m=='replay':return raw
    u=np.clip(u,lo,hi)
    if prev is not None:u=np.clip(u,prev-delta,prev+delta)
    return np.clip(u,lo,hi)

class Probe(ca.Student):
    def __init__(self,env,policy,*,method):
        super().__init__(env,policy)
        self.experiment=method
        self.raw=[]
        self._events=[]
    def plan(self,env):
        n=int(env.t//48)
        v=super().plan(env)
        self.raw.append(v.tolist())
        u=modify(self.experiment,n,v,self.u,self.lo,self.hi,self.delta)
        check(np.all((self.lo<=u)&(u<=self.hi)) and (self.u is None or np.all(np.abs(u-self.u)<=self.delta+1.e-12)),'plan limits')
        return u
def check_flight(d,m,k,p):
    r=ca.validate_record(d,CASES[k],c.NET,p['sha256'],True)
    c.validate_outcome(r,cfg=c.CFG)
    check(r['seed']==k and r['level']=='L2' and not d['labels'],'case identity')
    audit.execution(d);audit.requests(d,p,c.CFG['actions']);audit.outcome(d,CASES[k]['target'])
    prev=None
    for n,((t,u),v) in enumerate(zip(d['plans'],d['shadow'],strict=True)):
        plan=modify(m,n,v,prev,*np.array(p['bounds']),np.asarray(p['delta']))
        check(u==plan.tolist() and t==48*n,'wrong diagnostic action')
        prev=np.array(u)
    return r
STATE={}
def init(key):
    p=cloud.models()['final']
    check(p['sha256']==FINAL,'model')
    STATE.update(key=key,p=p)
    ca.runtime()
def simulate(m,k,p):
    c.clear()
    active=[]
    def create(env,policy):
        actor=Probe(env,policy,method=m)
        active.append(actor)
        return actor
    d=ca.fly(CASES[k],c.NET,p,True,student=create)
    d['shadow']=active[0].raw
    r=check_flight(d,m,k,p)
    return d,r
def work(item):
    m,k=item
    f=ROOT/'flights'/m/(str(k)+'.json.gz')
    check(not f.exists() and not (ROOT/'STOP').exists(),'stale result or stopped')
    d,r=simulate(m,k,STATE['p'])
    z=dict(data=d,digest=digest(d),case=CASES[k],policy=FINAL,job=STATE['key'],method=m,mode='diagnostic_override')
    save(f,z)
    check(load(f)==z,'file mismatch')
    return m,k,r['hit'],r['failure_category'],r['dD_km'],r['dV_mps'],r['wall_s'],os.getpid(),file_sha256(f)
def execute():
    check(not ROOT.exists() and len(os.sched_getaffinity(0))>=96 and int(os.environ['SLURM_CPUS_PER_TASK'])==96,'allocation')
    base=cloud.prepare()
    check(digest(base)==digest(load(c.BASE/'preflight.json')),'compute environment drift')
    pol=cloud.models()['final']
    check(pol['sha256']==FINAL,'wrong student')
    design=protocol()
    check(design==load(SRC/'protocol.json'),'design mismatch')
    meta=dict(job=os.environ['SLURM_JOB_ID'],spec=digest(design),base=base,revision=(SRC/'commit.txt').read_text().strip(),
              task='9 long misses and 10 other misses, two comparisons on full dev',cpus=96,affinity=sorted(os.sched_getaffinity(0)))
    key=digest(meta)
    save(ROOT/'meta.json',meta)
    start=perf_counter()
    records=[];tasks=jobs()
    with ProcessPoolExecutor(max_workers=96,initializer=init,initargs=(key,),mp_context=get_context('spawn'))as pool:
        futures=[pool.submit(work,x) for x in tasks]
        try:
            for f in as_completed(futures):
                row=f.result()
                records.append(row)
                print(len(records),len(tasks),row[:-1],round(perf_counter()-start,2),flush=True)
        except BaseException:
            for f in futures:f.cancel()
            raise
    check(set(tuple(x[:2])for x in records)==set(tasks),'incomplete')
    save(ROOT/'receipt.json',dict(key=key,records=records,elapsed=perf_counter()-start,workers=len(set(r[-2]for r in records))))
    print('VERIFIED',len(records),len(set(r[-2]for r in records)),flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='run':execute()
    elif sys.argv[1]=='preflight':
        check(load(SRC/'protocol.json')==protocol(),'wrong protocol')
        check(cloud.models()['final']['sha256']==FINAL,'wrong policy')
        m=cloud.prepare()
        save(c.BASE/'preflight.json',m)
        print('READY',digest(m),digest(protocol()))
    else:raise ValueError('unknown mode')

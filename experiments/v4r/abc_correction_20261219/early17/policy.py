"""Bounded intervention on the low-drag selector. Keep ARS feedback and certification unchanged."""
from pathlib import Path
import os
import center17 as c
from center17 import np,ca,pc,digest,check,file_sha256
from ars17.engine import load,save,PANELS as OLD_PANELS,equivalent
from ars17 import cloud96 as cloud,verify_pairs as audit

ROOT=Path(os.environ['EARLY17_ROOT'])
SRC=Path(__file__).resolve().parent
PARENT='10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47'
LEVELS=c.CFG['actions']['morph_levels']
from .learning import TIMES, ACTIONS, infer
from scipy.interpolate import PchipInterpolator
from contextlib import contextmanager

def panels():
    # Additional replication panel. Never read the formal test set.
    rng=np.random.default_rng(2026122307)
    rows=[]
    for i in range(60):
        distance=float(rng.uniform(2225,2275))
        speed=float(rng.uniform(1400,1500))
        for j in range(2):
            k=45386000+2*i+j
            key=f'center17_repeat_{k}_0'
            rows.append(dict(case_id=key,target_id=key,scenario_id=f'L2_{k}',
                scenario=c.asdict(c.scenario('L2',k,c.CFG)),slot=0,split='repeat',stream=17,
                target=dict(name=key,range_km=distance,speed_mps=speed)))
    return dict(OLD_PANELS,repeat=rows)

PANELS=panels()
CASES={a['scenario']['seed']:a for group in PANELS.values() for a in group}
def ids(split):
    return [x['scenario']['seed'] for x in PANELS[split]]
def resolve(m,values=None):
    if m=='base':return None
    t,n=ACTIONS[m]
    return [t,values,[.25,n,0.,0.,0.]]
def decide(rule,t,obs,proposal,active):
    if active is not None or t not in TIMES or rule['mode'] in ('forced','base'):
        return active
    check(rule['mode']=='learned','unknown mode')
    if obs[17]!=0. or obs[18]!=1.:return None
    name,values=infer(rule,int(t),obs,proposal)
    if name!='base':
        check(ACTIONS[name][0]==t,'wrong start')
    return resolve(name,values)

def weight(act,t):
    if act and act[0]<=t<act[0]+act[2][1]:return act[2][0]
    return 0.
def generate(db,ref,mach,CL_des,current,lam,normal):
    orig=normal(mach,CL_des,current=current)
    if lam==0 or db.level not in (None,0.) or orig['geometry_index'] is None:return orig
    check(db.fixed is None and 0.<lam<=.5 and ref==1262,'selector domain')
    alpha,cd,ok=db.equal_lift(mach,CL_des)
    ref_curve=PchipInterpolator(db.A,db.curves(mach,[ref])[0,:,1],extrapolate=False)
    score=np.full_like(cd,np.inf)
    score[ok]=(1-lam)*cd[ok]+lam*ref_curve(alpha[ok])
    check(np.isfinite(score[ok]).all(),'nonfinite score')
    i=int(np.argmin(score))
    if current is not None and ok[current] and abs(score[current]-score[i])<=1.e-12:i=int(current)
    cl,drag=db.coefficients_k(i,mach,alpha[i])
    return dict(status='MATCHED',geometry_index=i,geometry_id=db.ids[i],CL_des=float(CL_des),
        alpha_rad=float(alpha[i]),CL=cl,CD=drag,CL_abs_error=abs(cl-CL_des),feasible_count=int(ok.sum()),
        selection='REFERENCE_REGULARIZED',regularization=lam,nominal_index=int(orig['geometry_index']))

@contextmanager
def isolated(rule):
    """Per-process controller override only. Restore both hooks even after failure."""
    original=ca.Flight
    sim=ca.runtime();db=sim.db;normal=db.generate
    check('generate' not in vars(db) and sim.start==1262,'cross-flight hook')
    log=dict(touched=0,different=0,weight=0.,samples=[],active=None)
    if rule['mode']=='forced':log['active']=resolve(rule['name'])
    class Trial(original):
        def _predict(self):
            if self.t==0:
                old=float(self.cl_t)
                log['lift']=[old,float(self.cl_t),list(map(float,self.x))]
            super()._predict()
        def _chain_step(self,level):
            lam=weight(log['active'],self.t)
            if lam!=log['weight']:
                c.core(False)['certifier'].cache.clear()
                log['weight']=lam
            log['clock']=self.t
            return super()._chain_step(level)
    def select(mach,CL_des,current=None):
        q=generate(db,sim.start,mach,CL_des,current,log['weight'],normal)
        if 'nominal_index' in q:
            log['touched']+=1
            log['different']+=int(q['nominal_index']!=q['geometry_index'])
            log['samples'].append([log['clock'],float(mach),float(CL_des),current,q['nominal_index'],q['geometry_index']])
        return q
    try:
        ca.Flight=Trial;db.generate=select
        yield log
    finally:
        ca.Flight=original
        del db.generate
        c.clear()
class Relay(ca.Student):
    def __init__(self,env,p,rule,log):
        super().__init__(env,p);self.rule=rule;self.info=log;self.trace=[]
    def plan(self,env):
        prev=pc.U0 if self.u is None else self.u
        x=pc.observe(env,self.learned,prev)
        u=super().plan(env)
        state=decide(self.rule,env.t,x,u,self.info['active'])
        self.info['active']=state
        self.trace.append([env.t,x.tolist(),u.tolist()])
        return u
def run_flight(p,rule,k):
    c.clear();actors=[]
    with isolated(rule)as log:
        def build(env,policy):
            a=Relay(env,policy,rule,log);actors.append(a);return a
        d=ca.fly(CASES[k],c.NET,p,True,student=build)
        d.update(trace=actors[0].trace,relay=ca.json_value(log))
    return d
def validate(d,p,rule,k):
    r=ca.validate_record(d,CASES[k],c.NET,PARENT,True)
    c.validate_outcome(r,cfg=c.CFG)
    check(r['seed']==k and r['level']=='L2'and not d['labels'],'task')
    stats=r['evidence_stats']
    check(stats['oracle_attempts']==stats['oracle_accepted']==0 and not any(stats['oracle_solver_calls'].values()),'oracle')
    audit.execution(d);audit.requests(d,p,c.CFG['actions']);audit.outcome(d,CASES[k]['target'])
    lo,hi=np.asarray(p['bounds']);delta=np.asarray(p['delta'])
    heads=[[np.asarray(a,float)for a in p[n]]for n in ('plan_head','correction_head')]
    active=(resolve(rule['name']) if rule['mode']=='forced' else None)
    prev=pc.U0
    for i,((t,u),(t0,x,raw))in enumerate(zip(d['plans'],d['trace'],strict=True)):
        x=np.asarray(x);raw=np.asarray(raw)
        check(t==t0==48*i and np.isfinite(x).all() and np.array_equal(x[-6:],prev),'trace memory')
        mu,sd=pc.feature_scale(p,initial=(not i))
        z=pc.forward(heads[int(i>0)],((x-mu)/sd)[None,:])[0][0]
        want=np.clip(prev+pc.squash(z,-delta,delta),lo,hi) if i else pc.squash(z,lo,hi)
        check(np.allclose(want,raw,rtol=1e-10,atol=1e-10),'proposal')
        active=decide(rule,t,x,raw,active)
        check(np.allclose(u,raw,atol=1e-12,rtol=0),'intervention')
        prev=np.array(u)
    log=d['relay'];check(log['active']==active,'alarm drift')
    check(log['touched']==len(log['samples']) and log['different']==sum(z[4]!=z[5]for z in log['samples']),'ranking')
    for z in log['samples']:
        check(weight(active,z[0])>0 and d['requests'][int(z[0]//12)]['requested_w']==0,'wrong gate')
    old,cl,x0=log['lift']
    a=c.CFG['actions']
    check(cl==old and abs(d['trace'][0][1][16]/10-cl)<1e-12,'lift')
    f=d['requests'][0];dc=a['cl_levels'][audit.nearest(a['cl_levels'],f['continuous_cl']-cl)]
    check(dc==f['delta_cl'] and float(np.clip(cl+dc,*a['cl_clip']))==d['execution'][0]['cl_target'],'first action')
    return r

"""Conditional output-layer biases in both networks; all commands go through the original action() method."""
from pathlib import Path
import os,copy
import center17 as c
from center17 import np,ca,pc,digest,check,file_sha256
from ars17.engine import load,save,ids,CASES,PANELS,equivalent
from ars17 import cloud96 as cloud,verify_pairs as audit
from target_rl.joint_plan import nearest_index

ROOT=Path(os.environ['P0S17_ROOT'])
SRC=Path(__file__).resolve().parent
PARENT='10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47'
LEVELS=c.CFG['actions']['morph_levels']
# Gating uses only the unmodified network's initial continuous request, before any optimization.
CUTS=(.1,.17,.3,.45)
NG=len(CUTS)+1
def context(w):
    return sum(float(w)>b+1e-12 for b in CUTS)
def blank():
    return dict(bias=np.zeros((4,6)).tolist(),moves=[0,0])
def validate_experts(experts):
    check(len(experts)==NG,'context count')
    for e in experts:
        a=np.array(e['bias'],float)
        check(a.shape==(4,6) and np.isfinite(a).all() and np.max(np.abs(a))<=2. and len(e['moves'])==2
              and all(type(m)is int and abs(m)<=1 for m in e['moves']),'residual domain')
    return experts
def adjacent(v,direction,lo,hi):
    """Cross the nearest boundary only if the chosen level is legal; otherwise explicitly abstain."""
    i=nearest_index(LEVELS,v);j=i+direction
    if not direction:return float(v),'keep'
    if not 0<=j<len(LEVELS):return float(v),'edge'
    z=float(np.clip(LEVELS[j],lo,hi))
    if nearest_index(LEVELS,z)!=j:return float(v),'bounded'
    return z,'changed'
def phase(t):
    return int(t>=400)+int(t>=800)
def act(z,prev,t,e,lo,hi,delta):
    init=prev is None
    slot=0 if init else 1+phase(t)
    b=np.asarray(e['bias'][slot],float)
    raw=pc.squash(z+b,lo,hi) if init else np.clip(prev+pc.squash(z+b,-delta,delta),lo,hi)
    event='none'
    # A command at 408s uses the 384s stored plan. Do not bypass its memory or slew limit.
    if t in (0,384):
        i=int(t==384);idx=3+i
        lower=lo[idx] if init else max(lo[idx],prev[idx]-delta[idx])
        upper=hi[idx] if init else min(hi[idx],prev[idx]+delta[idx])
        raw[idx],event=adjacent(raw[idx],e['moves'][i],lower,upper)
    return raw,event

class Joint(ca.Student):
    def __init__(self,env,p,experts):
        super().__init__(env,p)
        self.experts=experts
        self.trace=[]
        self.initial_cl=float(env.cl_t)
        self.bucket=None
    def plan(self,env):
        initial=self.u is None
        prev=pc.U0 if initial else self.u
        scale=pc.feature_scale(self.policy,initial=True) if initial else (self.mean,self.std)
        obs=pc.observe(env,self.learned,prev)
        check(obs.shape==(30,) and np.isfinite(obs).all() and np.array_equal(obs[-6:],prev),'actual plan memory')
        z=pc.forward(self.heads[int(not initial)],((obs-scale[0])/scale[1])[None,:])[0][0]
        if initial:self.bucket=context(pc.squash(z,self.lo,self.hi)[3])
        u,event=act(z,self.u,env.t,self.experts[self.bucket],self.lo,self.hi,self.delta)
        self.trace.append([float(env.t),self.bucket,obs.tolist(),z.tolist(),event])
        return u

def deployment(p,experts,run):
    body=dict(version='joint-p0/1',backbone=p,experts=validate_experts(experts),cuts=list(CUTS),
              policy_code=file_sha256(SRC/'policy.py'),run=run,seed=17,scope='fit only, no final test')
    check(p['sha256']==PARENT,'parent')
    return dict(**body,sha256=digest(body))
def restore(path,run):
    m=load(path)
    p=pc.verify_policy(m['backbone'],cfg=c.CFG)
    check(m==deployment(p,m['experts'],run),'joint checkpoint drift')
    return m
def student(checkpoint):
    def build(env,policy):
        check(policy==checkpoint['backbone'],'parent')
        return Joint(env,policy,checkpoint['experts'])
    return build
def run_flight(p,experts,k):
    c.clear()
    actors=[]
    def build(env,policy):
        a=Joint(env,policy,experts);actors.append(a);return a
    d=ca.fly(CASES[k],c.NET,p,True,student=build)
    a=actors[0]
    d.update(trace=a.trace,context=a.bucket,cl_initial=a.initial_cl)
    return d
def validate(d,p,experts,k,reforward=True):
    r=ca.validate_record(d,CASES[k],c.NET,PARENT,True)
    c.validate_outcome(r,cfg=c.CFG)
    st=r['evidence_stats']
    check(not st['oracle_attempts'] and not st['oracle_accepted']and not any(st['oracle_solver_calls'].values()),'oracle')
    check(r['seed']==k and r['level']=='L2'and not d['labels'],'task or teacher')
    audit.execution(d);audit.requests(d,p,c.CFG['actions']);audit.outcome(d,CASES[k]['target'])
    lo,hi=np.asarray(p['bounds']);delta=np.asarray(p['delta'])
    heads=[[np.asarray(a,float) for a in p[n]] for n in ('plan_head','correction_head')]
    prev=None;bucket=None
    for i,((t,u),(t0,g,obs,logits,event))in enumerate(zip(d['plans'],d['trace'],strict=True)):
        x=np.asarray(obs);z=np.asarray(logits)
        check(t==t0==48*i and np.isfinite(x).all()and np.array_equal(x[-6:],pc.U0 if not i else prev),'time or memory')
        if reforward:
            mu,sd=pc.feature_scale(p,initial=(not i))
            pred=pc.forward(heads[int(i>0)],((x-mu)/sd)[None,:])[0][0]
            check(np.allclose(pred,z,rtol=1e-10,atol=1e-10),'logits')
        if i==0:
            bucket=context(pc.squash(z,lo,hi)[3])
            check(abs(obs[16]/10-d['cl_initial'])<1e-12,'initial lift')
        want,code=act(z,prev,t,experts[bucket],lo,hi,delta)
        check(g==d['context']==bucket and np.allclose(want,u,atol=1e-12,rtol=0) and code==event,'joint plan')
        if event=='changed':
            clock=0 if i==0 else 408
            if 12*len(d['requests'])>clock:
                check(d['requests'][clock//12]['requested_w']==LEVELS[audit.nearest(LEVELS,u[3+phase(clock)])],'discrete not flown')
        prev=np.asarray(u)
    first=d['requests'][0];cl=d['cl_initial'];a=c.CFG['actions']
    change=a['cl_levels'][audit.nearest(a['cl_levels'],first['continuous_cl']-cl)]
    check(change==first['delta_cl'] and float(np.clip(cl+change,*a['cl_clip']))==d['execution'][0]['cl_target'],'initial action')
    return r

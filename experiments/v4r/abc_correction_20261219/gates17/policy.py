"""Frozen actuator/plant. Controller changes are scoped to a single process and flight."""
from early17 import policy as old
from early17.learning import COLS,projection,infer
from early17.policy import (c,np,ca,pc,check,cloud,audit,file_sha256,digest,save,load,equivalent,LEVELS,PARENT)
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
from math import fsum
from scipy.interpolate import PchipInterpolator
import os

ROOT=Path(os.environ['GATES17_ROOT'])
SRC=Path(__file__).resolve().parent
SEVEN=[0,48,96,192,384,528,912]
DENSE=list(range(0,1200,48))
def fresh():
    g=np.random.default_rng(2026122317)
    out=[]
    for j in range(60):
        s,v=float(g.uniform(2225,2275)),float(g.uniform(1400,1500))
        for i in range(2):
            k=45427000+2*j+i
            name=f'center17_fresh_{k}_0'
            out.append(dict(case_id=name,target_id=name,scenario_id=f'L2_{k}',scenario=c.asdict(c.scenario('L2',k,c.CFG)),
                slot=0,split='fresh',stream=17,target=dict(name=name,range_km=s,speed_mps=v)))
    return out
PANELS=dict(fit=old.PANELS['fit'],dev=old.PANELS['dev'],fresh=fresh())
CASES={x['scenario']['seed']:x for q in PANELS.values()for x in q}
def ids(tag):return [x['scenario']['seed']for x in PANELS[tag]]
@lru_cache(None)
def model():
    d=load(SRC/'heads.json')
    check(d['fit']==ids('fit') and d['parent']==PARENT and d['early']=='ef18b9b1deb04068a2d5aada05bcfbd880be8a3f5a0fa674981e8c811d42d880','model identity')
    return d
def generate(db,ref,mach,CL_des,current,lam,normal):
    if not lam:return normal(mach,CL_des,current=current)
    if not db.level:return old.generate(db,ref,mach,CL_des,current,lam,normal)
    orig=normal(mach,CL_des,current=current)
    if orig['geometry_index'] is None:return orig
    check(db.fixed is None and lam==.25 and ref==1262 and db.level in LEVELS,'domain')
    alpha,cd,ok=db.equal_lift(mach,CL_des)
    curve=PchipInterpolator(db.A,db.curves(mach,[ref])[0,:,1],extrapolate=False)
    score=np.full_like(cd,np.inf)
    ranking=(1-lam)*cd[ok]+lam*curve(alpha[ok])
    check(np.isfinite(ranking).all(),'nonfinite candidate')
    lo,hi=ranking.min(),ranking.max()
    score[ok]=np.abs((ranking-lo)/max(hi-lo,1.e-15)-float(db.level))
    i=int(np.argmin(score))
    if current is not None and ok[current] and abs(score[current]-score[i])<=db.LEVEL_KEEP:i=int(current)
    cl,drag=db.coefficients_k(i,mach,alpha[i])
    return dict(status='MATCHED',geometry_index=i,geometry_id=db.ids[i],CL_des=float(CL_des),
        alpha_rad=float(alpha[i]),CL=cl,CD=drag,CL_abs_error=abs(cl-CL_des),feasible_count=int(ok.sum()),
        selection='REGULARIZED_LEVEL',regularization=lam,nominal_index=int(orig['geometry_index']),morph_level=float(db.level))

def features(t,x,u):
    o,p=np.asarray(x,float),np.asarray(u,float)
    check(t in DENSE and o.shape==(30,) and p.shape==(6,) and np.isfinite(o).all() and np.isfinite(p).all(),'input')
    check(abs(o[3]-t/1200.)<1e-9 and o[17]==0 and o[18]==1,'prediction clock')
    return np.r_[o[COLS],p]
def forecast(head,t,x,u):
    v=features(t,x,u)
    pred=100*v[11:13]+((v-head['mu'])/head['sd'])@np.asarray(head['coef'])+head['bias']
    check(np.isfinite(pred).all(),'bad forecast')
    return pred.tolist()

def longer(t,x,u):
    # Keep the frozen ranking and gate. Prefer a longer window only if all selected
    # neighbor labels are identical to the winner's, in the same order.
    r=model()['legacy']
    choice,_=infer(r,t,x,u)
    if choice=='base':return choice,[]
    h=r['heads'][str(int(t))]
    f=forecast(h,t,x,u)
    dd=np.sum(((np.array(h['pool'])-f)/[8.,22.])**2,axis=1)
    idx=np.argsort(dd,kind='stable')[:r['setting']['k']]
    mat=np.asarray(h['gain'])[idx]
    col=mat[:,h['names'].index(choice)]
    tied=[k for j,k in enumerate(h['names'])if np.array_equal(mat[:,j],col)]
    return max(tied,key=lambda m:old.ACTIONS[m][1]),tied

def next_state(mode,t,x,u,state):
    t=int(t)
    if mode in ['legacy','long']:
        if state is not None or t not in SEVEN or x[17]!=0 or x[18]!=1:return state,None
        orig,_=infer(model()['legacy'],t,x,u)
        lng,tied=longer(t,x,u)
        use=orig if mode=='legacy'else lng
        return (None if use=='base' else use),[t,orig,lng,tied]
    if mode in ('seven','dense'):
        if t not in (SEVEN if mode=='seven'else DENSE) or x[17]!=0 or x[18]!=1:return state,None
        pred=[forecast(model()['risk'][key][str(t)],t,x,u) for key in ('base','a04')]
        off,on=[max(abs(d)/5,abs(v)/25) for d,v in pred]
        value=bool(state)
        if off<=.7 or off<on-.15:value=False
        elif off>=1. and on<off:value=True
        return value,[t,pred,value]
    return state,None
def enabled(mode,t,state,tier):
    if tier>0:return mode=='all' or mode=='w'+str(round(tier*10)) or mode=='highnew'+str(round(tier*10))
    if mode in ('legacy','long'):
        return state is not None and old.ACTIONS[state][0]<=t<sum(old.ACTIONS[state])
    if mode in ('seven','dense'):return bool(state)
    return True
def pulse(mode):
    return int(mode[7:])/10 if mode.startswith(('highold','highnew'))else None
def lift_blend(mode,estimate):
    if mode=='guard':return .5 if estimate is not None and estimate[0]>5 else 0.
    return {'half':.5,'physical':1.}.get(mode,0.)

@contextmanager
def isolated(mode,p):
    original=ca.Flight
    sim=ca.runtime();db=sim.db;normal=db.generate
    check('generate' not in vars(db) and sim.start==1262,'cross-flight hook')
    log=dict(samples=[],state=None,decisions=[],on=False,toggles=[],counts=[0]*6,changes=[0]*6)
    class Trial(original):
        def __init__(self,case,morph):
            super().__init__(case,morph)
            init=float(self.cl_t)
            eq=float(self.w['model'].level_cl(self.x,.75*self.w['qmax']))
            estimate=None
            if mode=='guard' and self.pred_valid:
                actor=ca.Student(self,p)
                obs=pc.observe(self,actor.learned,pc.U0)
                u=actor.plan(self)
                estimate=forecast(model()['legacy']['heads']['0'],0,obs,u)
                log['guard']=[obs.tolist(),u.tolist()]
            f=lift_blend(mode,estimate)
            if f:
                self.cl_t=float(np.clip(init+f*(eq-init),*self.w['cl_clip']))
                self._predict()
            log['lift']=[init,eq,float(self.cl_t),estimate,f,list(map(float,self.x))]
        def _chain_step(self,level):
            on=enabled(mode,self.t,log['state'],0.)
            if on!=log['on']:
                log['toggles'].append([self.t,on])
                c.core(False)['certifier'].cache.clear()
                log['on']=on
            log['clock']=self.t
            log['tier']=level or 0.
            return super()._chain_step(level)
    def select(mach,CL_des,current=None):
        tier=db.level or 0.
        check(tier==log['tier'],'request/replay mismatch')
        lam=.25 if enabled(mode,log['clock'],log['state'],tier)else 0.
        q=generate(db,sim.start,mach,CL_des,current,lam,normal)
        if 'nominal_index' in q:
            iw=LEVELS.index(tier)
            log['counts'][iw]+=1
            log['changes'][iw]+=int(q['nominal_index']!=q['geometry_index'])
            log['samples'].append([log['clock'],iw,current,q['nominal_index'],q['geometry_index']])
        return q
    try:
        ca.Flight=Trial;db.generate=select
        yield log
    finally:
        ca.Flight=original
        del db.generate
        c.clear()
class Actor(ca.Student):
    def __init__(self,env,p,mode,log):
        super().__init__(env,p)
        self.mode=mode;self.info=log;self.trace=[]
    def plan(self,env):
        prev=pc.U0 if self.u is None else self.u
        x=pc.observe(env,self.learned,prev)
        raw=super().plan(env)
        self.trace.append([env.t,x.tolist(),raw.tolist()])
        state,event=next_state(self.mode,env.t,x,raw,self.info['state'])
        self.info['state']=state
        if event is not None:self.info['decisions'].append(event)
        plan=raw.copy()
        forced=pulse(self.mode)
        if env.t==0 and forced is not None:plan[3]=forced
        return plan
def run_flight(p,mode,k):
    c.clear();actors=[]
    with isolated(mode,p)as log:
        def build(env,policy):
            a=Actor(env,policy,mode,log);actors.append(a);return a
        d=ca.fly(CASES[k],c.NET,p,True,student=build)
        d.update(trace=actors[0].trace,gate=ca.json_value(log))
    return d
def validate(d,p,mode,k):
    r=ca.validate_record(d,CASES[k],c.NET,PARENT,True)
    c.validate_outcome(r,cfg=c.CFG)
    check(r['seed']==k and r['level']=='L2'and not d['labels'],'task')
    stats=r['evidence_stats']
    check(stats['oracle_attempts']==stats['oracle_accepted']==0 and not any(stats['oracle_solver_calls'].values()),'oracle')
    audit.execution(d);audit.requests(d,p,c.CFG['actions']);audit.outcome(d,CASES[k]['target'])
    lo,hi=np.asarray(p['bounds']);delta=np.asarray(p['delta'])
    heads=[[np.asarray(a,float)for a in p[n]]for n in ('plan_head','correction_head')]
    prev=pc.U0;state=None;events=[];states=[]
    for i,((t,u),(t0,x,raw))in enumerate(zip(d['plans'],d['trace'],strict=True)):
        x=np.asarray(x);raw=np.asarray(raw)
        check(t==t0==48*i and np.isfinite(x).all() and np.array_equal(x[-6:],prev),'trace memory')
        mu,sd=pc.feature_scale(p,initial=(not i))
        z=pc.forward(heads[int(i>0)],((x-mu)/sd)[None,:])[0][0]
        want=np.clip(prev+pc.squash(z,-delta,delta),lo,hi) if i else pc.squash(z,lo,hi)
        check(np.allclose(want,raw,rtol=1e-10,atol=1e-10),'proposal')
        state,event=next_state(mode,t,x,raw,state)
        states.append(state)
        if event is not None:events.append(event)
        if i==0 and pulse(mode) is not None:want[3]=pulse(mode)
        check(np.allclose(u,want,atol=1e-10,rtol=0),'override')
        prev=np.array(u)
    g=d['gate'];check(g['state']==state and len(events)==len(g['decisions']),'control history')
    for x,y in zip(events,g['decisions']):
        if mode in ('seven','dense'):
            check(x[0]==y[0] and x[2]==y[2] and np.allclose(x[1],y[1],atol=1e-9,rtol=0),'feedback drift')
        else:check(x==y,'choice drift')
    counts=[0]*6;diff=[0]*6;last=False;toggles=[]
    for e in d['execution']:
        t=e['t'];on=enabled(mode,t,states[int(t//48)],0.)
        if on!=last:toggles.append([t,on]);last=on
    check(g['toggles']==toggles,'toggle history')
    for clock,iw,cur,nom,chosen in g['samples']:
        check(enabled(mode,clock,states[int(clock//48)],LEVELS[iw]) and
              d['requests'][int(clock//12)]['requested_w']==LEVELS[iw] and 0<=chosen<2091,'tier scope')
        counts[iw]+=1;diff[iw]+=int(nom!=chosen)
    check(counts==g['counts']and diff==g['changes'],'call accounting')
    init,eq,cl,estimate,factor,x0=g['lift']
    if 'guard'in g:
        check(mode=='guard'and np.allclose(estimate,forecast(model()['legacy']['heads']['0'],0,*g['guard']),atol=1e-9,rtol=0),'guard')
    else:check(estimate is None,'unexpected preflight')
    check(factor==lift_blend(mode,estimate),'lift gate')
    a=c.CFG['actions']
    check(abs(cl-float(np.clip(init+factor*(eq-init),*a['cl_clip'])))<1e-12 and abs(d['trace'][0][1][16]/10-cl)<1e-12,'initial lift')
    first=d['requests'][0];dc=a['cl_levels'][audit.nearest(a['cl_levels'],first['continuous_cl']-cl)]
    check(dc==first['delta_cl']and float(np.clip(cl+dc,*a['cl_clip']))==d['execution'][0]['cl_target'],'first action')
    return r

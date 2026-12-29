"""Teacher-free control and optional exact, process-local branch points for training only."""
from bench import *
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import zip_longest

@dataclass(frozen=True)
class Observation:
    tick:int
    obs:tuple
    student:tuple
    lower:tuple
    upper:tuple

def no_change(history,point):
    return point.student,None

def choice(policy,history,p):
    a,event=policy(tuple(history),p)
    check(type(event) in (str,type(None)),'only a method identifier may enter the online log')
    a=tuple(float(y) for y in a)
    check(len(a)==6 and all(math.isfinite(y) and l<=y<=h for l,y,h in zip(p.lower,a,p.upper)),'illegal update')
    check(p.tick>0 or a==p.student,'opening must stay exactly I')
    check(a==p.student or bool(event),'unattributed action')
    return a,event

class Dispatch:
    def __init__(self,ordinary,policy,v):
        self.original=ordinary
        self.policy=policy
        self.v=v
        self.hist=[]
        self.events=[]
        self.elap=0.
    def __call__(self,tag,heads,first,q,label):
        check(tag=='I' and heads is None and label is None,'forbid teacher')
        i=q['index']
        check(i==len(self.hist) and q['t']==i*48,'state sequence')
        a=self.original('I',None,first,q,None)
        lo,hi=self.v.rr.bounds(q['prev'])
        p=Observation(i,tuple(q['obs']),tuple(a),tuple(lo),tuple(hi))
        t=time.perf_counter()
        out,event=choice(self.policy,self.hist,p)
        self.elap+=time.perf_counter()-t
        self.hist.append((p,out,event))
        if event is not None:
            self.events.append(dict(i=i,student=a,method=event,changed=out!=p.student))
        return list(out)
    def replay_prefix(self,steps):
        for q in steps:
            first=(steps[0]['obs'] if steps else None)
            check(self('I',None,first,q,None)==q['action'],'resume must match its own online prefix')

@contextmanager
def installed(v,controller,capture=None,resume=None):
    """Only a worker-local interception. The actor receives no simulator, seed, label or checkpoint."""
    old,factory=v.choose,v.rr._student_factory
    check(not (capture and resume),'nested caches')
    def derived(log,intervention):
        check(intervention is None,'no extra intervention')
        class Local(factory(log,None)):
            def __init__(self,env,model):
                super().__init__(env,model)
                if resume is None:return
                ep,ap,steps=deepcopy(resume)
                check(not log and not self.decision_log and self.cycles==0 and env.t==0,'fresh simulator')
                check(env._truth_identity==ep['_truth_identity'] and env.target==ep['target'] and
                      env.morph==ep['morph'] and self.policy['sha256']==ap['policy']['sha256'],'different identity')
                # World is re-created by the pinned backend. All mutable plant, estimator,
                # transition, selector, memory and evidence fields come from the same flight.
                env.__dict__.update(ep)
                self.__dict__.update(ap)
                log.extend(steps)
                check(self.cycles==len(steps) and env.t==48*self.cycles==self.next_cycle,'invalid checkpoint')
                controller.replay_prefix(steps)
            def action(self,env):
                if capture and env.t in capture:
                    check(capture[env.t] is None and self.next_cycle==env.t and env.t==len(log)*48,'capture clock')
                    capture[env.t]=deepcopy(({k:x for k,x in vars(env).items() if k!='w'},vars(self),log))
                return super().action(env)
        return Local
    try:
        v.choose=controller
        if capture or resume is not None:v.rr._student_factory=derived
        yield
    finally:
        v.choose=old
        v.rr._student_factory=factory

def validate(x,policy,u):
    v,m,n,_=runtime()
    ctrl=Dispatch(v.choose,policy,v)
    with installed(v,ctrl):
        r=v.verify(u,x,'I',None)
    check_map(v,m,n,u)
    check(ctrl.events==u['events34'] and r['controller']['policy_sha256']==v.H and
          not u['labels'] and r['controller']['morph'] and r['case_id']==x['task'],'intervention replay')
    check(math.isfinite(u['actor_extra_s']) and u['actor_extra_s']>=0,'timing')
    return u

def fly(x,policy=no_change,capture=None,resume=None):
    v,m,n,_=runtime()
    ctrl=Dispatch(v.choose,policy,v)
    with installed(v,ctrl,capture,resume),m.interface(v,'P'):
        u=v.simulate(v.case_of(x),'I',None)
    if resume is not None:
        prior=[[q['t'],q['action']] for q in resume[2]]
        u['data']['plans']=prior+u['data']['plans']
    u.update(events34=ctrl.events,actor_extra_s=ctrl.elap,restart_s=resume[0]['t'] if resume else 0)
    return validate(x,policy,u)

def identical(u,z):
    check(u['decisions']==z['decisions'],'decision or full state drift')
    for name in ('plans','requests','execution','steps','labels','start_index','certified_cl_values'):
        check(u['data'][name]==z['data'][name],name+' drift')
    check(row(u)==row(z),'endpoint drift')
    for k in ('reason','channels','G','physical_violation','t_end','min_margin','hit'):
        check(u['data']['row'].get(k)==z['data']['row'].get(k),'changed '+k)

def first_change(u,z):
    """Scientific outcome and the first divergence at each level of the chain."""
    a=u['decisions'];b=z['decisions']
    i=next((j for j,(x,y) in enumerate(zip(a,b)) if x['action']!=y['action']),None)
    x,y=u['data'],z['data']
    if i is None:
        identical(u,z)
    else:
        check(i>0 and a[:i]==b[:i] and all(a[i][k]==b[i][k] for k in ('obs','prev','base','state_sha256')),
              'pre-intervention state mismatch')
        for k,n in (('plans',i),('requests',4*i),('execution',16*i),('steps',16*i)):
            check(x[k][:n]==y[k][:n],'pre-intervention '+k)
    def first(k,fields,dt):
        for j,(l,r) in enumerate(zip_longest(x[k],y[k])):
            if l is None or r is None or any(l[h]!=r[h] for h in fields):
                return dt*j
        return None
    r0,r1=row(u),row(z)
    return dict(plan_s=i*48 if i is not None else None,
        request_s=first('requests',('action',),12),
        execute_s=first('execution',('committed','certified_index','source','target'),3),
        physical_s=first('steps',(2,3,4,5),3),adv=r1['G']-r0['G'] if i is not None else None,
        recovered=int(r1['hit'] and not r0['hit']),lost=int(r0['hit'] and not r1['hit']),
        new_violation=int(r1['violation'] and not r0['violation']))

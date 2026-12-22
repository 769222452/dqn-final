"""Frozen candidate design, actor and reusable guards. All truth and solver calls stay in original core."""
from adjacent17 import rollout as original
from adjacent17.common import (c,ca,pc,np,json,csv,os,time,Path,check)
from adjacent17.common import CASES,keys,model,OUT as PREV,read,unpack,digest,file_sha256,save,META,encode,lru_cache
from copy import deepcopy
from target_rl.plan_evidence import snapshot_flight
from target_rl.joint_plan import nearest_index
import sys

ROOT=Path(os.environ['JOINT17_ROOT']).resolve()
HERE=Path(__file__).resolve().parent
MAIN=(96,576,768,960,1104)
EDGES=(408,804)
TIMES=tuple(sorted(MAIN+EDGES))
PILOT=(45312078,45312000,45312020)
BASE='2bf4da83d8a4803dceafa3d0f3004472361a3590'
PARENT_SHA="f1c24494561f89f02b7e07a1021c3c64147506c5950ebfd86c8dd311b89bcb4a"
RULE=dict(schema='joint17.v1',base_commit=BASE,parent='center17 m15',policy=PARENT_SHA,
          main=MAIN,edge=EDGES,primary='48 s at most, stop before phase changes',
          phase=[400,800],edge_rule="only if w changes; one adjacent level toward previous request for 12 s",
          r_step=.06,r_limit='ratio and previous-plan delta box then original cap and CL action_to_target',
          w='both adjacent levels, joint direction toward low drag except +1 on floor',
          max_overrides=1,retained='do not write into plan memory',continuation='actual v15 on resulting state',
          action_value='original mission reward difference with exact same-state continuation',
          new_training='120 fit only, same case seed across times and actions stays in one fold',
          evaluation='freeze once after training-only grouped OOF. Hold and dev all cases. No final test.',
          admission='strict increase hits and mean G on both sets with no new early failures or truth violations',
          rng=2317,folds=5,committee=[17,23,31,41,53],bootstrap=233017,pilot=PILOT)
CL=tuple(c.CFG['actions']['cl_levels'])
W=tuple(c.CFG['actions']['morph_levels'])
WO=tuple(['r-','r+','w-','w+','joint-','joint+','edge'])
def task_code(k,t,tag):
    return f"{k}_{int(t):04d}_{tag}"
def write_table(name,l):
    check(bool(l),'empty table')
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(l[0]));w.writeheader();w.writerows(l)

def build():
    hist=read(PREV/'frozen_policy.json')
    check(digest(hist['data'])==hist['sha256']=='852a55522e23d3bf8d84e54b80ff4a5834a23aee95f2fb870db10aa80f8eed05','stale labels')
    check(original.run_id()==hist['data']['protocol'] and model(15)['sha256']==PARENT_SHA,'baseline identity')
    check(str(ROOT)!=str(PREV) and not ROOT.is_relative_to(PREV),'output location')
    paths=[HERE/'protocol.py',HERE/'rollouts.py',c.BASE/'inputs/center17.yaml',c.BASE/'center17.py',c.BASE/'app/center_actors.py',Path(original.__file__),c.BASE/'adjacent17/common.py']
    return dict(protocol=RULE,physical=c.PIN,archive=META['id'],dependencies=META['physics']['sha256'],
        configuration=c.CFG,env=file_sha256(Path(sys.executable)),cases=digest(CASES),
        training_sources=hist['data']['cases'],hashes={str(p.relative_to(c.BASE)):file_sha256(p)for p in paths})
@lru_cache(None)
def identity():
    z=build()
    check(digest(z)==digest(read(ROOT/'protocol.json')),'collection source or configuration changed')
    return digest(z)
def initialize():
    src=c.source_identity(c.ROOT)
    check(src['commit']==c.PIN and src['source_clean'],'core drift')
    check(ca.runtime().oracle_enabled is False and ca.runtime().lookahead_guard is None,'runtime')
    check(not c.CFG['chain']['true_ocp_fallback'] and len(set(ca.runtime().db.candidates))==2091
          and c.config.load()==c.CFG,'wrong physical options')
    check(set(keys('fit')).isdisjoint(set(keys('dev')+keys('hold'))),'overlap')
    save(ROOT/'protocol.json',build())
    save(ROOT/'cohorts.json',CASES)
    print(identity())
def phase(t):
    return int(t>=400)+int(t>=800)
def state(env,actor,plans):
    """Called after the base request, before committing it. No access to future fields."""
    q=actor.decision_log[-1]
    t=int(env.t)
    check(t in TIMES and q['t']==t and q['retained']==plans[-1][1] and env.morph,'clock')
    p=phase(t)
    b=env.features(True)
    check(len(b)==19 and np.isfinite(b).all(),'invalid measurements')
    level=q['action']%6
    old=nearest_index(W,env.w_cur)
    prev=plans[-2][1][p]
    prev_u=plans[-2][1]
    r=actor.u[p]
    lo=max(actor.lo[p],prev-actor.delta[p]); hi=min(actor.hi[p],prev+actor.delta[p])
    check(lo-1e-12<=r<=hi+1e-12,'pre-existing correction outside admissible box')
    tr=env.chain_state['transition']
    cond=dict(t=t,phase=p,old_w=old,level=level,r=float(r),prev_r=prev,
              plan=list(q['retained']),previous=list(prev_u),onboard=list(map(float,b)),
              raw_w=q['continuous_w'],requested_w=q['requested_w'],raw_cl=q['continuous_cl'],
              cl_target=env.cl_t,delta=q['delta_cl'],r_cap=q['capped'][p],
              under_transition=bool(tr.active(env.t)),prior_action=int(q['action']),
              estimate_scale=float(np.clip(actor.learned.scale(env),*actor.learned.bounds)))
    acts=[]
    def add(label,change,dw):
        ratio=float(np.clip(r+change,lo,hi))
        if change and abs(ratio-r)<1e-10:return
        if not 0<=level+dw<len(W):return
        stop=t+12 if t in EDGES else min(t+48,408 if p==0 else 804 if p==1 else 1200)
        plan=dict(tag=label,r=ratio,dw=dw,start=t,end=stop)
        a,cl,cap=command(env,actor,plan)
        plan.update(initial_action=a,initial_cont_cl=cl,initial_cap=cap)
        acts.append(plan)
    if t in EDGES:
        if level!=old:
            add('edge',0,int(np.sign(old-level)))
    else:
        for d,s in [(-1,'-'),(1,'+')]:
            add('r'+s,d*RULE['r_step'],0)
            add('w'+s,0,d)
            add('joint'+s,d*RULE['r_step'],-1 if level else 1)
    check(len(acts)==len(set(a['tag']for a in acts)),'duplicate action')
    return dict(obs=cond,actions=acts)
def command(env,actor,plan):
    """Change the temporary reference. Reapply the q cap before every CL request."""
    q=actor.decision_log[-1];p=phase(env.t)
    check(plan['start']<=env.t<plan['end'] and p==phase(plan['start']),'illegal intervention span')
    u=actor.u.copy();u[p]=plan['r']
    capped=pc.cap_q_ratio(u,len(actor.phases)+1,env.k_rho(),actor.q_margin)
    cl,_=pc.planned_target(env,capped,actor.phases,'r')
    iw=q['action']%6+plan['dw']
    check(0<=iw<6 and capped[p]<=(1.-actor.q_margin)*env.k_rho()+1e-12,'unsafe cap')
    action=int(pc.action_to_target(env,cl,W[iw]))
    check(action%6==iw and 0<=action<len(CL)*len(W),'invalid mapping')
    return action,float(cl),float(capped[p])
def apply(env,actor,plan):
    q=actor.decision_log[-1]
    a,cl,cap=command(env,actor,plan)
    check('intervention' not in q,'repeated action')
    q.update(intervention=plan['tag'],base_action=q['action'],base_dcl=q['delta_cl'],base_w=q['requested_w'],
             executed_cont_cl=cl,executed_capped_r=cap,action=a,requested_w=W[a%6],delta_cl=CL[a//6])
    return a
def verify_roll(d,k):
    original.validate(d,CASES[k])
    ex=d['execution']
    old=d['cl0']
    for j,q in enumerate(d['requests']):
        old=float(np.clip(old+CL[q['action']//6],*c.CFG['actions']['cl_clip']))
        for a in ex[j*4:(j+1)*4]:
            check(abs(old-a['cl_target'])<1e-10 and W[q['action']%6]==a['requested_w'],'request/CL mismatch')
    check(d['row']['seed']==k and d['policy']==PARENT_SHA,'case or policy mismatch')
def close(env,actor,plans,k,kind,tic,cl0):
    d=original.finish(env,actor,plans,CASES[k],kind,tic)
    d.update(cl0=cl0,policy=PARENT_SHA)
    verify_roll(d,k)
    return d

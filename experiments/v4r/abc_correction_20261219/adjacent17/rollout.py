"""One-step residual policy. Intervene once at the first eligible correction. No hindsight timing."""
from .common import *
from copy import deepcopy
from target_rl.plan_evidence import snapshot_flight
from target_rl.joint_plan import nearest_index
import sys
W=tuple(c.CFG["actions"]["morph_levels"])
PROTOCOL=dict(schema="center17-adjacent/1",seed=17,parent=15,near=.02,
              start=48,epoch=48,hold=12,maximum_interventions=1,
              actions="keep or closest adjacent across boundary; preserve delta_CL and retained plan",
              train=120,holdout=40,dev=120,final_test=False,levels=W,
              reward="actual original G(alternative) minus actual original G(parent)",
              validation="Freeze before hold. Development is diagnostic even on rejection.",
              accept="On hold and dev separately: net positive hit count and return, no new failures or physical violations",
              model="5 tanh networks (12 hidden; 150 ridge-regularized backprop epochs); ridge control",
              decision="one-sided lower score mean minus ensemble population sd > 0.01, otherwise keep",
              fit_seeds=[17,23,31,41,53],oof_seed=1722,resample_seed=1723)
def identity():
    parts=[HERE/'common.py',HERE/'rollout.py',c.BASE/'center17.py',c.BASE/'app/center_actors.py']
    return dict(archive=META['id'],source=c.PIN,dependencies=META['physics']['sha256'],
                policy=model(15)["sha256"],protocol=PROTOCOL,
                code={x.name:file_sha256(x) for x in parts},python=file_sha256(Path(sys.executable)))

@lru_cache(None)
def run_id():
    m=identity()
    saved=read(OUT/"protocol.json")
    check(digest(m)==digest(saved),"Rollout or policy drift")
    return digest(m)

def setup():
    check(c.source_identity(c.ROOT)["commit"]==c.PIN and c.source_identity(c.ROOT)["source_clean"],"Wrong core")
    check(c.CFG==c.config.load() and not ca.runtime().oracle_enabled,"Configuration drift")
    check(len(set(ca.runtime().db.candidates))==2091 and ca.runtime().transition.duration==8,"Wrong simulation")
    save(OUT/"protocol.json",identity())
    print(run_id())

def neighbor(t,raw,code):
    """Only the adjacent level on the other side of the closest boundary is admissible."""
    i=code%len(W)
    check(0<=raw<=1 and nearest_index(W,raw)==i,"invalid original bin")
    if t<PROTOCOL['start'] or t%PROTOCOL['epoch']!=0:
        return None
    diff=raw-W[i]
    if abs(diff)<.1-PROTOCOL['near']-1e-12:
        return None
    alt=code+(1 if diff>0 else -1)
    check(alt//len(W)==code//len(W) and abs(alt-code)==1,"bad neighbor")
    return alt

def features(env,actor,q,alt):
    # Only current observations. In particular never use env.sc, field, terminal outcomes or teacher.
    # State is sampled after the scheduled plan update but before the 12 s request.
    b=env.features(True)
    sign=alt-q['action']
    check(len(b)==19 and sign in (-1,1),"feature schema")
    return [b[3],b[13],b[14],b[7],b[9],b[2],b[16],b[15],float(q['continuous_w']),
            q['continuous_w']-q['requested_w'],q['delta_cl'],float(sign),
            sign*b[13],sign*b[14],sign*(1.-b[3]),sign*(q['requested_w']-b[15])]

def clone(env):
    b=env.fork()
    b.log=deepcopy(env.log)
    check(b.execution_log is not env.execution_log and b.log is not env.log and b.est is not env.est
          and b.chain_state is not env.chain_state,"shared state")
    return b

def finish(env,actor,plans,case,kind,tic):
    sim=ca.runtime()
    r=ca.flight_result(env,time.perf_counter()-tic)
    r.update(case_id=case["case_id"],scenario_id=case["scenario_id"],stratum="0",method=kind)
    d=ca.json_value(dict(row=r,case=case,steps=env.log,plans=plans,requests=actor.decision_log,
        execution=env.execution_log,start_index=int(sim.start),certified_cl_values=list(map(float,sim.cl_actions))))
    validate(d,case)
    return d

def validate(d,case):
    check(d['case']==case,"case drift")
    evidence(d["row"],case)
    ca._check_requests(d,True)
    ca._check_steps(d,True,ca.runtime())
    check(len(d["plans"])==(len(d["steps"])+15)//16,"plan clock")

def override(actor,alt):
    q=actor.decision_log[-1]
    check(neighbor(q['t'],q['continuous_w'],q['action'])==alt,"unexpected action")
    q.update(unmodified_action=q["action"],unmodified_w=q["requested_w"],action=int(alt),requested_w=W[alt%6])

def snap(env,actor):
    # Full truth only in the integrity hash, never in features.
    z=snapshot_flight(env)
    return digest(dict(state=z,policy=actor.policy['sha256'],memory=actor.u.tolist(),
                       next_cycle=actor.next_cycle,cycles=actor.cycles))

def step(actor,env,plans):
    a=int(actor.action(env))
    if env.t%48==0:
        plans.append([env.t,actor.u.tolist()])
    return a

def tail(env,actor,plans,case,alt,kind):
    tic=time.perf_counter()
    if alt is not None:
        override(actor,alt)
    env.step(actor.decision_log[-1]['action'])
    while not env.done:
        env.step(step(actor,env,plans))
    return finish(env,actor,plans,case,kind,tic)

def simulate(k,branch=False,selector=None,shadow=False,noop_check=False):
    check(not (branch and selector is not None),"training and policy roles overlap")
    check(not branch or k in keys('fit'),"fit must not use holdout or development")
    case=CASES[k]
    c.clear()
    tic=time.perf_counter()
    env=ca.Flight(case,True)
    actor=ca.Student(env,model(15))
    plans=[]; event=None; separate=None
    while not env.done:
        a=step(actor,env,plans)
        q=actor.decision_log[-1]
        alt=neighbor(env.t,q['continuous_w'],a) if event is None else None
        if alt is not None:
            x=features(env,actor,q,alt)
            check(np.isfinite(x).all(),"nonfinite observations")
            event=dict(t=env.t,a=a,alt=alt,x=x,raw_w=q['continuous_w'],snapshot=snap(env,actor))
            if branch or noop_check:
                separate=(clone(env),deepcopy(actor),deepcopy(plans))
                check(event["snapshot"]==snap(*separate[:2]),"restart not identical")
            if selector is not None:
                decision=selector(x)
                event["decision"]=decision
                if decision["apply"] and not shadow:
                    override(actor,alt)
                    a=alt
        env.step(a)
    base=finish(env,actor,plans,case,'candidate' if selector and not shadow else 'frozen',tic)
    data=dict(k=k,event=event,flight=base,run=run_id())
    if separate is not None:
        check(event['snapshot']==snap(*separate[:2]),"parent mutated snapshot")
        if noop_check:
            c.clear()
            same=tail(clone(separate[0]),deepcopy(separate[1]),deepcopy(separate[2]),case,None,"noop")
            equivalence(base,same)
            data["noop"]=same
        if branch:
            c.clear()
            alt=tail(*separate,case,event['alt'],"adjacent")
            data.update(alternative=alt,advantage=alt['row']['G']-base['row']['G'])
    data["elapsed"]=time.perf_counter()-tic
    return data

def equivalence(a,b):
    for z in ['action','delta_cl','requested_w']:
        check([x[z] for x in a['requests']]==[x[z] for x in b['requests']],z)
    for z in ['certified_index','source','target','channel']:
        check([x[z] for x in a['execution']]==[x[z] for x in b['execution']],z)
    for z in ['hit','failure_category','physical_violation']:
        check(a['row'][z]==b['row'][z],z)
    for z in ['G','dD_km','dV_mps']:
        check(abs(a['row'][z]-b['row'][z])<1e-6,z)

def validate_pair(p,k):
    check(p["run"]==run_id() and k==p["k"] and k in keys("fit"),"identity")
    a=p['flight']; z=p['event']
    validate(a,CASES[k])
    check(('alternative' in p)==('advantage' in p)==(z is not None),"incomplete pair")
    if not z:
        return
    b=p['alternative']
    validate(b,CASES[k])
    j=int(z["t"]/12)
    check(b['requests'][:j]==a['requests'][:j] and b['execution'][:4*j]==a['execution'][:4*j]
          and a['steps'][:4*j]==b['steps'][:4*j] and a['plans'][:1+j//4]==b['plans'][:1+j//4],
          "prefix mismatch")
    check(b['requests'][j]['action']==z['alt']==neighbor(z['t'],z['raw_w'],z['a'])
          and a['requests'][j]['action']==z['a'] and b['requests'][j]['delta_cl']==a['requests'][j]['delta_cl']
          and sum("unmodified_action" in r for r in b["requests"])==1, "incorrect executed intervention")
    check(np.isfinite(p['advantage']) and abs(p['advantage']-(b['row']['G']-a['row']['G']))<1e-10,"bad label")
    if "noop" in p:
        equivalence(a,p["noop"])

def collect(k):
    path=OUT/"train"/f"{k}.json.gz"
    if path.exists():
        p=unpack(path)
    else:
        p=simulate(k,branch=True,noop_check=k in keys("fit")[:3])
        validate_pair(p,k)
        save(path,p)
    validate_pair(p,k)
    return p["flight"]["row"]["hit"],p.get("advantage"),round(p["elapsed"],2)

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="prepare":
        setup()
    elif mode=="sample":
        pool(keys("fit")[:3],collect,3)
    elif mode=="train":
        proof=[unpack(OUT/"train"/f"{k}.json.gz") for k in keys("fit")[:3]]
        check(any('noop'in z for z in proof),"Missing restart equivalence")
        pool(keys("fit"),collect)
    else:
        raise ValueError(mode)

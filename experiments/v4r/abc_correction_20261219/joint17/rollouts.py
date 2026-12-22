"""One parent per scenario. Branch from a complete in-memory clone. No replay of future actions."""
from .protocol import *
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
def normalized_snapshot(env,actor,plans):
    x=snapshot_flight(env)
    for key in ['wall_s','recording_wall_s']:
        x['evidence_stats'].pop(key,None)
    return digest(dict(physical=x,actor=actor.policy['sha256'],plans=plans,requests=actor.decision_log,
                       u=actor.u.tolist(),next=actor.next_cycle,cycles=actor.cycles))
def clone(env,actor,plans):
    return original.clone(env),deepcopy(actor),deepcopy(plans)
def ref(k):
    f=PREV/'train'/f'{k}.json.gz'
    check(k in keys("fit") and file_sha256(f)==read(ROOT/'protocol.json')['training_sources'][str(k)],'parent checksum')
    d=unpack(f)
    original.validate_pair(d,k)
    return d['flight']
def collect(k,fork_all=True):
    check(k in keys('fit'),'training only')
    tic=time.perf_counter()
    saved=ref(k)
    c.clear()
    env=ca.Flight(CASES[k],True)
    cl0=env.cl_t
    actor=ca.Student(env,model(15));plans=[];events=[];states={}
    while not env.done:
        action=original.step(actor,env,plans)
        if env.t in TIMES:
            evt=state(env,actor,plans)
            evt['fingerprint']=normalized_snapshot(env,actor,plans)
            events.append(evt)
            states[int(env.t)]=clone(env,actor,plans)
        env.step(action)
    d=close(env,actor,plans,k,'reference_replay',tic,cl0)
    original.equivalence(saved,d)
    check(saved['steps']==d['steps'] and saved['plans']==d['plans'] and saved['requests']==d['requests']
          and saved['execution']==d['execution'],'original v15 trajectory drift')
    check([e['obs']['t'] for e in events]==list(TIMES),'v15 parent did not reach all states')
    path=ROOT/'parents'/f'{k}.json.gz'
    parent=dict(run=identity(),k=k,base=d,events=events)
    if path.exists():
        old=unpack(path)
        check(old['run']==identity() and old['k']==k and old['events']==events and old['base']['steps']==d['steps'],'stale parent')
        original.equivalence(old['base'],d)
    else:save(path,parent)
    todo=[]
    for e in events:
        t=e['obs']['t']
        check(normalized_snapshot(*states[t])==e['fingerprint'],'cloned state changed')
        if k in PILOT and t in ({45312078:96,45312000:804,45312020:1104}[k],):
            todo.append((t,None,e))
        if fork_all:
            todo.extend((t,p,e)for p in e['actions'])
    # Collect the phase probes and short suffixes first; keep every outcome, including failures and zeros.
    todo.sort(key=lambda v:(v[1] is not None,v[0] not in EDGES,-v[0]))
    for t,plan,e in todo:
        tag=plan['tag'] if plan else 'noop'
        path=ROOT/'tails'/(task_code(k,t,tag)+'.json.gz')
        if path.exists():
            record=unpack(path)
        else:
            c.clear()
            st=time.perf_counter()
            env,actor,plans=clone(*states[t])
            check(normalized_snapshot(env,actor,plans)==e['fingerprint'],'branch clone')
            while not env.done:
                a=actor.decision_log[-1]['action'] if env.t==t else original.step(actor,env,plans)
                if plan and env.t<plan['end']:
                    a=apply(env,actor,plan)
                env.step(a)
            alt=close(env,actor,plans,k,'counterfactual' if plan else 'noop',st,cl0)
            record=dict(k=k,t=t,tag=tag,run=identity(),fingerprint=e['fingerprint'],plan=plan,
                        flight=alt,advantage=alt['row']['G']-d['row']['G'])
            validate(record,parent,e,plan)
            save(path,record)
        validate(record,parent,e,plan)
    return k,len(todo),round(time.perf_counter()-tic,1)

def validate(r,parent,e,p):
    k=parent['k'];t=e['obs']['t'];j=int(t/12)
    check(r['k']==k and r['run']==parent['run']==identity() and r['t']==t and r['plan']==p
          and r['tag']==(p['tag']if p else 'noop') and r['fingerprint']==e['fingerprint'],'wrong branch')
    a=parent['base'];b=r['flight']
    verify_roll(b,k)
    check(a['steps'][:4*j]==b['steps'][:4*j] and a['execution'][:4*j]==b['execution'][:4*j]
          and a['requests'][:j]==b['requests'][:j] and a['plans'][:j//4+1]==b['plans'][:j//4+1],
          'not paired at intervention')
    check(np.isfinite(r['advantage']) and abs(r['advantage']-(b['row']['G']-a['row']['G']))<1e-12,'incorrect G')
    if p is None:
        original.equivalence(a,b)
        check(a['steps']==b['steps'],'restart drift')
        if k==45312078:check(e['obs']['under_transition'],'expected active transition')
        return
    check(p in e['actions'] and b['requests'][j]['action']==p['initial_action'],'action unavailable')
    check(b['requests'][j]['base_action']==a['requests'][j]['action'],'different original command')
    for q in b['requests']:
        active=t<=q['t']<p['end']
        check(('intervention' in q)==active,'unexpected policy span')
        if active:
            check(q['intervention']==p['tag'] and q['action']%6-q['base_action']%6==p['dw']
                  and q['executed_capped_r']<=p['r']+1e-12,'misapplied residual')

def paths(k):
    return ROOT/'parents'/f'{k}.json.gz'
def done(k):
    return ROOT/'resolved'/f'{k}.json'
def job(k):
    if done(k).exists():
        d=read(done(k))
        check(d['run']==identity() and d['parent']==file_sha256(paths(k)) and d['k']==k
              and all(file_sha256(ROOT/'tails'/n)==s for n,s in d['files'].items()),'bad resume')
        return k,len(d['files']),'cached'
    result=collect(k)
    files={p.name:file_sha256(p)for p in (ROOT/'tails').glob(f"{k}_*.json.gz")}
    check(len(files)==result[1],'wrong file count')
    save(done(k),dict(k=k,run=identity(),parent=file_sha256(paths(k)),files=files))
    return result

def run_list(ids,func,n=6):
    clock=time.perf_counter()
    check(len(ids)==len(set(ids)) and ids,'empty or repeated job')
    with ProcessPoolExecutor(max_workers=min(n,len(ids)),mp_context=get_context("spawn")) as pool:
        fut={pool.submit(func,k):k for k in ids}
        try:
            for j,f in enumerate(as_completed(fut),1):
                z=f.result()
                print(j,len(ids),round(time.perf_counter()-clock,2),z,flush=True)
        except BaseException:
            for f in fut:f.cancel()
            raise

def probe(k):
    return collect(k,False)
def main():
    mode=sys.argv[1]
    if mode=='init':
        initialize()
    elif mode=='probe':
        initialize()
        run_list(PILOT,probe)
    elif mode=='train':
        initialize()
        for k in PILOT:
            parent=unpack(paths(k))
            name=next((ROOT/'tails').glob(f"{k}_*_noop.json.gz"))
            z=unpack(name)
            validate(z,parent,next(e for e in parent['events'] if e['obs']['t']==z['t']),None)
        ids=list(keys("fit"))
        np.random.default_rng(2317).shuffle(ids)
        run_list(ids,job)
    else:raise ValueError(mode)
if __name__=='__main__':main()

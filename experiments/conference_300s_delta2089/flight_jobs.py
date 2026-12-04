"""All labels and evaluations execute the unchanged certified physical chain."""
from copy import deepcopy
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback
import uuid
import numpy as np
from certified_flight import build_flight, OracleRequired
from certified_flight.serialization import clean
from certified_flight.state import capture_state
from experiments.conference_300s_retrain.policy_stage import outcome_category
from . import common
from .incremental_policy import IncrementalPolicy, features, select_increment, FEATURE_DEFINITION

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def bind(p,value):common.bind_identity(p,clean(value))

def fork_with_evidence(certifier, folder):
    """Keep the exact fork, rebinding only output callbacks captured by closures.

    Python deepcopy does not copy function closures. Without rebinding, an
    oracle fallback in either suffix would write into the parent's oracle path.
    """
    branch = certifier.fork(folder)
    folder = Path(folder)
    def event_sink(event):
        common.write_json(folder/'oracle'/f"a{event['attempt']:06d}"/'event.json', clean(event))
    def artifact_sink(event, head, plan, arrays):
        target = folder/'oracle'/f"a{event['attempt']:06d}"/head
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target/'solver_plan.npz', alpha=plan.alpha, times=plan.times, x=plan.x,
                            dual_x=plan.dual.get('x', []), dual_g=plan.dual.get('g', []))
        for dt, values in arrays.items():
            np.savez_compressed(target/f'audit_dt{dt}.npz',
                                **{k: values[k] for k in ('x', 'samples', 'alpha', 'times')})
    branch.env.event_sink = event_sink
    branch.env.artifact_sink = artifact_sink
    return branch

def fly(certifier,policy,until=None):
    env=certifier.env
    path=Path(certifier.folder).parent/'steps.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    G,stop,steps,changes,violations=0.,None,0,0,0
    channels=Counter()
    tick=time.perf_counter()
    with path.open('a',encoding='utf-8',newline='\n') as stream:
        while until is None or env.t<until-1e-9:
            pref=policy.preference()
            pool=certifier.pool(pref)
            if not pool['mask'].any():
                stop='NEXT_STATE_NOT_CERTIFIED';break
            action=int(np.argmax(np.where(pool['mask'],pref,-np.inf)))
            try: reward,done,info=certifier.commit(pool,action)
            except OracleRequired as exc:
                stop='EXECUTION_REFUSED:'+exc.reason;break
            if info['source_geometry'] in common.EXCLUDED or info['target_geometry'] in common.EXCLUDED:
                raise RuntimeError('Excluded geometry entered the real execution chain')
            G+=float(reward);steps+=1
            changes+=bool(info['transition_started'])
            channels[info['channel']]+=1
            margins=info.get('execution_audit_margins',{})
            violation=(any(v is not None and v < -1e-7 for v in margins.values()) or info.get('outcome')=='CONSTRAINT_VIOLATION')
            violations+=int(violation)
            row=dict(t_end_s=float(env.t),state_end=np.asarray(env.x).tolist(),action=action,
                     requested_action=int(np.argmax(pref)),reward=float(reward),outcome=env.last_outcome,
                     incremental_decision=deepcopy(policy.last_decision),info=info)
            stream.write(json.dumps(clean(row),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()
            if done:stop='DONE';break
    result=dict(G=G,stop=stop,t_end_s=float(env.t),range_km=float(env.x[3]/1000),steps=steps,
        terminal_state=np.asarray(env.x).tolist(),terminal_outcome=env.last_outcome,
        category=outcome_category(stop,env.last_outcome),
        completed=stop=='DONE' and env.last_outcome=='SUCCESS' and abs(env.t-300)<1e-6,
        physical_violation_records=violations,geometry_changes=changes,channels=dict(channels),
        schedule=policy.decisions,wall_s=time.perf_counter()-tick,final_policy_memory=policy.memory())
    if stop is not None and not result['completed']:
        common.write_json(path.parent/'failure.json',dict(stop=stop,state=capture_state(env),policy=policy.memory()))
    return result

def worker(job):
    folder=Path(job['folder']);folder.mkdir(parents=True,exist_ok=True)
    ident={k:v for k,v in job.items() if k!='folder'}
    bind(folder/'identity.json',ident)
    receipt=folder/'COMPLETE.json'
    if receipt.exists():
        saved=load(receipt)
        if saved['identity_sha256']!=common.canonical_hash(clean(ident)):
            raise ValueError('Job identity mismatch')
        for rel,h in saved['files'].items():
            if common.sha256(folder/rel)!=h:raise ValueError('Job evidence changed: '+rel)
        return load(folder/'result.json')
    if (folder/'error.json').exists():raise RuntimeError('Prior engineering failure; no automatic retry')
    # Preserve interrupted attempts without mixing trajectories.
    for name in ('run','prefix','baseline','alternative','branch_state.json','result.json'):
        p=folder/name
        if p.exists():
            dest=folder/'attempts'/uuid.uuid4().hex/name
            dest.parent.mkdir(parents=True,exist_ok=True);p.rename(dest)
    tick=time.perf_counter()
    try:
        offset=tuple(job.get('offset',(0.,0.)))
        path=folder/('prefix' if job['kind']=='pair' else 'run')
        env,certifier=build_flight(path,'delta2089',initial_offset=offset,config=job['config'])
        policy=IncrementalPolicy(job['chain'],env)
        if job['kind']=='pair':
            t=float(job['time']);delta=int(job['delta'])
            prefix=fly(certifier,policy,until=t)
            if prefix['stop'] is not None or abs(env.t-t)>1e-8:
                raise RuntimeError('Accepted parent could not reproduce a sampled decision state')
            f=features(env,policy.command_index).tolist()
            base_action=select_increment(job['chain'],np.array(f))
            snapshot=dict(physical=capture_state(env),policy=policy.memory(),features=f,
                          parent_policy_sha256=common.canonical_hash(job['chain']),
                          copying='Certifier.fork deep-copies environment, controller, certifier and caches; only pure plant/database shared')
            bind(folder/'branch_state.json',snapshot)
            base=fork_with_evidence(certifier,folder/'baseline')
            baseline_policy=IncrementalPolicy(job['chain'],base.env,memory=policy.memory())
            baseline=fly(base,baseline_policy)
            if not baseline['completed'] or baseline['physical_violation_records']:
                raise RuntimeError('Accepted parent baseline continuation failed; pairing rejected')
            if delta==base_action:
                alternative=deepcopy(baseline)
                alias='identical parent incremental action; exact baseline reuse'
            else:
                alt=fork_with_evidence(certifier,folder/'alternative')
                alt_policy=IncrementalPolicy(job['chain'],alt.env,memory=policy.memory(),override=(t,delta))
                assert capture_state(alt.env)==snapshot['physical'] and alt_policy.memory()==snapshot['policy']
                alternative=fly(alt,alt_policy)
                alias=None
            result=dict(t=t,action=delta,base_action=base_action,features=f,
                advantage=alternative['G']-baseline['G'],baseline=baseline,alternative=alternative,
                prefix_G=prefix['G'],snapshot_sha256=common.canonical_hash(snapshot),
                valid_for_learning=True,alternative_completed=alternative['completed'],alias=alias)
        else:
            result=fly(certifier,policy)
        result['job_wall_s']=time.perf_counter()-tick
        common.write_json(folder/'result.json',clean(result))
        files={p.relative_to(folder).as_posix():common.sha256(p) for p in folder.rglob('*')
               if p.is_file() and 'attempts' not in p.parts and p.name not in ('COMPLETE.json',)}
        common.write_json(receipt,dict(identity_sha256=common.canonical_hash(clean(ident)),files=files))
        return result
    except BaseException:
        common.write_json(folder/'error.json',dict(traceback=traceback.format_exc(),wall_s=time.perf_counter()-tick))
        raise

def run_jobs(jobs,workers):
    if not jobs:return []
    with mp.get_context('spawn').Pool(min(workers,len(jobs))) as pool:
        return list(pool.imap(worker,jobs,chunksize=1))

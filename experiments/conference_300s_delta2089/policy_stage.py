"""Fresh incremental-CL PI, full certified labels, then immutable generalization."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from experiments.conference_300s_delta2089 import common,ensemble
from experiments.conference_300s_delta2089.incremental_policy import FEATURE_DEFINITION,INCREMENTS
from experiments.conference_300s_delta2089.flight_jobs import run_jobs,load,bind
from rollout_improvement.training import state_times,margin_grid,stop_reason
from experiments.conference_300s_retrain.policy_stage import validate_scenarios

SEEDS=(17,23,41,59,83,97,101)
MODES=('morph',)

def context(protocol_path,scenarios_path,model):
    protocol=load(protocol_path)
    frozen=load(Path(__file__).with_name('protocol.json'))
    if protocol!=frozen:raise ValueError('Protocol differs from frozen incremental experiment')
    if tuple(protocol['seeds'])!=SEEDS or tuple(protocol['modes'])!=MODES:
        raise ValueError('Seed/mode matrix changed')
    q=load(Path(model).parent/'qualification/AB_metrics.json')
    if not all(q.get(k) is True for k in ('qualification_passed','P1_physical_gate_passed','accuracy_gate_passed')):
        raise ValueError('Fresh proxy did not qualify')
    if q['model_sha256']!=common.sha256(model):raise ValueError('Qualification model changed')
    cfg=common.runtime(model)
    identity=common.identity(protocol_path,scenarios_path,model,cfg)
    return protocol,cfg,identity

def job(folder,kind,chain,cfg,identity,**extra):
    return dict(folder=str(folder),kind=kind,chain=chain,config=cfg,experiment=identity,
                features=FEATURE_DEFINITION,**extra)

def smoke(protocol_path,scenarios_path,model,out,workers):
    protocol,cfg,ident=context(protocol_path,scenarios_path,model)
    result=run_jobs([job(Path(out)/'smoke/morph','flight',[],cfg,ident)],1)[0]
    receipt=dict(status='COMPLETE' if result['completed'] and not result['physical_violation_records'] else 'FAILED',
                 experiment_sha256=common.canonical_hash(ident),result=result,
                 receipt_sha256=common.sha256(Path(out)/'smoke/morph/COMPLETE.json'))
    bind(Path(out)/'SMOKE.json',receipt)
    if receipt['status']!='COMPLETE':raise RuntimeError('Certified full smoke failed; RL not started')
    print('SMOKE',result['range_km'],result['geometry_changes'],flush=True)

def validate_coverage(rows,times):
    for t in times:
        group=[r for r in rows if r['t']==t]
        if len(group)!=5 or {r['action'] for r in group}!=set(range(5)):
            raise ValueError('Incomplete incremental-action labels')
        if len({r['snapshot_sha256'] for r in group})!=1:
            raise ValueError('Repeated parent prefixes reached different exact physical/controller states')
        if len({r['base_action'] for r in group})!=1:raise ValueError('Parent action mismatch')
        if max(r['baseline']['G'] for r in group)-min(r['baseline']['G'] for r in group)>1e-12:
            raise ValueError('Paired parent baselines disagree; timing/nondeterminism requires review')

def train_one(protocol_path,scenarios_path,model,out,seed,mode,workers):
    protocol,cfg,ident=context(protocol_path,scenarios_path,model)
    if seed not in SEEDS or mode!='morph':raise ValueError('Undeclared run')
    spec=protocol['training'];out=Path(out)
    sm=load(out/'SMOKE.json')
    if sm['status']!='COMPLETE' or sm['experiment_sha256']!=common.canonical_hash(ident):
        raise ValueError('Smoke identity mismatch')
    if sm['receipt_sha256']!=common.sha256(out/'smoke/morph/COMPLETE.json'):
        raise ValueError('Smoke evidence changed')
    run=out/'train'/f'morph_s{seed}';run.mkdir(parents=True,exist_ok=True)
    bound=dict(experiment=ident,seed=seed,mode=mode,training=spec,features=FEATURE_DEFINITION)
    bind(run/'identity.json',bound)
    receipt=run/'TRAIN_COMPLETE.json'
    statepath=run/'state.json'
    if receipt.exists():
        done=load(receipt)
        if done['state_sha256']!=common.sha256(statepath) or done['identity_sha256']!=common.canonical_hash(bound):
            raise ValueError('Completed training state mismatch')
        return done
    if (run/'error.json').exists():raise RuntimeError('Prior engineering failure; no automatic retry')
    st=load(statepath) if statepath.exists() else dict(seed=seed,iteration=0,policy_version=0,chain=[],G=None,
        labels_current=[],label_archive=[],history=[],mission_s=300.,converged=None)
    if statepath.exists():
        check=load(run/'checkpoints'/f"state_{st['iteration']:06d}.json")
        if check!=dict(identity_sha256=common.canonical_hash(bound),state=st):raise ValueError('Checkpoint mismatch')
    tick=time.perf_counter()
    try:
        if st['G'] is None:
            initial=run_jobs([job(run/'initial','flight',[],cfg,ident)],1)[0]
            if not initial['completed'] or initial['physical_violation_records']:raise RuntimeError('Initial policy failed')
            st['G'],st['initial_range_km']=initial['G'],initial['range_km']
        while st['iteration']<spec['iterations'] and not st['converged']:
            i=st['iteration'];idir=run/f'iter_{i:03d}';idir.mkdir(exist_ok=True)
            start=time.perf_counter()
            bind(idir/'identity.json',dict(training_identity_sha256=common.canonical_hash(bound),iteration=i,
                parent_chain_sha256=common.canonical_hash(st['chain']),parent_G=st['G']))
            times=state_times(i,spec['states'],spec['stride'],300.)
            jobs=[job(idir/f'branch_t{int(t):04d}_d{a}','pair',st['chain'],cfg,ident,time=t,delta=a)
                  for t in times for a in range(5)]
            # Early decision states have longer continuations and go first.
            rows=run_jobs(jobs,workers)
            validate_coverage(rows,times)
            labels=[dict(features=r['features'],t=r['t'],action=r['action'],base_action=r['base_action'],
                         advantage=r['advantage'],v=st['policy_version'],alternative_completed=r['alternative_completed']) for r in rows]
            common.write_json(idir/'labels.json',dict(rows=rows,labels=labels,coverage='5/5 at every state'))
            st['labels_current']+=labels;st['label_archive']+=labels
            kept,weights=ensemble.retained_labels(st['label_archive'],st['policy_version'],spec['label_keep'],spec['label_decay'])
            st['label_archive']=kept
            branch_wall=time.perf_counter()-start
            previous_check=ensemble.prediction_check(st.get('check_members'),labels,spec['min_advantage'])
            fit_start=time.perf_counter()
            members,fit=ensemble.fit_ensemble(kept,seed*1000+i,weights,hidden=tuple(spec['hidden']))
            fit_wall=time.perf_counter()-fit_start
            st['check_members']=members
            label_times=sorted({r['t'] for r in kept})
            margins=margin_grid(spec['candidates'])
            chains=[st['chain']+[dict(kind='model',members=members,margin=m,iteration=i,
                                    times=label_times,window=spec['window'])] for m in margins]
            candidate_start=time.perf_counter()
            candidates=run_jobs([job(idir/f'candidate_m{m:g}','flight',chain,cfg,ident)
                                 for m,chain in zip(margins,chains)],workers)
            good=[j for j,r in enumerate(candidates) if r['completed'] and not r['physical_violation_records']]
            best=max(good,key=lambda j:candidates[j]['G']) if good else None
            accepted=best is not None and candidates[best]['G']>st['G']+1e-9
            rec=dict(iteration=i,labels=len(labels),positive_pairs=sum(r['advantage']>spec['min_advantage'] for r in labels),
                invalid=sum(not r['alternative_completed'] for r in rows),G_before=st['G'],accepted=accepted,
                prediction_check=previous_check,fit=fit,
                candidates=[dict(margin=m,**{k:r[k] for k in ('G','range_km','completed','category','geometry_changes','physical_violation_records')})
                            for m,r in zip(margins,candidates)],
                wall_s=dict(branch=branch_wall,fit=fit_wall,candidates=time.perf_counter()-candidate_start,total=time.perf_counter()-start))
            if accepted:
                st['chain'],st['G']=chains[best],candidates[best]['G']
                st['policy_version']+=1;st['labels_current']=[]
                rec.update(accepted_margin=margins[best],range_km=candidates[best]['range_km'],geometry_changes=candidates[best]['geometry_changes'])
            st['history'].append(rec);st['iteration']=i+1
            reason=stop_reason(st['history'],spec['patience'])
            if reason:st['converged']=dict(reason=reason,iteration=i,
                unrealized_positive_labels=sum(r['advantage']>spec['min_advantage'] for r in st['labels_current']))
            common.write_json(idir/'iteration_summary.json',rec)
            common.write_json(run/'checkpoints'/f"state_{st['iteration']:06d}.json",
                              dict(identity_sha256=common.canonical_hash(bound),state=st))
            common.write_json(statepath,st)
            print('ITER',i,'accepted',accepted,'G',st['G'],'positive',rec['positive_pairs'],
                  'failed_branches',rec['invalid'],'seconds',round(rec['wall_s']['total'],2),flush=True)
        done=dict(status='COMPLETE',seed=seed,mode=mode,iteration=st['iteration'],
                  accepted_iterations=sum(r['accepted'] for r in st['history']),
                  reason=st['converged']['reason'] if st['converged'] else 'iteration_cap',
                  state_sha256=common.sha256(statepath),identity_sha256=common.canonical_hash(bound),
                  invocation_wall_s=time.perf_counter()-tick)
        bind(receipt,done)
        return done
    except BaseException:
        common.write_json(run/'error.json',dict(iteration=st['iteration'],traceback=traceback.format_exc()))
        raise

def freeze(protocol_path,scenarios_path,model,out):
    protocol,cfg,ident=context(protocol_path,scenarios_path,model);out=Path(out)
    manifest=dict(protocol_sha256=common.sha256(protocol_path),scenarios_sha256=common.sha256(scenarios_path),
                  model_sha256=common.sha256(model),features=FEATURE_DEFINITION,policies=[])
    for seed in SEEDS:
        run=out/'train'/f'morph_s{seed}';st=load(run/'state.json');receipt=load(run/'TRAIN_COMPLETE.json')
        bound=load(run/'identity.json')
        if receipt['state_sha256']!=common.sha256(run/'state.json') or receipt['identity_sha256']!=common.canonical_hash(bound):
            raise ValueError('Training receipt mismatch')
        if bound['experiment']!=ident or (not st['converged'] and st['iteration']!=protocol['training']['iterations']):
            raise ValueError('Cannot freeze unfinished or different training')
        bundle=dict(schema='incremental-CL-frozen/1',seed=seed,mode='morph',chain=st['chain'],features=FEATURE_DEFINITION,
                    experiment=ident,iteration=st['iteration'],accepted_iterations=receipt['accepted_iterations'],
                    stop_reason=receipt['reason'],training_state_sha256=receipt['state_sha256'])
        path=out/'frozen'/f'morph_s{seed}.json';bind(path,bundle)
        manifest['policies'].append(dict(seed=seed,path=path.relative_to(out).as_posix(),sha256=common.sha256(path)))
    bind(out/'FROZEN.json',manifest)

def evaluate(protocol_path,scenarios_path,model,out,workers):
    protocol,cfg,ident=context(protocol_path,scenarios_path,model);out=Path(out)
    frozen=load(out/'FROZEN.json');fhash=common.sha256(out/'FROZEN.json')
    for key,path in [('protocol',protocol_path),('scenarios',scenarios_path),('model',model)]:
        if frozen[key+'_sha256']!=common.sha256(path):raise ValueError('Frozen input changed')
    if {r['seed'] for r in frozen['policies']}!=set(SEEDS):raise ValueError('Incomplete frozen seed matrix')
    cases=[];jobs=[]
    scenarios=validate_scenarios(scenarios_path)
    for item in frozen['policies']:
        path=out/item['path']
        if common.sha256(path)!=item['sha256']:raise ValueError('Frozen weights changed')
        bundle=load(path)
        if bundle['experiment']!=ident or bundle['features']!=FEATURE_DEFINITION:raise ValueError('Frozen model identity changed')
        for scenario in scenarios:
            cases.append(dict(seed=item['seed'],mode='morph',scenario=scenario))
            jobs.append(job(out/'evaluation'/f"morph_s{item['seed']}"/scenario['scenario_id'],'flight',bundle['chain'],cfg,ident,
                offset=[scenario['offset_h_m'],scenario['offset_V_mps']],frozen_manifest_sha256=fhash,
                policy_sha256=item['sha256'],scenario=scenario))
    results=run_jobs(jobs,workers)
    if common.sha256(out/'FROZEN.json')!=fhash:raise ValueError('Frozen manifest changed during evaluation')
    for item in frozen['policies']:
        if common.sha256(out/item['path'])!=item['sha256']:raise ValueError('Frozen policy changed during evaluation')
    common.write_json(out/'GENERALIZATION.json',dict(expected=len(jobs),recorded=len(results),
        completed=sum(r['completed'] for r in results),cases=[dict(case,**r) for case,r in zip(cases,results)],
        frozen_manifest_sha256=fhash,selection_used_test_results=False,
        scope='nominal plus 40 held-out initial h/V states per seed; no new comparison arms'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('smoke','train','freeze','evaluate'))
    for name in ('protocol','scenarios','model','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=24);p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--mode',choices=MODES,default='morph');a=p.parse_args()
    if not 1<=a.workers<=48:p.error('Workers must be 1..48')
    args=(a.protocol,a.scenarios,a.model,a.out)
    if a.command=='smoke':smoke(*args,a.workers)
    elif a.command=='train':train_one(*args,a.seed,a.mode,a.workers)
    elif a.command=='freeze':freeze(*args)
    else:evaluate(*args,a.workers)

if __name__=='__main__':main()

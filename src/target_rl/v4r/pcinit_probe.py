"""A bounded all-action diagnostic on training scenarios; no fitting or test opening."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time


def select_cases(cases, spec):
    import numpy as np
    groups=sorted({r['scenario_id'] for r in cases})
    selected=set(np.random.default_rng(spec['probe_seed']).permutation(groups)
                 [:spec['probe_scenario_count']].tolist())
    return sorted([r for r in cases if r['scenario_id'] in selected],key=lambda r:r['case_id'])


def summarize(labels, planned, parent):
    import numpy as np
    states=defaultdict(list)
    for row in labels:
        states[(row['case_id'],row['t'])].append(row)
    state_rows=[]
    expected=set(range(len(parent.manifest['action_manifest'])))
    for (case,t),rows in sorted(states.items()):
        if len(rows)!=len(expected) or {r['action_id'] for r in rows}!=expected:
            raise RuntimeError('Opportunity diagnostic has an incomplete action table')
        base=rows[0]['baseline']
        if any(r['baseline']!=base for r in rows):
            raise RuntimeError('Opportunity diagnostic paired baseline mismatch')
        parent_id=rows[0]['baseline_action_id']
        if any(r['baseline_action_id']!=parent_id for r in rows):
            raise RuntimeError('Opportunity diagnostic parent action mismatch')
        if abs(next(r['advantage'] for r in rows if r['action_id']==parent_id))>1e-10:
            raise RuntimeError('Nonzero parent-action diagnostic label')
        best=max(rows,key=lambda r:(r['candidate']['G'],-r['action_id']))
        viable=[r for r in rows if r['candidate']['failure_category'] in ('COMPLETED_HIT','COMPLETED_MISS')]
        safe_best=max(viable,key=lambda r:(r['candidate']['G'],-r['action_id'])) if viable else None
        state_rows.append(dict(case_id=case,t=t,scenario_id=rows[0]['scenario_id'],baseline=base,
             best_action=best['action_id'],best_advantage=best['advantage'],best_candidate=best['candidate'],
             completed_best_action=None if safe_best is None else safe_best['action_id'],
             completed_best_advantage=None if safe_best is None else safe_best['advantage'],
             hit_available=any(r['candidate']['hit'] for r in rows),
             category_counts=dict(Counter(r['candidate']['failure_category'] for r in rows)),
             positive=sum(r['advantage']>1e-12 for r in rows),
             negative=sum(r['advantage']<-1e-12 for r in rows),
             zero=sum(abs(r['advantage'])<=1e-12 for r in rows)))
    by_time={}
    for t in planned:
        rows=[r for r in state_rows if r['t']==t]
        by_time[str(t)]=dict(reached_states=len(rows),baseline_hits=sum(r['baseline']['hit'] for r in rows),
            states_with_hit_available=sum(r['hit_available'] for r in rows),
            states_with_positive_completed_alternative=sum(r['completed_best_advantage'] is not None and
                 r['completed_best_advantage']>1e-12 for r in rows),
            mean_measured_best_advantage=float(np.mean([r['best_advantage'] for r in rows])) if rows else None,
            best_action_counts=dict(Counter(str(r['best_action']) for r in rows)))
    return dict(by_time=by_time,states=state_rows,
                category_counts=dict(Counter(r['candidate']['failure_category'] for r in labels)),
                label_count=len(labels),
                note='Training-only per-state measured opportunity, not a learned or joint closed-loop policy; do not add gains across clocks.')


def run(out, cfg, workers):
    from target_rl.joint_experiment import execution_lock
    from target_rl.plan_identity import _write_once,content_hash,verify_identity,IdentityMismatch
    from . import runner as R
    from .contracts import validate,split_manifest
    from .profiles import is_pcinit
    from .rollout import initial_parent
    from .store import V4RStore
    from .resources import limits
    validate(cfg)
    if not is_pcinit(cfg):raise ValueError('PC-init probe needs its frozen profile')
    manifest=R._read(out/'identity.json');verify_identity(manifest)
    splits=split_manifest(cfg)
    current=R.make_identity(cfg,splits,manifest['resources'])
    if current['id']!=manifest['id']:raise IdentityMismatch('Source/config/assets/resources changed before probe')
    if workers!=manifest['resources']['workers'] or workers>limits(out,workers)['effective_cpu_limit']:
        raise RuntimeError('Diagnostic workers differ from frozen available allocation')
    engineering=R._stage(out,'engineering',manifest['id'])
    calibration=R._stage(out,'benchmark',manifest['id'])
    if engineering is None or calibration is None or engineering.get('pc_continuation',{}).get('status')!='PASS':
        raise RuntimeError('Complete engineering and target-machine benchmark required before physical probe')
    folder=out/'pcinit_probe';folder.mkdir(exist_ok=True)
    if (folder/'error.json').exists():
        raise RuntimeError('Prior diagnostic error exists; preserve and review, never silently retry')
    parent=initial_parent(cfg,True,manifest['id'])
    cases=select_cases(splits['splits']['train'],cfg['v4r']['pcinit'])
    times=list(map(float,cfg['v4r']['pcinit']['probe_times_s']))
    schedule=dict(schema='v4r-pcinit-probe-schedule/1',experiment_id=manifest['id'],
                  parent_policy_hash=parent.identity,cases=cases,times=times,
                  planned_states=len(cases)*len(times),actions=len(parent.manifest['action_manifest']),
                  fitting=False,acceptance_opened=False,independent_test_opened=False)
    schedule['sha256']=content_hash(schedule)
    budget=R.Budget(out,wall_hours=manifest['resources']['day_budget']['wall_hours'])
    budget.set_worker_memory_guard(calibration['measured_worker_peak_bytes'],workers)
    with execution_lock(out):
        _write_once(folder/'schedule.json',schedule)
        started=time.monotonic()
        try:
            saved=R._stage(out,'pcinit_probe',manifest['id'])
            if saved is None:
                work=R._label_batch(folder,manifest,cfg,parent,cases,times,workers,budget)
                _write_once(folder/'label_work.json',work)
            else:
                work=R._read(folder/'label_work.json')
            allowed=[(r['case_id'],r['t']) for r in work['reached']]
            labels=V4RStore(folder,manifest,cfg,True).labels_for_parent(parent,compact=True,allowed_states=allowed)
            _write_once(folder/'compact_labels.json',labels)
            analysis=summarize(labels,times,parent)
            analysis.update(schedule_sha256=schedule['sha256'],work=work,
                compact_labels_sha256=content_hash(labels),status='PROBE_COMPLETE_REVIEW_REQUIRED',
                independent_test_opened=False,networks_fitted=0)
            _write_once(folder/'opportunity.json',analysis)
            result=dict(status=analysis['status'],opportunity_sha256=content_hash(analysis),
                        labels=len(labels),planned_states=schedule['planned_states'])
            if saved is None:R._write_stage(out,'pcinit_probe',manifest['id'],result)
            elif saved!=result:raise IdentityMismatch('Completed diagnostic changed')
            return dict(**result,by_time=analysis['by_time'])
        except Exception as exc:
            _write_once(folder/'error.json',dict(type=type(exc).__name__,message=str(exc),experiment_id=manifest['id']))
            raise
        finally:
            budget.checkpoint()
            import uuid
            _write_once(folder/'timing'/(uuid.uuid4().hex+'.json'),dict(wall_s=time.monotonic()-started))


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--workers',type=int,default=48)
    args=parser.parse_args()
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['TARGET_RL_CONFIG']='configs/v4r_pcinit_no_lookahead.yaml'
    from target_rl import config
    from .identity import normalize_runtime_environment
    cfg=config.load();normalize_runtime_environment(cfg)
    print(json.dumps(run(Path(args.out).resolve(),cfg,args.workers),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

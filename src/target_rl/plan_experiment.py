"""Auditable plan feasibility runner, using offline_plan's frozen 16 plans.

The fast model is used only by the existing guidance predictor. Every outcome
here comes from RecordedChainFlight, which observes the original certified chain.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time
import traceback
import uuid

from . import config
from . import offline_plan as P
from .plan_identity import (PlanStore, build_experiment_identity, content_hash,
                            file_sha256, snapshot_hash, _write_once)
from .util import load_json, save_json

EXPERIMENT = 'experiments/plan_feasibility_20261201'
DEFAULT_CONFIG = 'configs/plan_feasibility_20261201.yaml'
SEEDS = (0, 1, 2, 3, 4)


def now():
    return datetime.now(timezone.utc).isoformat()


def out_dir():
    return config.runs_dir()/'plan'


def _init_worker():
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'


def _attempt(folder, stem):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return folder/(stem+'_'+uuid.uuid4().hex[:12]+'.jsonl.gz')


def _store():
    return PlanStore(out_dir()/'store', load_json(out_dir()/'identity.json'))


def prepare(workers):
    """Bind the published region; do not regenerate or change task targets."""
    from .region import training_cases, v2_cases
    from .train import case_to_json
    from . import plan_learning
    root = config.ROOT
    cfg = config.load()
    old = config.load(root/'configs/v4e.yaml')
    candidate = json.loads(json.dumps(cfg))
    candidate['experiment']['tag'] = old['experiment']['tag']
    if candidate != old:
        raise ValueError('Physical/research configuration differs from v4e beyond output tag')
    region = load_json(root/EXPERIMENT/'inputs/region.json')
    _write_once(config.region_path(), region)
    train = [case_to_json(c) for c in training_cases(region=region)]
    acceptance = [case_to_json(c) for c in v2_cases('accept', region=region)]
    assert len(train) == len(acceptance) == 32
    assert set(c['scenario']['seed'] for c in train).isdisjoint(c['scenario']['seed'] for c in acceptance)
    protocol = dict(version='V4P/1', times=P.PLAN_TIMES, base=P.BASE, seeds=SEEDS,
                    outer_folds=4, inner_folds=3, targets=['G','S'],
                    label_continuation='selected plan feedback through 1200s',
                    deployment='reselect at 0,300,600,900s',
                    region_source='certified-v4d-results-20261129',
                    incomplete='explicit record, never fabricate reward or silently drop')
    manifest = build_experiment_identity(cfg, P.PLANS, train, acceptance, protocol=protocol,
        resources=dict(workers=workers, physical_cores=6, logical_cores=os.cpu_count(),
                       ram_gib=16, platform=platform.platform()),
        extra_paths=[EXPERIMENT, 'requirements-plan.txt'])
    if manifest['dependencies']['geometry_count'] != 2091 or manifest['dependencies']['candidate_count'] != 96:
        raise ValueError('Wrong aerodynamic library/candidate set')
    _write_once(out_dir()/'identity.json', manifest)
    _write_once(out_dir()/'cases.json', dict(training=train, acceptance=acceptance))
    PlanStore(out_dir()/'store', manifest)
    print(f"FROZEN {manifest['id']} | 32 training / 32 acceptance | 128 states x 16 plans", flush=True)
    return manifest


def _prefix_job(case_id):
    from .plan_evidence import (create_flight, restore_flight, fly_plan, snapshot_flight,
                               flight_result, close_evidence, attach_evidence)
    store = _store()
    key = dict(case=case_id)
    old = store.read_result('prefix', key)
    if old is not None:
        return old
    case = store.manifest['training_cases'][case_id]
    path = _attempt(out_dir()/'evidence/prefix', f'case_{case_id:02d}')
    tick = time.perf_counter()
    saved = [s for s in store.states() if s['case'] == case_id]
    meta = dict(identity=store.identity, role='prefix', case=case_id)
    latest = max(saved, key=lambda s:s['t']) if saved else None
    segments = list(latest['prefix_evidence']) if latest else []
    for segment in segments:
        if file_sha256(segment['path']) != segment['sha256']:
            raise ValueError('Prefix evidence changed or incomplete')
    env = (restore_flight(latest['checkpoint'], path, dict(meta, previous_evidence=latest['prefix_evidence']))
           if latest else create_flight(case, path, meta))
    try:
        for t in P.PLAN_TIMES:
            if any(s['t']==t for s in saved):
                state = next(s for s in saved if s['t']==t)
                if not state['reachable']:
                    for k in store.missing_plans(case_id,t):
                        store.write_plan(case_id,t,k,dict(features=None,reason='BASELINE_STATE_UNREACHABLE',
                            requested_time=t,prefix_evidence=state['prefix_evidence']),status='unreachable')
                continue
            fly_plan(env, P.BASE, until=t)
            close_evidence(env)
            segments.append(dict(path=str(path),sha256=file_sha256(path)))
            checkpoint = snapshot_flight(env)
            features = env.features(extra=True) if not env.done else None
            store.register_state(case_id, t, snapshot_hash(checkpoint), checkpoint=checkpoint,
                                 features=features, reachable=not env.done, prefix_evidence=list(segments))
            if env.done:
                for k in range(len(P.PLANS)):
                    store.write_plan(case_id, t, k, dict(features=None, prefix_outcome=flight_result(env),
                        reason='BASELINE_STATE_UNREACHABLE', requested_time=t, prefix_evidence=list(segments)), status='unreachable')
            path = _attempt(out_dir()/'evidence/prefix', f'case_{case_id:02d}_from{int(env.t):04d}')
            attach_evidence(env,path,dict(meta,previous_evidence=list(segments)))
        fly_plan(env, P.BASE)
        result = dict(case=case_id, **flight_result(env, time.perf_counter()-tick))
        close_evidence(env)
        segments.append(dict(path=str(path),sha256=file_sha256(path)))
        result['prefix_segments']=segments
        store.write_result('prefix', key, result)
        return result
    except Exception:
        save_json(out_dir()/'errors'/f'prefix_{case_id:02d}_{uuid.uuid4().hex}.json',
                  dict(case=case_id, time=now(), traceback=traceback.format_exc(), evidence=str(path)))
        raise
    finally:
        close_evidence(env)


def _label_job(key):
    from .plan_evidence import restore_flight, fly_plan, flight_result, close_evidence
    case_id, t, k = key
    store = _store()
    if store.read_plan(case_id, t, k) is not None:
        return dict(case=case_id, t=t, plan=k, reused=True)
    state = store.read_state(case_id, t)
    if snapshot_hash(state['checkpoint']) != state['snapshot_hash']:
        raise ValueError('Snapshot changed')
    path = _attempt(out_dir()/'evidence/labels', f'c{case_id:02d}_t{int(t):04d}_p{k:02d}')
    tick = time.perf_counter()
    env = restore_flight(state['checkpoint'], path, dict(identity=store.identity,
        case=case_id, t=t, plan=k, role='branch', snapshot_hash=state['snapshot_hash'],
        prefix_evidence=state['prefix_evidence']))
    try:
        fly_plan(env, k)
        row = dict(case=case_id, t=t, plan=k, features=state['features'],
                   **flight_result(env, time.perf_counter()-tick))
    except Exception:
        row = dict(case=case_id, t=t, plan=k, features=state['features'],
                   traceback=traceback.format_exc(), evidence_path=str(path),
                   terminal_evidence=flight_result(env, time.perf_counter()-tick))
        store.write_plan(case_id, t, k, row, status='numerical_failure')
        raise
    finally:
        close_evidence(env)
    row['evidence_path'] = str(path)
    row['evidence_sha256'] = file_sha256(path)
    store.write_plan(case_id, t, k, row)
    return dict(case=case_id, t=t, plan=k, G=row['G_end'], reason=row['reason'], wall_s=row['wall_s'])


def _parallel(fn, jobs, workers, stage):
    """Completion-order collection; each worker publishes its own atomic result."""
    if not jobs:
        return
    tick = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=_init_worker) as pool:
        futures = {pool.submit(fn, j): j for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            result = f.result()
            save_json(out_dir()/'progress.json', dict(stage=stage, finished_this_launch=n,
                scheduled_this_launch=len(jobs), wall_s=time.perf_counter()-tick, updated=now(), last=result))
            brief={k:v for k,v in result.items() if k in ('case','t','plan','policy','G','hit','reason','wall_s','reused')}
            print(f'{now()} {stage} {n}/{len(jobs)} {json.dumps(brief, ensure_ascii=False)}', flush=True)


def prefix(workers):
    store = _store()
    jobs = [c for c in range(32) if store.read_result('prefix', dict(case=c)) is None]
    _parallel(_prefix_job, jobs, workers, 'prefix')


def labels(workers):
    store = _store()
    states = store.states()
    if len(states) != 128:
        raise ValueError(f'Need 128 registered decision states, found {len(states)}')
    jobs = [(s['case'], s['t'], k) for s in states for k in store.missing_plans(s['case'], s['t'])]
    _parallel(_label_job, jobs, workers, 'labels')
    coverage = [store.state_status(s['case'], s['t']) for s in store.states()]
    save_json(out_dir()/'label_coverage.json', coverage)
    rows = store.rows(require_complete=False)
    reproduction=[]
    for state in store.states():
        if not state['reachable']:
            continue
        reference=store.read_result('prefix',dict(case=state['case']))
        record=store.read_plan(state['case'],state['t'],P.BASE)
        if reference and record and record['status']=='completed':
            branch=record['row']
            reproduction.append(dict(case=state['case'],t=state['t'],
                delta_G=branch['G_end']-reference['G_end'],
                delta_dD_km=branch['dD']-reference['dD'],
                delta_dV_mps=branch['dV']-reference['dV'],
                reason_equal=branch['reason']==reference['reason'],
                baseline_reason=reference['reason'],branch_reason=branch['reason']))
    save_json(out_dir()/'baseline_reproduction.json',dict(comparisons=reproduction,
        note='Actual separately certified continuations; wall-clock budget effects remain visible.'))
    # Convenient raw export; immutable individual plan records remain authoritative.
    path = out_dir()/'plan_labels.jsonl'
    text = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows)
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError('Raw label export differs from existing evidence')
    path.write_text(text, encoding='utf-8')


def learn(workers):
    from .plan_learning import build_dataset, run_learning
    store = _store()
    states = store.states()
    d = build_dataset(store.rows(require_complete=False), expected_states=[(c,t) for c in range(32) for t in P.PLAN_TIMES])
    return run_learning(d, out_dir()/'learning', store.manifest, workers=workers, seeds=SEEDS)


def _deploy_job(job):
    from .plan_learning import load_selector, select
    from .plan_evidence import create_flight, fly_plan, flight_result, close_evidence, record_plan_choice
    name, selector_path, case_id = job
    store = _store()
    selector = load_selector(selector_path, store.manifest)
    dependency = content_hash(selector)
    key = dict(policy=name, case=case_id)
    if store.read_result('deployment', key, dependency) is not None:
        return dict(policy=name, case=case_id, reused=True)
    case = store.manifest['acceptance_cases'][case_id]
    path = _attempt(out_dir()/'evidence/deployment'/name.replace('|','_'), f'c{case_id:02d}')
    tick = time.perf_counter()
    env = create_flight(case, path, dict(identity=store.identity, role='deployment', policy=name,
                                      selector_sha256=dependency, case=case_id))
    plans = []
    try:
        for i, t in enumerate(P.PLAN_TIMES):
            if env.done:
                break
            if abs(env.t-t)>1e-6:
                raise ValueError(f'Incorrect plan decision time {env.t} != {t}')
            features = env.features(extra=True)
            k = int(select(selector, features, t))
            plans.append(dict(t=t, plan=k, features=features))
            record_plan_choice(env,k,name,dict(features=features))
            fly_plan(env, k, until=P.PLAN_TIMES[i+1] if i+1<len(P.PLAN_TIMES) else None)
        result = dict(policy=name, case=case_id, plans=plans, **flight_result(env, time.perf_counter()-tick))
        close_evidence(env)
        result.update(evidence_path=str(path), evidence_sha256=file_sha256(path))
        store.write_result('deployment', key, result, dependency)
        return {k: result[k] for k in ('policy','case','G','hit','reason','wall_s')}
    except Exception:
        save_json(out_dir()/'errors'/f'deploy_{name}_{case_id}_{uuid.uuid4().hex}.json',
                  dict(time=now(), traceback=traceback.format_exc(), evidence=str(path)))
        raise
    finally:
        close_evidence(env)


def deploy(workers):
    from .plan_learning import load_selector
    store = _store()
    folder = out_dir()/'learning/selectors'
    index = load_json(folder/'index.json')
    if load_json(out_dir()/'learning/learning_state.json')['status'] != 'COMPLETED':
        raise ValueError('Learning has not completed all folds and seeds')
    selectors, canonical, jobs = [], {}, []
    for name, entry in index['selectors'].items():
        path=folder/entry['path']
        artifact=load_selector(path, store.manifest)
        fingerprint=artifact['policy_fingerprint']
        first=canonical.setdefault(fingerprint,dict(name=name,path=str(path),dependency_identity=content_hash(artifact)))
        selectors.append(dict(name=name,path=str(path),canonical_name=first['name'],policy_fingerprint=fingerprint,
                              dependency_identity=first['dependency_identity'],kind=entry['kind'],
                              target=entry['target'],seed=entry['seed']))
        if first['name']==name:
            jobs.extend((name,str(path),c) for c in range(32)
                        if store.read_result('deployment',dict(policy=name,case=c),first['dependency_identity']) is None)
    _write_once(out_dir()/'deployment_index.json',dict(identity=store.identity,selectors=selectors,
        unique_policies=len(canonical),policy_names=len(selectors),cases=32,
        deduplication='exact inference fingerprint only; original frozen files retained'))
    _parallel(_deploy_job,jobs,workers,'deploy')


def smoke(workers):
    """12 s original vs instrumented vs restored; never reported as a full flight."""
    from .region import training_cases
    from .train import make_env, case_to_json, fly
    from .plan_evidence import create_flight, fly_plan, snapshot_flight, restore_flight, close_evidence, flight_result
    import numpy as np
    region = load_json(config.ROOT/EXPERIMENT/'inputs/region.json')
    case = training_cases(region=region)[0]
    tick=time.perf_counter()
    original=make_env(*case, True)
    fly(original, P.plan_chain(P.BASE), until=12.)
    folder=config.runs_dir()/'engineering_smoke'/uuid.uuid4().hex[:12]
    recorded=create_flight(case_to_json(case), folder/'recorded.jsonl.gz')
    snap=snapshot_flight(recorded)
    fly_plan(recorded,P.BASE,until=12.)
    restored=restore_flight(snap,folder/'restored.jsonl.gz')
    fly_plan(restored,P.BASE,until=12.)
    comparisons = dict(instrumentation_equal=bool(np.array_equal(original.x,recorded.x)),
                       restored_equal=bool(np.array_equal(recorded.x,restored.x)))
    result=dict(**comparisons,original=original.summary(),recorded=flight_result(recorded),
                restored=flight_result(restored),wall_s=time.perf_counter()-tick, t_end=recorded.t)
    close_evidence(recorded);close_evidence(restored)
    save_json(folder/'smoke.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not all(comparisons.values()) or recorded.failed or recorded.t!=12.:
        raise RuntimeError('Certified smoke did not meet equality/completion checks')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--stage',default='all',choices=['prepare','smoke','prefix','labels','learn','deploy','report','all'])
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args(argv)
    os.environ.setdefault('TARGET_RL_CONFIG',DEFAULT_CONFIG)
    os.environ.setdefault('TARGET_RL_LIBRARY','F8D2000B')
    os.environ.setdefault('CF_RUNTIME','configs/runtime_v4c.json')
    _init_worker()
    if os.name=='nt':
        import ctypes
        # Keep the machine awake only for the lifetime of this authorized run.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    stages=['prepare','prefix','labels','learn','deploy','report'] if a.stage=='all' else [a.stage]
    if a.stage in ('prefix','labels','learn','deploy'):
        prepare(a.workers)   # Refuse stale cache even on direct per-stage resume.
    for stage in stages:
        tick=time.perf_counter()
        started=now()
        print(f'{started} stage={stage} workers={a.workers}',flush=True)
        fn=globals().get(stage)
        if fn is None:
            from .plan_report import report
            fn=report
        try:
            fn(a.workers)
        except Exception:
            if stage!='prepare':
                failure=dict(stage=stage,status='FAILED',started=started,ended=now(),
                             wall_s=time.perf_counter()-tick,traceback=traceback.format_exc())
                save_json(out_dir()/'stage_state.json',failure)
                with (out_dir()/'stage_history.jsonl').open('a',encoding='utf-8') as fh:
                    fh.write(json.dumps(failure)+'\n')
            raise
        record=dict(stage=stage,status='COMPLETE',started=started,ended=now(),wall_s=time.perf_counter()-tick)
        save_json(out_dir()/'stage_state.json',record)
        with (out_dir()/'stage_history.jsonl').open('a',encoding='utf-8') as fh:
            fh.write(json.dumps(record)+'\n')
            fh.flush()
            os.fsync(fh.fileno())
    return 0


if __name__=='__main__':
    main()

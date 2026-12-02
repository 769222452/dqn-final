"""Identity-bound V4Q-1/2/3 execution. No learning or acceptance-set tuning."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import time
import traceback
import uuid

import numpy as np

from . import config
from .joint_plan import JointController, methods
from .plan_identity import (PlanStore, IdentityMismatch, build_experiment_identity, content_hash,
                            file_sha256, freeze_identity, snapshot_hash, verify_identity, _write_once,
                            source_identity)
from .plan_evidence import (restore_flight, flight_result, close_evidence, snapshot_flight,
                            json_value, fly_plan, empty_stats)


ROOT = config.ROOT
DEFAULT_OLD = Path('E:/work/target-rl-plan-20261201/runs/v4p_plan_20261201/F8D2000B/plan')
DEFAULT_OUT = ROOT/'runs/v4q_20261202/F8D2000B'
PROTOCOL = ROOT/'experiments/v4q_20261202/PROTOCOL.md'
OLD_ID = 'ecaed686163f9f9883cb24e82c8d8de34ddd4a9b9e330df6fe83360ba71c0270'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(json_value(data), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temp, path)


def select_cases(cases):
    """Outcome-independent target-space coverage; all M and four F cases."""
    fs = [i for i, c in enumerate(cases) if c['scenario']['seed'] % 2 == 0]
    ms = [i for i, c in enumerate(cases) if c['scenario']['seed'] % 2 == 1]
    points = np.array([[cases[i]['target']['range_km']/5., cases[i]['target']['speed_mps']/25.] for i in fs])
    center = points.mean(axis=0)
    chosen = [min(range(len(fs)), key=lambda k: (float(np.linalg.norm(points[k]-center)), fs[k]))]
    while len(chosen) < 4:
        chosen.append(max((k for k in range(len(fs)) if k not in chosen),
                          key=lambda k: (min(float(np.linalg.norm(points[k]-points[j])) for j in chosen), -fs[k])))
    selected = sorted(ms+[fs[k] for k in chosen])
    return [dict(case=i, stratum='M' if i in ms else 'F', data=cases[i]) for i in selected]


def old_inputs(old):
    manifest = read(old/'identity.json')
    if verify_identity(manifest) != OLD_ID:
        raise IdentityMismatch('Unexpected V4P baseline identity')
    selected = select_cases(read(old/'cases.json')['training'])
    states = {}
    for path in (old/'store/states').glob('*/state.json'):
        row = read(path)
        if row['t'] == 0 and row['case'] in [c['case'] for c in selected]:
            if row['identity'] != OLD_ID or row['snapshot_hash'] != snapshot_hash(row['checkpoint']):
                raise IdentityMismatch('Old checkpoint failed integrity check')
            states[row['case']] = row
    if len(states) != 20:
        raise RuntimeError('Expected all 20 original t=0 complete snapshots')
    files = ['identity.json', 'cases.json', 'plan_labels.jsonl', 'report/closed_loop_flights.csv']
    provenance = {name: file_sha256(old/name) for name in files}
    provenance['initial_snapshots'] = {str(k): content_hash(v) for k, v in states.items()}
    return manifest, selected, states, provenance


def audit(old, destination):
    old_manifest, selected, states, provenance = old_inputs(old)
    labels = [json.loads(line) for line in (old/'plan_labels.jsonl').open(encoding='utf-8')]
    if len(labels) != 2048 or len({(x['case'], x['t'], x['plan']) for x in labels}) != 2048:
        raise RuntimeError('V4P expected 2048 unique labels')
    groups = {}
    for name, cases in [('all', list(range(32))), ('M', list(range(1, 32, 2))), ('F', list(range(0, 32, 2)))]:
        at0 = [[r for r in labels if r['t'] == 0 and r['case'] == c and r['feasible']] for c in cases]
        groups[name] = dict(n=len(cases), range_only=sum(any(abs(r['dD_km']) <= 5 for r in rr) for rr in at0),
                            speed_only=sum(any(abs(r['dV_mps']) <= 25 for r in rr) for rr in at0),
                            joint=sum(any(r['hit'] for r in rr) for rr in at0))
    with (old/'report/closed_loop_flights.csv').open(encoding='utf-8-sig', newline='') as stream:
        deployments = list(csv.DictReader(stream))
    unique = {(r['canonical_method'], r['case']): r for r in deployments}
    brake_counts = {}
    for row in unique.values():
        for choice in json.loads(row['plans']):
            brake = str(choice['plan'] % 4)
            brake_counts[brake] = brake_counts.get(brake, 0)+1
    # Baseline predictors are shared per state, while actual endpoints depend on
    # the candidate continuation. Keep the raw comparison for every plan.
    state_headers = {}
    for path in (old/'store/states').glob('*/state.json'):
        row = read(path)
        state_headers[(row['case'], row['t'])] = row
    error_rows = []
    for row in labels:
        cp = state_headers[(row['case'], row['t'])]['checkpoint']['attributes']
        error_rows.append(dict(case=row['case'], t=row['t'], plan=row['plan'],
                               pred_D=cp['pred'][0], pred_V=cp['pred'][1], pred_time=cp['last_pred_t'],
                               pred_valid=cp['pred_valid'], actual_D=row['range_km'], actual_V=row['V_end'],
                               error_D=cp['pred'][0]-row['range_km'], error_V=cp['pred'][1]-row['V_end'],
                               completed=row['reason'] == 'END', failure=row['failure_category']))
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/'old_prediction_vs_plan.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(error_rows[0]))
        writer.writeheader(); writer.writerows(error_rows)
    summary = dict(time=now(), old_identity=OLD_ID, old_files=provenance, feasibility=groups,
                   labels=len(labels), unique_closed_loop_flights=len(unique), brake_choice_counts=brake_counts,
                   selected_cases=selected, previous_high_level_prediction='hold current CL target, w=0',
                   forecast_errors='Plan-dependent continuation; report completed/failed separately; stale forecast time retained',
                   no_neural_training=True)
    save(destination/'audit.json', summary)
    text = ['# V4Q-1 代码与旧证据核查', '',
            '原预测固定当前 CL 目标并令后续 w=0；原计划随后仍按反馈调整 CL 和制动，二者续飞假设不同。', '',
            '|场景|数量|航程单独达标|末速单独达标|联合达标|', '|---|---:|---:|---:|---:|']
    for group, values in groups.items():
        text.append(f"|{group}|{values['n']}|{values['range_only']}|{values['speed_only']}|{values['joint']}|")
    text += ['', f'真实部署去重后 {len(unique)} 条，制动规则选择次数：{brake_counts}。',
             '这里“可达”仅指已有16种计划中存在成功记录，不是全控制空间可达性证明。',
             '300 s 与12 s来自不同实验，不能据此单独证明时间尺度的因果作用。',
             '', '新实验只使用训练场景。F层按目标覆盖挑选，M层全取。',
             f"原 case 编号：{[r['case'] for r in selected]}。", '',
             '逐条预测/实际终点对照见 old_prediction_vs_plan.csv；保留原预测时间和失败类型。']
    (destination/'V4Q1_AUDIT_ZH.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    return summary


def make_identity(old, workers):
    base, selected, states, provenance = old_inputs(old)
    cfg = config.load()
    if cfg != base['resolved_config']:
        raise IdentityMismatch('Physical/task configuration must be identical to V4P')
    # Same inherited source files must still have identical contents. Only new
    # files may be introduced; no algorithm/physics edits may hide in the fork.
    for name, info in base['source']['files'].items():
        if file_sha256(ROOT/name) != info['sha256']:
            raise IdentityMismatch('Changed inherited source: '+name)
    manifest = build_experiment_identity(cfg, methods(), [r['data'] for r in selected], [],
        protocol=dict(name='V4Q-1/2/3', text=PROTOCOL.read_text(encoding='utf-8'),
                      old_files=provenance, old_identity=OLD_ID, selected_cases=selected),
        root=ROOT, resources=dict(workers=workers, physical_cores=6, logical_cores=12,
                                 thread_limit=1, max_new_complete_flights=240),
        extra_paths=['experiments/v4q_20261202/PROTOCOL.md'])
    if manifest['dependencies']['sha256'] != base['dependencies']['sha256']:
        raise IdentityMismatch('Inherited physical assets changed')
    return manifest, selected, states


@contextmanager
def execution_lock(out):
    """OS-held file lock, released on crash; prevents duplicate batch launch."""
    import os
    path = out/'execution.lock'
    with path.open('a+b') as stream:
        if path.stat().st_size == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another V4Q batch is already active') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _flight_job(job):
    out = Path(job['out'])
    manifest = read(out/'identity.json')
    store = PlanStore(out/'store', manifest, plan_count=12)
    c, specification = job['case'], job['spec']
    key = dict(case=c, method=specification['id'])
    dependency = content_hash(dict(snapshot=job['snapshot_hash'], method=specification))
    existing = store.read_result('flights', key, dependency)
    if existing is not None:
        for name, expected in existing['files'].items():
            if file_sha256(out/name) != expected:
                raise IdentityMismatch('Recorded result content changed: '+name)
        return dict(case=c, method=specification['id'], cached=True, result=existing)
    attempt = f"c{c:02d}_{specification['id']}_{uuid.uuid4().hex[:10]}"
    folder = out/'attempts'/attempt
    folder.mkdir(parents=True, exist_ok=False)
    tick = time.perf_counter()
    started = now()
    env = restore_flight(job['checkpoint'], folder/'certification.jsonl.gz',
                         dict(experiment=manifest['id'], case=c, method=specification,
                              snapshot_sha256=job['snapshot_hash']))
    calibration = []
    decisions = []
    error = None
    log_path = folder/'controller.jsonl.gz'
    with gzip.open(log_path, 'xt', encoding='utf-8', compresslevel=3) as log:
        def emit(row):
            log.write(json.dumps(json_value(row), ensure_ascii=False, allow_nan=False)+'\n'); log.flush()
        controller = JointController(specification, env, emit)
        pending = None
        try:
            while not env.done:
                if pending is not None and env.t >= pending['t_target']-1e-6:
                    pending['actual'] = dict(t=env.t, range_km=env.range_km(), V_mps=env.x[1], completed=True)
                    calibration.append(pending)
                    emit(dict(kind='calibration_result', **pending))
                    pending = None
                action = controller.action(env)
                if abs(env.t % 48.) < 1e-6:
                    pending = controller.short_predictions(env)
                before = dict(t=env.t, cl_before=env.cl_t, requested_action=int(action),
                              chosen_plan=controller.u.tolist(), prediction=env.pred.tolist())
                env.step(action)
                before.update(t_end=env.t, cl_target=env.cl_t, requested_w=env.w_cur,
                              range_km=env.range_km(), speed_mps=env.x[1], height_m=env.x[0],
                              gamma_rad=env.x[2], reason=env.reason)
                decisions.append(before); emit(dict(kind='control', **before))
            if pending is not None:
                pending['actual'] = dict(t=env.t, range_km=env.range_km(), V_mps=env.x[1],
                                         completed=bool(not env.failed and env.t >= pending['t_target']-1e-6))
                calibration.append(pending); emit(dict(kind='calibration_result', **pending))
        except Exception as exc:
            error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
            env._evidence_exception = error
            emit(dict(kind='engineering_exception', **error))
        result = flight_result(env, time.perf_counter()-tick)
        result.update(case=c, stratum=job['stratum'], method=specification['id'],
                      specification=specification, controller=controller.summary(),
                      calibration=calibration, decisions=decisions, started=started, ended=now(),
                      initial_snapshot_hash=job['snapshot_hash'])
        close_evidence(env)
    files = {p.relative_to(out).as_posix(): file_sha256(p) for p in (folder/'certification.jsonl.gz', log_path)}
    result['files'] = files
    store.write_result('flights', key, result, dependency)
    save(folder/'summary.json', result)
    return dict(case=c, method=specification['id'], cached=False, engineering_exception=error, result=result)


def run(old, out, workers, stage):
    manifest, selected, states = make_identity(old, workers)
    smoke_result = read(out/'engineering/latest_smoke.json')
    if (not smoke_result['passed'] or smoke_result.get('source_sha256') != manifest['source']['sha256']
            or smoke_result.get('protocol_sha256') != file_sha256(PROTOCOL)):
        raise IdentityMismatch('The passing certified smoke does not match this source/protocol')
    out.mkdir(parents=True, exist_ok=True)
    freeze_identity(out/'identity.json', manifest)
    store = PlanStore(out/'store', manifest, plan_count=12)
    _write_once(out/'selected_cases.json', selected)
    with execution_lock(out):
        chosen = methods()[:8] if stage == 'plans' else methods()[8:]
        jobs = [dict(out=str(out), case=c['case'], stratum=c['stratum'], spec=m,
                     snapshot_hash=states[c['case']]['snapshot_hash'], checkpoint=states[c['case']]['checkpoint'])
                for c in selected for m in chosen]
        tick, start = time.perf_counter(), now()
        save(out/f'{stage}_state.json', dict(status='RUNNING', expected=len(jobs), completed=0,
                                           start=start, pid=os.getpid(), identity=manifest['id']))
        completed = []
        failure = None
        # Submit only a bounded live window; stop scheduling after an engineering
        # exception. Scientific refusal/constraint failures remain valid results.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = iter(jobs)
            active = {pool.submit(_flight_job, job): job for job in [next(iterator) for _ in range(min(workers, len(jobs)))]}
            while active:
                future = next(as_completed(active))
                job = active.pop(future)
                try:
                    value = future.result()
                    completed.append(dict(case=value['case'], method=value['method'], cached=value['cached'],
                                          hit=value['result']['hit'], reason=value['result']['failure_category'],
                                          wall_s=value['result']['wall_s']))
                    if value.get('engineering_exception'):
                        failure = value['engineering_exception']
                    print(json.dumps(completed[-1], ensure_ascii=False), flush=True)
                except Exception as exc:
                    failure = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
                save(out/f'{stage}_state.json', dict(status='DRAINING_AFTER_ERROR' if failure else 'RUNNING',
                    expected=len(jobs), completed=len(completed), records=completed, failure=failure,
                    start=start, elapsed_s=time.perf_counter()-tick, pid=os.getpid(), identity=manifest['id']))
                if failure is None:
                    following = next(iterator, None)
                    if following is not None:
                        active[pool.submit(_flight_job, following)] = following
        state = dict(status='FAILED' if failure else 'COMPLETED', expected=len(jobs), completed=len(completed),
                     records=completed, failure=failure, start=start, end=now(),
                     elapsed_s=time.perf_counter()-tick, identity=manifest['id'])
        _write_once(out/'stage_attempts'/f'{stage}_{uuid.uuid4().hex}.json', state)
        save(out/f'{stage}_state.json', state)
        if failure:
            raise RuntimeError(json.dumps(failure, ensure_ascii=False))
    return state


def smoke(old, out):
    _, selected, states, _ = old_inputs(old)
    cp = states[selected[0]['case']]['checkpoint']
    destination = out/'engineering'/uuid.uuid4().hex[:10]
    destination.mkdir(parents=True)
    a = restore_flight(cp)
    fly_plan(a, 4, until=12.)
    b = restore_flight(cp, destination/'base12s.jsonl.gz')
    fly_plan(b, 4, until=12.)
    equal = np.array_equal(a.x, b.x) and content_hash(a.chain_state) == content_hash(b.chain_state)
    close_evidence(b)
    tests = [dict(name='observational_12s_equality', passed=bool(equal), t=a.t)]
    # The predictor must be invariant to unobserved future truth. A current
    # density measurement is permitted; anything beyond that point is not.
    import dataclasses
    from .joint_plan import nominal_prediction
    env = restore_flight(cp)
    u = np.array([env.cl_t]*4+[0., 0., .4, .8])
    pred0 = nominal_prediction(env, u)
    density = env.k_rho()
    x_range = env.x[3]
    env.field = lambda s: density if s == x_range else density*9.
    env.sc = dataclasses.replace(env.sc, k_lift=9., k_drag=9.)
    pred1 = nominal_prediction(env, u)
    tests.append(dict(name='no_future_truth_leak', passed=pred0['endpoint'] == pred1['endpoint']
                      and pred0['t_end'] == pred1['t_end']))
    w0a = nominal_prediction(env, u, w0=True)
    u[4:] = 1.
    w0b = nominal_prediction(env, u, w0=True)
    tests.append(dict(name='no_brake_ablation_only_ignores_future_w',
                      passed=w0a['endpoint'] == w0b['endpoint']))
    for spec in (methods()[0], methods()[8], methods()[9], methods()[10], methods()[11]):
        env = restore_flight(cp, destination/(spec['id']+'_12s.jsonl.gz'))
        ctl = JointController(spec, env)
        tick = time.perf_counter()
        action = ctl.action(env)
        env.step(action)
        passed = bool(env.t == 12. and not env.failed)
        tests.append(dict(name=spec['id'], passed=passed, time_s=time.perf_counter()-tick,
                          action=action, controller=ctl.summary(), result=flight_result(env)))
        close_evidence(env)
        print(json.dumps(dict(name=spec['id'], passed=passed, elapsed_s=tests[-1]['time_s'])), flush=True)
    result = dict(time=now(), tests=tests, passed=all(r['passed'] for r in tests),
                  source_sha256=source_identity(ROOT)['sha256'], protocol_sha256=file_sha256(PROTOCOL))
    save(destination/'smoke.json', result)
    save(out/'engineering/latest_smoke.json', result)
    if not result['passed']:
        raise RuntimeError('V4Q certified smoke failed; retain evidence and repair before formal run')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['audit', 'smoke', 'plans', 'pc', 'report'])
    p.add_argument('--old', type=Path, default=DEFAULT_OLD)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args()
    if a.stage == 'audit':
        result = audit(a.old, a.out/'audit')
        print(json.dumps({k: result[k] for k in ['feasibility', 'unique_closed_loop_flights', 'brake_choice_counts']}))
    elif a.stage == 'smoke':
        smoke(a.old, a.out)
    elif a.stage == 'report':
        from .joint_report import report
        report(a.old, a.out)
    else:
        if not read(a.out/'engineering/latest_smoke.json')['passed']:
            raise RuntimeError('Certified smoke must pass before formal flights')
        run(a.old, a.out, a.workers, a.stage)


if __name__ == '__main__':
    main()

"""Resumable, measured certified-suffix load gate and bounded I/O probe.

A complete load is one timed attempt. Partial jobs are retained as evidence,
but never merged across restarts into a fictitious throughput measurement.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import time
import traceback
import uuid

import numpy as np

from target_rl.plan_identity import IdentityMismatch, _write_once, content_hash, file_sha256

from .actions import action_manifest
from .contracts import expected_work
from .flights import prefix_snapshots
from .resources import limits, memory_preflight, parent_resident_bytes
from .rollout import legacy_parent
from .scheduler import dispatch
from .store import V4RStore


def _now():
    return datetime.now(timezone.utc).isoformat()


def _verify_evidence(path, result):
    if not path.is_file() or path.stat().st_size != result.get('evidence_bytes') or \
            file_sha256(path) != result.get('evidence_sha256'):
        raise IdentityMismatch('Evidence-grade benchmark trace missing or changed: '+str(path))
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        last = None
        for line in stream:
            last = json.loads(line)
    if last is None or last.get('kind') != 'outcome':
        raise IdentityMismatch('Evidence-grade benchmark trace lacks final outcome: '+str(path))
    for key in ('G', 't_end', 'range_km', 'V_end', 'reason', 'hit', 'failure_category'):
        if last.get(key) != result['outcome'].get(key):
            raise IdentityMismatch('Evidence-grade benchmark outcome differs from trace: '+str(path))


def _read_complete(path, identity, work_hash, expected_trials):
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    raw = {key: value for key, value in record.items() if key != 'sha256'}
    if (record.get('schema') != 'v4r-benchmark-load/1' or
            record.get('experiment_id') != identity or
            record.get('work_hash') != work_hash or
            record.get('sha256') != content_hash(raw) or
            len(record.get('outcomes', [])) != expected_trials):
        raise IdentityMismatch('V4R benchmark load identity or count changed: '+str(path))
    ids = [row['trial_id'] for row in record['outcomes']]
    if len(set(ids)) != expected_trials or set(ids) != set(record['job_hashes']):
        raise IdentityMismatch('V4R benchmark load has missing or duplicate jobs: '+str(path))
    started_path = path.parent/'attempts'/record['attempt_id']/'started.json'
    if not started_path.is_file():
        raise IdentityMismatch('Benchmark timed-attempt identity is missing: '+str(started_path))
    started = json.loads(started_path.read_text(encoding='utf-8'))
    if (started.get('schema') != 'v4r-benchmark-attempt/1' or
            started.get('experiment_id') != identity or
            started.get('work_hash') != work_hash or
            started.get('workers') != record['workers'] or
            started.get('trial_ids') != sorted(ids) or
            started.get('sha256') != content_hash({k: v for k, v in started.items()
                                                   if k != 'sha256'})):
        raise IdentityMismatch('Benchmark timed-attempt identity changed: '+str(started_path))
    outcome_by_id = {row['trial_id']: row for row in record['outcomes']}
    for trial_id, expected_hash in record['job_hashes'].items():
        job = path.parent/'attempts'/record['attempt_id']/'jobs'/(trial_id+'.json')
        if not job.is_file():
            raise IdentityMismatch('Benchmark job evidence missing: '+str(job))
        item = json.loads(job.read_text(encoding='utf-8'))
        raw_item = {key: value for key, value in item.items() if key != 'sha256'}
        if item.get('sha256') != content_hash(raw_item) or item['sha256'] != expected_hash:
            raise IdentityMismatch('Benchmark job evidence changed: '+str(job))
        result = item['result']
        if content_hash(result) != content_hash(outcome_by_id[trial_id]):
            raise IdentityMismatch('Benchmark load and job outcomes differ: '+str(job))
        if result.get('evidence_sha256'):
            _verify_evidence(path.parent/'attempts'/record['attempt_id']/'evidence'/
                             (trial_id+'.jsonl.gz'), result)
    return record


def _verify_prior_attempts(folder, identity, work_hash, label, workers, trial_ids):
    attempts = folder/'attempts'
    if not attempts.is_dir():
        return
    for attempt in sorted(path for path in attempts.iterdir() if path.is_dir()):
        started_path = attempt/'started.json'
        if not started_path.is_file():
            raise IdentityMismatch('Benchmark prior attempt has no identity: '+str(attempt))
        started = json.loads(started_path.read_text(encoding='utf-8'))
        raw = {key: value for key, value in started.items() if key != 'sha256'}
        if (started.get('schema') != 'v4r-benchmark-attempt/1' or
                started.get('experiment_id') != identity or
                started.get('work_hash') != work_hash or
                started.get('load') != label or
                started.get('workers') != workers or
                started.get('trial_ids') != sorted(trial_ids) or
                started.get('sha256') != content_hash(raw)):
            raise IdentityMismatch('Benchmark prior attempt identity changed: '+str(started_path))
        failure_path = attempt/'failure.json'
        if not failure_path.is_file():
            # An abrupt process death may leave a partial attempt without a
            # failure footer. Preserve it; Budget handles unsettled usage.
            continue
        failure = json.loads(failure_path.read_text(encoding='utf-8'))
        raw = {key: value for key, value in failure.items() if key != 'sha256'}
        if (failure.get('schema') != 'v4r-benchmark-attempt-failure/1' or
                failure.get('experiment_id') != identity or
                failure.get('work_hash') != work_hash or
                failure.get('attempt_id') != attempt.name or
                failure.get('sha256') != content_hash(raw)):
            raise IdentityMismatch('Benchmark prior failure evidence changed: '+str(failure_path))
        if failure['type'] not in ('InterruptedError', 'KeyboardInterrupt'):
            raise RuntimeError('V4R benchmark load previously failed with '+failure['type']+
                               '; inspect '+str(failure_path)+' before any retry')


def _run_batch(out, label, manifest, cfg, parent, trials, workers, stop,
               on_load_start, on_load_end, *, evidence=False,
               launch_preflight=None, launch_allowed=True):
    """Persist each callback before publishing a complete single-attempt load."""
    folder = out/'loads'/label
    folder.mkdir(parents=True, exist_ok=True)
    public_trials = [{key: value for key, value in trial.items() if key != 'snapshot'} |
                     {'snapshot_sha256': content_hash(trial['snapshot'])}
                     for trial in trials]
    work_hash = content_hash(dict(identity=manifest['id'], parent=parent.identity,
                                  workers=int(workers), evidence=bool(evidence),
                                  trials=public_trials))
    complete = _read_complete(folder/'complete.json', manifest['id'], work_hash, len(trials))
    if complete is not None:
        return complete, True
    trial_ids = {item['trial_id'] for item in trials}
    if len(trial_ids) != len(trials):
        raise ValueError('Benchmark trial IDs must be unique within one load')
    _verify_prior_attempts(folder, manifest['id'], work_hash, label, int(workers), trial_ids)
    if not launch_allowed:
        return None, False
    if stop and stop():
        raise InterruptedError('V4R benchmark stopped before a new timed load')
    attempt_id = uuid.uuid4().hex
    attempt = folder/'attempts'/attempt_id
    started = dict(schema='v4r-benchmark-attempt/1',
                   experiment_id=manifest['id'], parent_policy_hash=parent.identity,
                   load=label, workers=int(workers), work_hash=work_hash,
                   started_at=_now(), memory_preflight=launch_preflight,
                   trial_ids=sorted(trial_ids))
    started['sha256'] = content_hash(started)
    _write_once(attempt/'started.json', started)
    submitted = []
    for item in trials:
        copied = dict(item)
        if evidence:
            copied['evidence_path'] = str(attempt/'evidence'/(item['trial_id']+'.jsonl.gz'))
        submitted.append(copied)
    outcomes = {}
    job_hashes = {}
    failed_jobs = {}

    def on_result(row):
        trial_id = row.get('trial_id')
        if trial_id not in trial_ids or trial_id in outcomes:
            raise IdentityMismatch('Benchmark worker returned missing/duplicate trial identity')
        if evidence and not row.get('evidence_sha256'):
            raise IdentityMismatch('Full-evidence benchmark job has no verified trace hash')
        if evidence:
            _verify_evidence(attempt/'evidence'/(trial_id+'.jsonl.gz'), row)
        record = dict(schema='v4r-benchmark-job/1', experiment_id=manifest['id'],
                      work_hash=work_hash, trial_id=trial_id, completed_at=_now(),
                      result=row)
        record['sha256'] = content_hash(record)
        _write_once(attempt/'jobs'/(trial_id+'.json'), record)
        outcomes[trial_id] = row
        job_hashes[trial_id] = record['sha256']

    def on_error(item, exc):
        trial_id = item['trial_id']
        if trial_id not in trial_ids or trial_id in failed_jobs:
            raise IdentityMismatch('Benchmark failure has missing/duplicate trial identity')
        record = dict(schema='v4r-benchmark-job-failure/1',
                      experiment_id=manifest['id'], work_hash=work_hash,
                      trial_id=trial_id, stratum=item['stratum'],
                      action_id=item['action_id'],
                      snapshot_sha256=content_hash(item['snapshot']),
                      failed_at=_now(), type=type(exc).__name__,
                      message=str(exc),
                      traceback=''.join(traceback.format_exception(type(exc), exc,
                                                                  exc.__traceback__)))
        record['sha256'] = content_hash(record)
        _write_once(attempt/'failures'/(trial_id+'.json'), record)
        failed_jobs[trial_id] = record['sha256']

    tick = time.perf_counter()
    if on_load_start:
        on_load_start(workers)
    try:
        dispatch(out, manifest, cfg, parent.manifest, bool(parent.manifest.get('morph', True)), submitted, workers,
                 stop=stop, on_result=on_result, on_error=on_error,
                 progress_every=60)
        if set(outcomes) != trial_ids:
            raise IdentityMismatch('Timed benchmark load returned an incomplete job set')
    except BaseException as exc:
        failure = dict(schema='v4r-benchmark-attempt-failure/1',
                       experiment_id=manifest['id'], work_hash=work_hash,
                       attempt_id=attempt_id, type=type(exc).__name__,
                       message=str(exc), traceback=traceback.format_exc(),
                       completed_jobs=sorted(outcomes), failed_jobs=failed_jobs,
                       failed_at=_now())
        failure['sha256'] = content_hash(failure)
        _write_once(attempt/'failure.json', failure)
        raise
    finally:
        wall = time.perf_counter()-tick
        if on_load_end:
            on_load_end(workers, wall)
    record = dict(schema='v4r-benchmark-load/1', experiment_id=manifest['id'],
                  parent_policy_hash=parent.identity, work_hash=work_hash,
                  label=label, workers=int(workers), attempt_id=attempt_id,
                  wall_s=float(wall), completed_at=_now(),
                  launch_preflight=launch_preflight,
                  outcomes=[outcomes[item['trial_id']] for item in trials],
                  job_hashes=job_hashes)
    record['sha256'] = content_hash(record)
    _write_once(folder/'complete.json', record)
    return record, False


def _load_summary(record, strata, preflight, reused):
    outcomes = record['outcomes']
    grouped = {name: [r for r in outcomes if r['stratum'] == name]
               for name in strata.values()}
    if any(len(group) != record['workers'] for group in grouped.values()):
        raise IdentityMismatch('Benchmark remaining-time strata have incomplete repeats')
    signatures = {name: {content_hash(r['outcome']) for r in group}
                  for name, group in grouped.items()}
    if any(len(values) != 1 for values in signatures.values()):
        raise RuntimeError(f'Identical V4R benchmark jobs drifted within load {record["workers"]}')
    representative = {name: group[0]['outcome'] for name, group in grouped.items()}
    wall_per_job = np.asarray([r['wall_s'] for r in outcomes], float)
    rss = [r['peak_rss_kib'] for r in outcomes if r['peak_rss_kib'] is not None]
    peak = max(rss)*1024 if rss else None
    if not np.isfinite(record['wall_s']) or record['wall_s'] <= 0:
        raise RuntimeError('Nonfinite or nonpositive benchmark load time')
    if not np.isfinite(wall_per_job).all() or np.any(wall_per_job <= 0):
        raise RuntimeError('Nonfinite or nonpositive benchmark job time')
    return dict(workers=record['workers'], jobs=len(outcomes),
                wall_s=record['wall_s'], attempt_id=record['attempt_id'],
                work_hash=record['work_hash'],
                reused_complete_load=bool(reused), memory_preflight=preflight,
                throughput_jobs_per_s=len(outcomes)/record['wall_s'],
                p50_job_s=float(np.percentile(wall_per_job, 50)),
                p95_job_s=float(np.percentile(wall_per_job, 95)),
                p99_job_s=float(np.percentile(wall_per_job, 99)),
                by_remaining_time={name: dict(
                    remaining_s=1200-int(t), jobs=len(grouped[name]),
                    p50_s=float(np.percentile([x['wall_s'] for x in grouped[name]], 50)),
                    p95_s=float(np.percentile([x['wall_s'] for x in grouped[name]], 95)),
                    p99_s=float(np.percentile([x['wall_s'] for x in grouped[name]], 99)))
                    for t, name in strata.items()},
                timeout_fraction=float(np.mean([x['timeout_count'] > 0 for x in outcomes])),
                peak_worker_rss_bytes=peak, memory_safe=bool(preflight['safe']),
                outcome_by_remaining_time=representative)


def validate_completed_benchmark(out, manifest, result):
    """Verify a completed benchmark stage without re-running costly flights."""
    out = Path(out)
    if result.get('schema') != 'v4r-benchmark/2' or not result.get('loads'):
        raise IdentityMismatch('V4R completed benchmark has an invalid schema or no loads')
    levels = set()
    checked_jobs = 0
    load_peak = 0
    selected_safe = False
    for row in result['loads']:
        workers = int(row['workers'])
        if workers in levels or row['jobs'] != 3*workers:
            raise IdentityMismatch('V4R completed benchmark has duplicate/incomplete levels')
        levels.add(workers)
        record = _read_complete(out/'loads'/f'workers_{workers:02d}'/'complete.json',
                                manifest['id'], row['work_hash'], row['jobs'])
        if (record is None or record['attempt_id'] != row['attempt_id'] or
                record['workers'] != workers or record['wall_s'] != row['wall_s']):
            raise IdentityMismatch('V4R benchmark level evidence differs from stage summary')
        measured = [item['peak_rss_kib'] for item in record['outcomes']]
        if any(value is None or value <= 0 for value in measured):
            raise IdentityMismatch('V4R benchmark load has no measured worker RSS')
        load_peak = max(load_peak, max(measured)*1024)
        if workers == result['selected_workers']:
            selected_safe = bool(row['evidence_grade_memory_preflight']['safe'])
        checked_jobs += row['jobs']
    if int(result['selected_workers']) not in levels or not selected_safe:
        raise IdentityMismatch('Selected V4R worker count lacks a safe complete load')
    probe = result['forecast']['evidence_grade_probe']
    if probe.get('cases') != 4 or probe.get('workers') != 1:
        raise IdentityMismatch('Evidence-grade V4R probe count or concurrency changed')
    record = _read_complete(out/'loads'/'evidence_grade_probe_workers_01'/'complete.json',
                            manifest['id'], probe['work_hash'], 4)
    if record is None or record['attempt_id'] != probe['attempt_id']:
        raise IdentityMismatch('Evidence-grade V4R probe evidence is missing')
    if any(not row.get('evidence_sha256') for row in record['outcomes']):
        raise IdentityMismatch('Evidence-grade V4R probe has an unverified trace')
    values = [row['peak_rss_kib'] for row in record['outcomes']]
    if any(value is None or value <= 0 for value in values):
        raise IdentityMismatch('Evidence-grade V4R probe has no measured RSS')
    measured = max(values)*1024
    if (measured != result['evidence_grade_worker_peak_bytes'] or
            result['measured_worker_peak_bytes'] != max(load_peak, measured)):
        raise IdentityMismatch('Evidence-grade V4R RSS differs from stage summary')
    return dict(loads=len(levels), load_jobs=checked_jobs, evidence_grade_jobs=4)


def run_benchmark(out, manifest, cfg, dev_cases, cpu_budget=64, stop=None,
                  requested_workers=None, on_load_start=None, on_load_end=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    resource = limits(out, cpu_budget)
    maximum = resource['effective_cpu_limit']
    parent = legacy_parent(cfg, True, manifest['id'])
    store = V4RStore(out, manifest, cfg, True)
    case = dev_cases[0]
    # Three source states are obtained from a single actual certified prefix.
    if stop and stop():
        raise InterruptedError('V4R benchmark stopped before certified prefix')
    prefix_resources = limits(out, cpu_budget)
    prefix_gate = memory_preflight(1, None,
                                   prefix_resources['memory_available_bytes'],
                                   parent_resident_bytes())
    if not prefix_gate['safe']:
        raise RuntimeError('V4R benchmark prefix failed initial RAM preflight: '+str(prefix_gate))
    prefix_tick = time.perf_counter()
    if on_load_start:
        on_load_start(1)
    try:
        prefix = prefix_snapshots(case, parent, cfg, [0, 576, 1152], store,
                                  stop=stop)
    finally:
        if on_load_end:
            on_load_end(1, time.perf_counter()-prefix_tick)
    if prefix['reached_times'] != [0.0, 576.0, 1152.0]:
        raise RuntimeError('Frozen benchmark canary did not reach all three remaining-time strata')
    snapshots = {t: store.read_snapshot(case, t, parent) for t in (0, 576, 1152)}
    strata = {0: 'early', 576: 'middle', 1152: 'late'}
    if requested_workers is not None:
        if not 1 <= int(requested_workers) <= maximum:
            raise ValueError('Requested worker count exceeds effective CPU quota')
        levels = sorted(set([1, int(requested_workers)]))
    else:
        levels = sorted(set([1]+[v for v in (8, 16, 32, 48, 64) if v <= maximum]+
                            ([maximum] if 1 < maximum < 8 else [])))
    rows = []
    reference = None
    measured_peak = None
    memory_gates = []
    for workers in levels:
        if stop and stop():
            raise InterruptedError('Benchmark stopped at a load-level boundary')
        current = limits(out, cpu_budget)
        gate = memory_preflight(workers, measured_peak,
                                current['memory_available_bytes'], parent_resident_bytes())
        memory_gates.append(gate)
        trials = [dict(kind='benchmark', snapshot=snapshots[t],
                       action_id=0, stratum=strata[t],
                       trial_id=f'{strata[t]}_r{rep:03d}')
                  for rep in range(workers) for t in (0, 576, 1152)]
        record, reused = _run_batch(out, f'workers_{workers:02d}', manifest, cfg, parent,
                                    trials, workers, stop, on_load_start, on_load_end,
                                    launch_preflight=gate, launch_allowed=gate['safe'])
        if record is None:
            if requested_workers is not None:
                raise RuntimeError(f'Requested V4R worker count failed RAM preflight: {gate}')
            print(f'V4R benchmark stopped RAM escalation before {workers}: {gate}', flush=True)
            break
        row = _load_summary(record, strata, record.get('launch_preflight') or gate, reused)
        row['current_memory_safe'] = bool(gate['safe'])
        representative = row['outcome_by_remaining_time']
        if reference is None:
            reference = representative
        elif {key: content_hash(value) for key, value in representative.items()} != {
                key: content_hash(value) for key, value in reference.items()}:
            raise RuntimeError(f'V4R benchmark changed scientific outcomes under {workers} workers')
        measured_peak = max(measured_peak or 0, row['peak_worker_rss_bytes'] or 0) or None
        rows.append(row)
        print('V4R benchmark', row, flush=True)
    if not rows:
        raise RuntimeError('No V4R load completed within measured resources')
    # Run the first evidence-grade job alone; its memory footprint is not known
    # from ordinary load jobs. All four finite probe jobs remain serial.
    diagnostic_workers = 1
    high = action_manifest(cfg, True)[-2].action_id
    diagnostic = [dict(kind='benchmark', snapshot=snapshots[t],
                       action_id=action_id, stratum=strata[t],
                       trial_id=f'{strata[t]}_action_{action_id}')
                  for t in (0, 576) for action_id in (0, high)]
    probe_gate = memory_preflight(1, measured_peak,
                                  limits(out, cpu_budget)['memory_available_bytes'],
                                  parent_resident_bytes())
    label = 'evidence_grade_probe_workers_01'
    probe, reused_probe = _run_batch(out, label, manifest, cfg, parent,
                                     diagnostic, 1, stop, on_load_start, on_load_end,
                                     evidence=True, launch_preflight=probe_gate,
                                     launch_allowed=probe_gate['safe'])
    if probe is None:
        raise RuntimeError('No evidence-grade probe fits measured RAM headroom')
    evidence_bytes = [row['evidence_bytes'] for row in probe['outcomes']]
    if any(not isinstance(size, int) or size <= 0 for size in evidence_bytes):
        raise RuntimeError('Evidence-grade probe returned missing/empty trace')
    evidence_rss = [row['peak_rss_kib'] for row in probe['outcomes']]
    if any(value is None or value <= 0 for value in evidence_rss):
        raise RuntimeError('Evidence-grade probe returned no measured worker RSS')
    evidence_peak = max(evidence_rss)*1024
    required_peak = max(measured_peak or 0, evidence_peak)
    live = limits(out, cpu_budget)
    parent_bytes = parent_resident_bytes()
    for row in rows:
        row['evidence_grade_memory_preflight'] = memory_preflight(
            row['workers'], required_peak, live['memory_available_bytes'], parent_bytes)
    eligible = [row for row in rows if row['memory_safe'] and row['current_memory_safe'] and
                row['evidence_grade_memory_preflight']['safe']]
    if not eligible:
        raise RuntimeError('No V4R worker count fits evidence-grade measured RAM headroom')
    if requested_workers is not None:
        choices = [row for row in eligible if row['workers'] == int(requested_workers)]
        if not choices:
            raise RuntimeError('Requested worker count failed evidence-grade RAM preflight')
        winner = choices[0]
    else:
        winner = max(eligible, key=lambda row: (row['throughput_jobs_per_s'], -row['workers']))
    maximum_work = expected_work(cfg)['maximum_alternative_suffixes']
    sampled_p50 = np.mean([item['p50_s'] for item in winner['by_remaining_time'].values()])
    sampled_p95 = np.mean([item['p95_s'] for item in winner['by_remaining_time'].values()])
    forecast = dict(
        alternative_suffixes_upper_bound=maximum_work,
        full_flight_equivalents_upper_bound_by_time_only=maximum_work*624/1200,
        wall_hours_for_upper_bound_at_measured_mix=maximum_work/winner['throughput_jobs_per_s']/3600,
        core_hours_for_upper_bound_at_measured_mix=(maximum_work/winner['throughput_jobs_per_s']/3600)
        * winner['workers'],
        sampled_core_hours_p50_to_p95=[float(maximum_work*sampled_p50/3600),
                                        float(maximum_work*sampled_p95/3600)],
        evidence_grade_probe=dict(workers=diagnostic_workers, cases=4,
                                  action_ids=[0, high], strata=['early', 'middle'],
                                  wall_s=probe['wall_s'], reused_complete_load=reused_probe,
                                  attempt_id=probe['attempt_id'], work_hash=probe['work_hash'],
                                  peak_worker_rss_bytes=evidence_peak,
                                  evidence_bytes_min=min(evidence_bytes),
                                  evidence_bytes_max=max(evidence_bytes),
                                  job_wall_s=[r['wall_s'] for r in probe['outcomes']]),
        note='Limited dev suffix measurements only; not a price or completion guarantee. '
             'Excludes prefix, baselines, fitting, acceptance and independent tests.')
    return dict(schema='v4r-benchmark/2', resources=resource, loads=rows,
                memory_gates=memory_gates, selected_workers=winner['workers'],
                measured_worker_peak_bytes=required_peak,
                evidence_grade_worker_peak_bytes=evidence_peak,
                forecast=forecast, note='Complete load levels are reusable; partial attempts are retained, never pooled')

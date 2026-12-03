"""Spawn-only, one-certified-chain-per-worker V4R job dispatch."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import os
import time
from pathlib import Path

from target_rl.plan_identity import file_sha256

from .flights import prefix_snapshots
from .rollout import parent_from_manifest, run_from_snapshot
from .store import V4RStore


_WORKER = {}


def _init(out, manifest, cfg, parent_manifest, morph):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise RuntimeError('V4R worker BLAS threads were not limited before numerical imports: '+name)
    _WORKER['store'] = V4RStore(out, manifest, cfg, morph)
    _WORKER['cfg'] = cfg
    _WORKER['parent'] = None if parent_manifest is None else parent_from_manifest(cfg, parent_manifest)


def _job(item):
    store, parent, cfg = _WORKER['store'], _WORKER['parent'], _WORKER['cfg']
    kind = item['kind']
    case = item.get('case')
    if kind == 'prefix':
        key = dict(kind='prefix', case=case['case_id'], parent=parent.identity,
                   selected_times=sorted(map(float, item['times'])))
        result = store._attempt(key, lambda: prefix_snapshots(case, parent, cfg,
                                                               item['times'], store))
        return dict(kind=kind, case=case['case_id'], reached=result['reached_times'],
                    unreachable=result['unreachable_times'])
    if kind == 'baseline':
        result = store.baseline(case, item['t'], parent)
        return dict(kind=kind, case=case['case_id'], t=item['t'], G=result['result']['G'])
    if kind == 'label':
        result = store.label(case, item['t'], parent, item['action_id'])
        return dict(kind=kind, case=case['case_id'], t=item['t'], action_id=item['action_id'],
                    advantage=result['advantage'])
    if kind == 'flight':
        result = store.flight(case, item['method'], parent, evidence=item.get('evidence', False))
        return dict(kind=kind, case=case['case_id'], method=item['method'],
                    outcome=result['outcome']['result'])
    if kind == 'benchmark':
        if item.get('day_method') == 'strong_pc':
            from .flights import pc_flight
            payload = pc_flight(item['case'], bool(parent.manifest['morph']), cfg,
                                item.get('evidence_path'))
            outcome = payload['result']
        else:
            payload = run_from_snapshot(item['snapshot'], parent, cfg,
                                    override_action_id=item['action_id'],
                                    evidence_path=item.get('evidence_path'))
            outcome = payload['result']
        try:
            import resource
            peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            peak_rss_kib = None
        evidence = Path(item['evidence_path']) if item.get('evidence_path') else None
        result = dict(kind=kind, trial_id=item.get('trial_id'), stratum=item['stratum'],
                    action_id=item['action_id'],
                    outcome={key: outcome[key] for key in ('G', 't_end', 'range_km',
                                                             'V_end', 'reason', 'hit',
                                                             'failure_category')},
                    timeout_count=sum(v for k, v in outcome['evidence_stats']
                                      ['certification_reasons'].items()
                                      if 'TIMEOUT' in k.upper()),
                    wall_s=outcome['wall_s'], peak_rss_kib=peak_rss_kib,
                    evidence_sha256=file_sha256(evidence) if evidence else None,
                    evidence_bytes=evidence.stat().st_size if evidence else None)
        if 'day_method' in item:
            reasons = outcome['evidence_stats']['certification_reasons']
            result.update(day_method=item['day_method'], evidence_stats=outcome['evidence_stats'],
                budget_event_count=sum(v for k, v in reasons.items() if any(
                    tag in k.upper() for tag in ('TIMEOUT', 'WALL_BUDGET', 'SEARCH_BUDGET_EXHAUSTED'))),
                optimization_wall_s=payload.get('controller', {}).get('optimization_wall_s', 0.0),
                requested_remaining_s=1200-float(item['snapshot']['attributes']['t']))
        return result
    raise ValueError('Unknown V4R worker job')


def dispatch(out, manifest, cfg, parent_manifest, morph, jobs, workers, *,
             stop=None, on_result=None, on_error=None, progress_every=60,
             reject=None):
    """Submit bounded work; a hard failure stops new submissions and preserves attempts."""
    # Publish and verify the store before any spawn worker opens it. The store
    # also has a process-level first-creator lock for independent callers.
    V4RStore(out, manifest, cfg, morph)
    jobs = iter(jobs)
    count = 0
    started = time.perf_counter()
    last_progress = started
    rejected = False
    cancelled = []
    drained = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context('spawn'),
                             initializer=_init,
                             initargs=(str(out), manifest, cfg, parent_manifest, bool(morph))) as executor:
        pending = {}
        exhausted = False
        failure = None
        while pending or not exhausted:
            if not rejected and reject is not None and reject():
                rejected = True
                exhausted = True
                for future, item in pending.items():
                    if future.cancel():
                        cancelled.append(item)
            if failure is None and stop is not None and stop():
                failure = InterruptedError('V4R stopped at a bounded job checkpoint')
                exhausted = True
                for future in pending:
                    future.cancel()
            while failure is None and len(pending) < max(1, int(workers) * 2) and not exhausted:
                try:
                    item = next(jobs)
                except StopIteration:
                    exhausted = True
                    break
                pending[executor.submit(_job, item)] = item
            ready, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in ready:
                item = pending.pop(future)
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                    if on_result is not None:
                        on_result(result)
                    if rejected:
                        drained.append(item)
                    count += 1
                    if not rejected and reject is not None and reject():
                        rejected = True
                        exhausted = True
                        for queued, queued_item in pending.items():
                            if queued.cancel():
                                cancelled.append(queued_item)
                except BaseException as exc:
                    if on_error is not None:
                        try:
                            on_error(item, exc)
                        except BaseException as evidence_exc:
                            exc = evidence_exc
                    if failure is None:
                        failure = exc
                        exhausted = True
                        for queued in pending:
                            queued.cancel()
            now = time.perf_counter()
            if now - last_progress >= progress_every:
                print(f'V4R jobs complete={count}, active_or_queued={len(pending)}, '
                      f'wall_s={now-started:.1f}', flush=True)
                last_progress = now
        if failure is not None:
            raise failure
    result = dict(completed=count, wall_s=time.perf_counter()-started)
    if reject is not None:
        result.update(early_rejected=rejected, cancelled=cancelled, drained=drained)
    return result

"""Measured full-chain suffix throughput with scientific drift checks."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .flights import prefix_snapshots
from .contracts import expected_work
from .resources import limits
from .rollout import legacy_parent
from .scheduler import dispatch
from .store import V4RStore


def run_benchmark(out, manifest, cfg, dev_cases, cpu_budget=64, stop=None,
                  requested_workers=None, on_load_start=None, on_load_end=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    resource = limits(out, cpu_budget)
    maximum = resource['effective_cpu_limit']
    parent = legacy_parent(cfg, True, manifest['id'])
    store = V4RStore(out, manifest, cfg, True)
    case = dev_cases[0]
    # Three exact source states: whole, half and last 48 s. The same scientific
    # jobs are repeated at each load so wall-budget-dependent drift is visible.
    prefix = prefix_snapshots(case, parent, cfg, [0, 576, 1152], store)
    if prefix['reached_times'] != [0.0, 576.0, 1152.0]:
        raise RuntimeError('Frozen benchmark canary did not reach all three remaining-time strata')
    snapshots = {t: store.read_snapshot(case, t, parent) for t in (0, 576, 1152)}
    strata = {0: 'early', 576: 'middle', 1152: 'late'}
    if requested_workers is not None:
        if not 1 <= int(requested_workers) <= maximum:
            raise ValueError('Requested worker count exceeds effective CPU quota')
        levels = sorted(set([1, int(requested_workers)]))
    else:
        levels = sorted(set([1] + [v for v in (8, 16, 32, 48, 64) if v <= maximum]))
    rows = []
    reference = None
    for workers in levels:
        if stop and stop():
            raise InterruptedError('Benchmark stopped at a load-level boundary')
        trials = [dict(kind='benchmark', snapshot=snapshots[t],
                       action_id=0, stratum=strata[t])
                  for _ in range(workers) for t in (0, 576, 1152)]
        outcomes = []
        tick = time.perf_counter()
        if on_load_start:
            on_load_start(workers)
        try:
            dispatch(out, manifest, cfg, parent.manifest, True, trials, workers,
                     stop=stop, on_result=outcomes.append, progress_every=60)
        finally:
            wall = time.perf_counter() - tick
            if on_load_end:
                on_load_end(workers, wall)
        grouped = {name: [r for r in outcomes if r['stratum'] == name]
                   for name in strata.values()}
        signatures = {name: {tuple(r['outcome'].values()) for r in group}
                      for name, group in grouped.items()}
        if any(len(values) != 1 for values in signatures.values()):
            raise RuntimeError(f'Identical V4R benchmark jobs drifted within load {workers}')
        representative = {name: next(iter(values)) for name, values in signatures.items()}
        if reference is None:
            reference = representative
        elif representative != reference:
            raise RuntimeError(f'V4R benchmark changed scientific outcomes under {workers} workers')
        wall_per_job = np.asarray([r['wall_s'] for r in outcomes], float)
        rss = [r['peak_rss_kib'] for r in outcomes if r['peak_rss_kib'] is not None]
        peak = max(rss) * 1024 if rss else None
        memory_safe = (peak is None or resource['memory_available_bytes'] is None or
                       peak * workers < 0.75 * resource['memory_available_bytes'])
        row = dict(workers=workers, jobs=len(outcomes), wall_s=wall,
                   throughput_jobs_per_s=len(outcomes)/wall,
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
                   peak_worker_rss_bytes=peak, memory_safe=memory_safe,
                   outcome_by_remaining_time=representative)
        rows.append(row)
        print('V4R benchmark', row, flush=True)
    eligible = [r for r in rows if r['memory_safe']]
    if not eligible:
        raise RuntimeError('No V4R worker count meets measured RAM headroom')
    if requested_workers is not None:
        choices = [r for r in eligible if r['workers'] == int(requested_workers)]
        if not choices:
            raise RuntimeError('Requested worker count failed the measured RAM gate')
        winner = choices[0]
    else:
        winner = max(eligible, key=lambda r: (r['throughput_jobs_per_s'], -r['workers']))
    maximum = expected_work(cfg)['maximum_alternative_suffixes']
    sampled_p50 = np.mean([item['p50_s'] for item in winner['by_remaining_time'].values()])
    sampled_p95 = np.mean([item['p95_s'] for item in winner['by_remaining_time'].values()])
    forecast = dict(
        alternative_suffixes_upper_bound=maximum,
        full_flight_equivalents_upper_bound_by_time_only=maximum * 624 / 1200,
        wall_hours_for_upper_bound_at_measured_mix=maximum / winner['throughput_jobs_per_s'] / 3600,
        core_hours_for_upper_bound_at_measured_mix=(maximum / winner['throughput_jobs_per_s'] / 3600)
        * winner['workers'],
        sampled_core_hours_p50_to_p95=[float(maximum * sampled_p50 / 3600),
                                        float(maximum * sampled_p95 / 3600)],
        disk_bytes_per_full_evidence_not_yet_measured=True,
        note='Three dev suffix lengths only; p50/p95 bracket is descriptive, not a guarantee. Excludes prefix, baseline, fitting, acceptance, test and logging. Probe will measure label storage; do not use as a final price.')
    return dict(schema='v4r-benchmark/1', resources=resource, loads=rows,
                selected_workers=winner['workers'], forecast=forecast,
                note='Measured suffix throughput and provisional interval inputs, not a price or completed training')

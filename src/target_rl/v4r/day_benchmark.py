"""One requested-concurrency load, measuring both modes and strong PC."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from target_rl.plan_identity import IdentityMismatch, content_hash
from .benchmark import _run_batch
from .flights import prefix_snapshots
from .resources import limits, memory_preflight, parent_resident_bytes
from .rollout import legacy_parent, initial_parent
from .store import V4RStore
from .profiles import training_modes, method_specs, is_pcinit


def calibrate(out, manifest, cfg, cases, workers, cpu_budget, budget, *, verify_only=False):
    out = Path(out)
    modes = {}
    peaks = []
    all_loads = []
    for morph in (True, False):
        mode = 'morph' if morph else 'fixed'
        parent = initial_parent(cfg, morph, manifest['id'])
        store = V4RStore(out, manifest, cfg, morph)
        case = cases[0]
        times = [0., 576., 1152.]
        if verify_only:
            for t in times:
                store.read_snapshot(case, t, parent)
        else:
            started = time.monotonic()
            budget.begin(1, 'day_calibration_prefix_'+mode)
            try:
                prefix_snapshots(case, parent, cfg, times, store, stop=budget.stop)
            finally:
                budget.add(time.monotonic()-started, 1)
        snapshots = [store.read_snapshot(case, t, parent) for t in times]
        primary = 'initial_parent' if is_pcinit(cfg) and morph else 'legacy'
        templates = [dict(kind='benchmark', snapshot=snapshots[0], action_id=None,
                          day_method=method, case=case, stratum=method)
                     for method in (primary, 'strong_pc')]
        templates += [dict(kind='benchmark', snapshot=s, action_id=0,
                           day_method='suffix', case=case, stratum=f'suffix_{int(t)}')
                      for s, t in zip(snapshots, times)]
        def load(name, trials, count, peak=None):
            resources = limits(out, cpu_budget)
            guard = memory_preflight(count, peak, resources['memory_available_bytes'], parent_resident_bytes())
            if not verify_only and not guard['safe']:
                raise RuntimeError('Day calibration RAM guard refused '+str(guard))
            record, _ = _run_batch(out, name, manifest, cfg, parent, trials, count,
                budget.stop, lambda n: budget.begin(n, 'day_calibration_'+name),
                lambda n, wall: budget.add(wall, n), evidence=True,
                launch_preflight=guard, launch_allowed=not verify_only)
            if record is None:
                raise IdentityMismatch('Completed day calibration load is missing')
            rss = [r['peak_rss_kib'] for r in record['outcomes']]
            if any(v is None or v <= 0 for v in rss):
                raise RuntimeError('Target calibration lacks per-worker RSS measurements')
            peaks.append(max(rss)*1024)
            all_loads.append(dict(name=name, sha256=record['sha256'], wall_s=record['wall_s']))
            return record
        serial = load(mode+'_warm', [dict(x, trial_id=f'warm_{i}') for i, x in enumerate(templates[:2])], 1)
        n = max(cfg['v4r']['day']['benchmark_repeats'], math.ceil(workers/len(templates)))
        trials = [dict(x, trial_id=f'{j}_{i}') for j in range(n) for i, x in enumerate(templates)]
        measured = load(mode+'_load', trials, workers, max(peaks))
        groups = {x['stratum']: [r for r in measured['outcomes'] if r['stratum']==x['stratum']]
                  for x in templates}
        for rows in groups.values():
            if len({content_hash(r['outcome']) for r in rows}) != 1:
                raise RuntimeError('Calibration repeated outcome drift; inspect wall-budget paths')
        for row in serial['outcomes']:
            if row['outcome'] != groups[row['stratum']][0]['outcome']:
                raise RuntimeError('Serial/parallel calibration outcome drift; do not start training')
        seconds = sum(r['wall_s'] for r in measured['outcomes'])
        efficiency = min(1., seconds/(workers*measured['wall_s']))
        suffix = [r for r in measured['outcomes'] if r['day_method']=='suffix']
        modes[mode] = dict(
            full_worker_s=max(r['wall_s'] for r in groups[primary]),
            pc_worker_s=max(r['wall_s'] for r in groups['strong_pc']),
            pc_optimizer_worker_s=max(r['optimization_wall_s'] for r in groups['strong_pc']),
            suffix_worker_s_per_sim_s=max(r['wall_s']/r['requested_remaining_s'] for r in suffix),
            efficiency=efficiency, throughput_jobs_per_h=len(trials)*3600/measured['wall_s'],
            groups={name: dict(n=len(rows), p50_s=float(np.median([r['wall_s'] for r in rows])),
                              max_s=max(r['wall_s'] for r in rows)) for name, rows in groups.items()},
            budget_events=sum(r['budget_event_count'] for r in measured['outcomes']),
            oracle_attempts=sum(r['evidence_stats']['oracle_attempts'] for r in measured['outcomes']),
            oracle_accepted=sum(r['evidence_stats']['oracle_accepted'] for r in measured['outcomes']))
    return dict(schema='v4r-day-calibration/1', selected_workers=workers,
                measured_worker_peak_bytes=max(peaks), modes=modes, loads=all_loads,
                limitations=['One development case per mode; endpoint equality does not prove all-path equality',
                             'Measured strong-PC optimizer cost included; extreme OCP tails remain unbounded'])


def forecast(cfg, benchmark, workers):
    """Conservative planning assumptions, never presented as measured completion."""
    safety = cfg['v4r']['day']['cost_safety_factor']
    from .profiles import is_trust, is_terminal, workload
    states = workload(cfg)['states_per_batch_max']
    remaining = max(1200-t for t in cfg['v4r']['trust']['decision_times_s']) if is_trust(cfg) else 640
    by_mode = {}
    final = 0.
    for mode, m in benchmark['modes'].items():
        efficiency = min(.81, m['efficiency'])
        if efficiency <= 0 or workers < 1:
            raise ValueError('Invalid measured throughput')
        denom = workers*efficiency
        from .actions import action_manifest
        action_count = len(action_manifest(cfg, mode == 'morph'))
        by_mode[mode] = dict(
            # Up to 640 s mean remaining includes the preregistered revisit shift.
            labels_s=states*remaining*(action_count+1)*m['suffix_worker_s_per_sim_s']/denom,
            prefix_s=math.ceil(states/workers)*m['full_worker_s'],
            # Cold parent plus candidate, train and acceptance. Subsequent parent
            # reuse saves work but is never required for this per-round admission.
            gates_s=4*256*m['full_worker_s']/denom,
            fit_misc_s=300. if is_terminal(cfg) else 60.)
        by_mode[mode]['total_s'] = safety*sum(by_mode[mode].values())
        ordinary = 1 + int((mode == 'morph') in training_modes(cfg))
        final += safety*128*(ordinary*m['full_worker_s']+m['pc_worker_s'])/denom
    by_mode = {k:v for k,v in by_mode.items() if (k == 'morph') in training_modes(cfg)}
    return dict(schema='v4r-day-forecast/1', actual_workers=workers,
                based_on='current target calibration, full evidence enabled',
                mode_rounds=by_mode, final_test_estimate_s=final,
                final_test_flights=128*len(method_specs(cfg)),
                rounds_max=cfg['v4r']['max_api_rounds'],
                reference_maximum_s=sum(x['total_s']*cfg['v4r']['max_api_rounds'] for x in by_mode.values())+final,
                assumptions=dict(safety_factor=safety, parent_cache_discount=0,
                                 early_rejection_discount=0, extreme_tail_bound=False),
                is_runtime_guarantee=False, is_RL_gain_guarantee=False)

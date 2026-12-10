"""V4R staged certified rollout/API driver with immutable scientific evidence."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

from target_rl import config
from target_rl.joint_experiment import execution_lock
from target_rl.plan_identity import (IdentityMismatch, _write_once,
                                     build_experiment_identity, content_hash,
                                     file_sha256, freeze_identity, verify_identity)

from .actions import action_manifest
from .benchmark import run_benchmark
from .contracts import actor_contract, expected_work, split_manifest, validate
from .identity import normalize_runtime_environment
from .learning import fit_stage, staged_parent
from .resources import limits, memory_preflight, parent_resident_bytes, thread_report
from .rollout import legacy_parent, initial_parent, parent_from_manifest
from .scheduler import dispatch
from .store import V4RStore
from .profiles import is_day, test_count, method_specs, profile_files, morph_only, is_trust


ROOT = config.ROOT
STAGES = ('engineering', 'benchmark', 'probe', 'pilot', 'train', 'evaluate', 'report')
PROTOCOL = ROOT/'experiments/v4r/PROTOCOL.md'


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_stage(out, name, identity, result):
    record = dict(schema='v4r-stage-state/1', stage=name, identity=identity,
                  completed_at=_now(), result=result)
    record['sha256'] = content_hash(record)
    _write_once(out/'stages'/f'{name}.json', record)
    return record


def _stage(out, name, identity):
    path = out/'stages'/f'{name}.json'
    if not path.is_file():
        return None
    record = _read(path)
    raw = {k: v for k, v in record.items() if k != 'sha256'}
    if (record.get('schema') != 'v4r-stage-state/1' or record.get('stage') != name or
            record.get('identity') != identity or record.get('sha256') != content_hash(raw)):
        raise IdentityMismatch('V4R stage marker changed: '+str(path))
    return record['result']


def make_identity(cfg, splits, resources, *, require_clean=True):
    normalize_runtime_environment(cfg)
    if not PROTOCOL.is_file():
        raise FileNotFoundError('Frozen V4R protocol is missing')
    protocol = dict(schema='v4r-protocol/1', actor=actor_contract(cfg),
                    split_manifest_sha256=splits['sha256'],
                    dev_cases_sha256=content_hash(splits['splits']['dev']),
                    test_cases_sha256=content_hash(splits['splits']['test']),
                    work=expected_work(cfg),
                    text=PROTOCOL.read_text(encoding='utf-8'))
    extras = ['experiments/v4r/PROTOCOL.md', 'requirements-v4r-lock.txt', cfg['v4r']['region_file']]
    if is_day(cfg):
        day_protocol, day_config = profile_files(cfg)
        protocol['workload_profile'] = dict(name=cfg['v4r']['profile'],
            text=(ROOT/day_protocol).read_text(encoding='utf-8'), day=cfg['v4r']['day'])
        extras += [day_protocol, day_config]
    manifest = build_experiment_identity(
        cfg, dict(morph=actor_contract(cfg)['action_morph'],
                  fixed=actor_contract(cfg)['action_fixed']),
        splits['splits']['train'], splits['splits']['acceptance'],
        protocol=protocol, root=ROOT, resources=resources,
        extra_paths=extras,
        require_clean=require_clean)
    if manifest['dependencies']['candidate_count'] != 2091 or manifest['dependencies']['candidate_mode'] != 'all':
        raise IdentityMismatch('V4R identity did not bind all 2091 source candidates')
    return manifest


def doctor(cfg, out, cpu_budget, workers, *, require_clean=False):
    from certified_flight.integrity import verify
    normalize_runtime_environment(cfg)
    validate(cfg)
    count = verify(ROOT)
    resource = limits(out, cpu_budget)
    pools = thread_report()
    splits = split_manifest(cfg)
    intended = min(resource['effective_cpu_limit'], int(workers)) if workers != 'auto' else 1
    from certified_flight import codegen
    cc = codegen.compiler()
    toolchain = codegen.toolchain_identity(cc) if cc else None
    manifest = make_identity(cfg, splits,
                             dict(cpu_budget=int(cpu_budget), workers=intended,
                                  resource_limits=resource, compiled_backend=toolchain,
                                  numerical_threadpools=pools),
                             require_clean=require_clean)
    return dict(schema='v4r-doctor/1', source=manifest['source'],
                provisional_identity=manifest['id'], config=cfg,
                dependencies=manifest['dependencies'], split_manifest=splits,
                integrity_files=count, resource_limits=resource,
                worker_request=workers, action_counts={name:len(action_manifest(cfg,morph))
                    for name,morph in (('morph',True),('fixed',False))},
                workload=expected_work(cfg), threadpool=pools,
                codegen=dict(enabled=codegen.enabled(), compiler=toolchain,
                             require_compiled=codegen.require_compiled()),
                note='Doctor does not claim a trained policy or measured target-server throughput')


class Budget:
    def __init__(self, out, wall_hours=None, core_hours=None, disk_gb=None):
        self.out = Path(out)
        self.started = time.monotonic()
        prior = _read(self.out/'budget_state.json') if (self.out/'budget_state.json').is_file() else {}
        self.prior_wall_seconds = float(prior.get('wall_seconds', 0.0))
        self.wall_limit = None if wall_hours is None else float(wall_hours)*3600
        self.core_limit = None if core_hours is None else float(core_hours)*3600
        self.disk_limit = None if disk_gb is None else float(disk_gb)*1e9
        self.estimated_core_seconds = float(prior.get('core_seconds', 0.0))
        self.active_workers = 1
        self.active_started = None
        self.active_id = None
        self.active_started_at = None
        self.worker_peak_bytes = None
        self.cpu_budget = None
        self._last_checkpoint = self.started
        self._disk_checked = 0.0
        self._disk_exceeded = False
        self.signal = None
        if prior.get('active') is not None:
            raise RuntimeError('V4R prior process ended during active work; budget use is '
                               'unsettled. Inspect budget_state.json and attempt evidence '
                               'before resuming; refusing to undercount CPU or wall time.')
        for name in (signal.SIGINT, signal.SIGTERM):
            signal.signal(name, self._signal)

    def _signal(self, number, frame):
        self.signal = number

    def stop(self):
        now = time.monotonic()
        elapsed = now-self.started
        if self.active_started is not None and now-self._last_checkpoint >= 10:
            self.checkpoint()
        if self.signal is not None:
            return True
        if self.wall_limit is not None and self.prior_wall_seconds+elapsed >= self.wall_limit:
            return True
        current_core = (0.0 if self.active_started is None else
                        (time.monotonic()-self.active_started)*self.active_workers)
        if self.core_limit is not None and self.estimated_core_seconds+current_core >= self.core_limit:
            return True
        if self.disk_limit is not None and elapsed-self._disk_checked >= 30:
            total = sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())
            self._disk_exceeded = total >= self.disk_limit
            self._disk_checked = elapsed
        return self._disk_exceeded

    def add(self, wall_s, workers):
        if self.active_started is None or int(workers) != self.active_workers:
            raise RuntimeError('V4R budget ended a missing or mismatched active segment')
        # The caller's measured wall includes setup/teardown surrounding begin.
        elapsed = max(float(wall_s), time.monotonic()-self.active_started)
        self.estimated_core_seconds += elapsed * int(workers)
        self.active_started = None
        self.active_id = None
        self.active_started_at = None
        self.checkpoint()

    def begin(self, workers, label):
        if self.active_started is not None:
            raise RuntimeError('V4R budget already has an active segment')
        if self.stop():
            self.checkpoint()
            raise InterruptedError('V4R budget or signal reached before '+str(label))
        self.active_workers = int(workers)
        self.active_started = time.monotonic()
        self.active_id = uuid.uuid4().hex
        self.active_started_at = _now()
        self.active_label = str(label)
        # Publish the active marker before launching any expensive work.
        self.checkpoint()

    def set_worker_memory_guard(self, peak_bytes, cpu_budget):
        if peak_bytes is None or int(peak_bytes) <= 0:
            raise RuntimeError('V4R benchmark lacks measured evidence-grade worker RSS')
        self.worker_peak_bytes = int(peak_bytes)
        self.cpu_budget = int(cpu_budget)

    def checkpoint(self):
        path = self.out/'budget_state.json'
        now = time.monotonic()
        active = None if self.active_started is None else dict(
            segment_id=self.active_id, label=self.active_label,
            workers=self.active_workers, started_at=self.active_started_at,
            accrued_wall_seconds=now-self.active_started,
            accrued_core_seconds=(now-self.active_started)*self.active_workers)
        record = dict(schema='v4r-budget-state/1',
                      wall_seconds=self.prior_wall_seconds+now-self.started,
                      core_seconds=self.estimated_core_seconds+
                      (0.0 if active is None else active['accrued_core_seconds']),
                      active=active,
                      signal=self.signal, updated_at=_now())
        temp = path.with_name(path.name+'.writing')
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        os.replace(temp, path)
        self._last_checkpoint = now


def _dispatch(out, manifest, cfg, parent, morph, jobs, workers, budget, on_result=None,
              reject=None):
    if budget.stop():
        raise InterruptedError('V4R resource or signal checkpoint reached')
    if budget.worker_peak_bytes is None or budget.cpu_budget is None:
        raise RuntimeError('V4R formal dispatch requires a measured benchmark RAM guard')
    current = limits(out, budget.cpu_budget)
    if int(workers) > current['effective_cpu_limit']:
        raise InterruptedError('V4R effective CPU quota fell below frozen worker count')
    gate = memory_preflight(workers, budget.worker_peak_bytes,
                            current['memory_available_bytes'], parent_resident_bytes())
    if not gate['safe']:
        budget.checkpoint()
        raise InterruptedError('V4R RAM preflight declined before formal dispatch: '+str(gate))
    budget.begin(workers, 'dispatch')
    started = time.monotonic()
    try:
        options = {} if reject is None else dict(reject=reject)
        result = dispatch(out, manifest, cfg, None if parent is None else parent.manifest,
                          morph, jobs, workers, stop=budget.stop, on_result=on_result, **options)
    finally:
        budget.add(time.monotonic()-started, workers)
    return result


def _selected_batch(cases, round_number, cfg):
    by_scenario = defaultdict(dict)
    for case in cases:
        by_scenario[case['scenario_id']][case['stratum']] = case
    names = sorted(by_scenario)
    if len(names) != 128:
        raise ValueError('The frozen V4R train split needs 128 independent scenarios')
    batch = []
    n = int(cfg['v4r']['scenarios_per_batch'])
    for j in range(n):
        ordinal = round_number*n+j
        scenario_id = names[ordinal % len(names)]
        visit = ordinal // len(names)
        # Each 32-case batch is F/M-balanced. On its next visit the same
        # scenario uses the other target; neither label nor reward affects it.
        stratum = ('sampled_fixed_hull_inside' if (visit+j) % 2 == 0
                   else 'sampled_fixed_hull_outside')
        batch.append(by_scenario[scenario_id][stratum])
    if len({case['scenario_id'] for case in batch}) != n:
        raise RuntimeError('Repeated scenario within one V4R batch')
    return batch


def _round_times(index, cfg):
    if cfg['macro']['duration_s'] != 48 or cfg['v4r']['macro_time_groups'] != 5:
        raise ValueError('Main V4R round schedule needs 48 s and five time groups')
    return [float((group*5+index % 5)*48) for group in range(5)]


def _label_batch(out, manifest, cfg, parent, batch, times, workers, budget):
    morph = bool(parent.manifest['morph'])
    store = V4RStore(out, manifest, cfg, morph)
    # Day supplies case-specific times; full retains the old Cartesian schedule.
    by_times = times if isinstance(times, dict) else {c['case_id']: times for c in batch}
    prefix = []
    _dispatch(out, manifest, cfg, parent, morph,
              (dict(kind='prefix', case=case, times=by_times[case['case_id']]) for case in batch),
              workers, budget, prefix.append)
    # Completion order is irrelevant; result case IDs, never zip order, bind snapshots.
    reached_by_case = {row['case']: row['reached'] for row in prefix}
    if set(reached_by_case) != {c['case_id'] for c in batch} or any(
            not set(reached_by_case[c['case_id']]).issubset(by_times[c['case_id']]) for c in batch):
        raise IdentityMismatch('Prefix results differ from frozen assignments')
    reachable = [(case, t) for case in batch for t in reached_by_case[case['case_id']]]
    _dispatch(out, manifest, cfg, parent, morph,
              (dict(kind='baseline', case=case, t=t) for case, t in reachable),
              workers, budget)
    tasks = (dict(kind='label', case=case, t=t, action_id=action.action_id)
             for case, t in reachable for action in action_manifest(cfg, morph))
    result = _dispatch(out, manifest, cfg, parent, morph, tasks, workers, budget)
    reached = [dict(case_id=case['case_id'], scenario_id=case['scenario_id'],
                    target_id=case['target_id'], t=float(t))
               for case, t in reachable]
    unreachable = [dict(case_id=case['case_id'], scenario_id=case['scenario_id'],
                        target_id=case['target_id'], t=float(t))
                   for case in batch for t in by_times[case['case_id']]
                   if t not in reached_by_case[case['case_id']]]
    return dict(cases=len(batch), reachable_states=len(reachable),
                unreachable_states=sum(map(len, by_times.values()))-len(reachable),
                action_labels=result['completed'], times=times,
                reached=reached, unreachable=unreachable)


def _flight_pairs(out, manifest, cfg, parent, cases, workers, budget, *, evidence=False,
                  method='policy', morph=None):
    morph = bool(parent.manifest['morph']) if parent is not None else bool(morph)
    rows = []
    missing = list(cases)
    if is_day(cfg):
        # Candidate-to-parent reuse has exactly the same frozen policy key.
        # Revalidate before reusing and avoid launching a pool just for reads.
        store = V4RStore(out, manifest, cfg, morph)
        missing = []
        for case in cases:
            key = dict(case=case['case_id'], method=method,
                       policy_hash=None if parent is None else parent.identity,
                       evidence=bool(evidence), morph=morph)
            if store.store.read_result('flights', key, content_hash(key)) is None:
                missing.append(case)
            else:
                row = store.read_verified_flight(case, method, parent, evidence=evidence)
                rows.append(dict(case=case['case_id'], outcome=row['outcome']['result']))
    if missing:
        _dispatch(out, manifest, cfg, parent, morph,
                  (dict(kind='flight', case=case, method=method, evidence=evidence) for case in missing),
                  workers, budget, rows.append)
    by_case = {row['case']: row['outcome'] for row in rows}
    if set(by_case) != {case['case_id'] for case in cases}:
        raise RuntimeError('V4R full-flight evaluation denominator is incomplete')
    return by_case


def _read_flight_pairs(store, cases, parent):
    """Reopen a frozen policy gate without dispatching or regenerating flights."""
    ids = [case['case_id'] for case in cases]
    if len(ids) != len(set(ids)):
        raise IdentityMismatch('Saved V4R gate has duplicate case IDs')
    return {case['case_id']: store.read_verified_flight(
                case, 'policy', parent, evidence=False)['outcome']['result']
            for case in cases}


def _paired_gate(baseline, candidate, minimum_gain):
    ids = sorted(baseline)
    if ids != sorted(candidate):
        raise RuntimeError('V4R paired flight sets differ')
    before = [baseline[key] for key in ids]
    after = [candidate[key] for key in ids]
    mean_before = float(np.mean([r['G'] for r in before]))
    mean_after = float(np.mean([r['G'] for r in after]))
    summary = dict(cases=len(ids), mean_before=mean_before, mean_after=mean_after,
                   mean_gain=mean_after-mean_before,
                   hit_before=sum(bool(r['hit']) for r in before),
                   hit_after=sum(bool(r['hit']) for r in after),
                   physical_before=sum(bool(r['physical_violation']) for r in before),
                   physical_after=sum(bool(r['physical_violation']) for r in after),
                   failures_before=sum(bool(r['total_failure']) for r in before),
                   failures_after=sum(bool(r['total_failure']) for r in after))
    summary['accepted'] = bool(
        summary['mean_gain'] > minimum_gain and summary['hit_after'] >= summary['hit_before'] and
        summary['physical_after'] <= summary['physical_before'] and
        summary['failures_after'] <= summary['failures_before'])
    return summary


def _round_path(out, seed, morph, index):
    return out/'rounds'/('morph' if morph else 'fixed')/f'seed_{seed}'/f'round_{index:02d}.json'


def _require_existing_rounds(out, cfg, seeds, rounds):
    """A completed stage marker may verify records, never recreate a missing round."""
    for seed in seeds:
        for morph in (False, True):
            for index in range(rounds):
                if not _round_path(out, int(seed), morph, index).is_file():
                    raise IdentityMismatch(f'Completed V4R stage lacks round {seed}/{morph}/{index}')


def _read_round(path, identity, parent_hash):
    if not path.is_file():
        return None
    row = _read(path)
    raw = {key: value for key, value in row.items() if key != 'sha256'}
    if (row.get('schema') != 'v4r-api-round/1' or row.get('experiment_id') != identity or
            row.get('parent_policy_hash') != parent_hash or row.get('sha256') != content_hash(raw)):
        raise IdentityMismatch('Existing V4R API round changed: '+str(path))
    for name, field in (('schedule', 'sample_schedule_sha256'),
                        ('consumption', 'consumption_sha256')):
        ledger = _read(path.with_name(f'{name}_{row["index"]:02d}.json'))
        if (ledger.get('sha256') != row.get(field) or
                ledger['sha256'] != content_hash({k: v for k, v in ledger.items() if k != 'sha256'})):
            raise IdentityMismatch('V4R round ledger changed: '+name)
    return row


def _consumed_tables(labels, parent, manifest, cfg, seed, morph, index, schedule_hash):
    """Freeze exactly which shared physical records this fit seed may read."""
    tables = defaultdict(list)
    for row in labels:
        key = (row['case_id'], float(row['t']), row['snapshot_hash'])
        tables[key].append(row)
    count = len(action_manifest(cfg, morph))
    entries = []
    for (case_id, t, snapshot), rows in sorted(tables.items()):
        rows.sort(key=lambda row: row['action_id'])
        if [row['action_id'] for row in rows] != list(range(count)):
            raise IdentityMismatch('Consumed V4R state lacks a complete macro action table')
        scientific = [row['scientific_label_sha256'] for row in rows]
        entries.append(dict(case_id=case_id, t=t, scenario_id=rows[0]['scenario_id'],
                            target_id=rows[0]['target_id'], snapshot_hash=snapshot,
                            action_table_sha256=content_hash(scientific),
                            action_scientific_sha256=scientific))
    payload = dict(schema='v4r-seed-round-consumption/1', experiment_id=manifest['id'],
                   fit_seed=int(seed), morph=bool(morph), index=int(index),
                   parent_policy_hash=parent.identity,
                   sample_schedule_sha256=schedule_hash,
                   consumed_states=len(entries), consumed_labels=len(labels),
                   tables=entries,
                   label_set_hash=content_hash(sorted(
                       row['scientific_label_sha256'] for row in labels)))
    payload['sha256'] = content_hash(payload)
    return payload


def train_rounds(out, manifest, cfg, splits, seed, morph, stop_round, workers, budget):
    """Resume one fit seed and geometry permission; rejected rounds still count."""
    parent = initial_parent(cfg, morph, manifest['id'])
    store = V4RStore(out/'training', manifest, cfg, morph)
    acceptance = splits['splits']['acceptance']
    training = splits['splits']['train']
    completed = []
    planned_current_parent = []
    for index in range(int(stop_round)):
        if is_trust(cfg):
            # Labels from a different clock belong to a different local stage.
            # Retain them on disk, but do not silently pool them into this fit.
            planned_current_parent = []
        path = _round_path(out, seed, morph, index)
        if is_day(cfg):
            from .profiles import assignments, coverage
            assigned = assignments(training, index, cfg)
            by_id = {case['case_id']: case for case in training}
            batch = [by_id[row['case_id']] for row in assigned]
            times = {row['case_id']: row['times'] for row in assigned}
        else:
            batch = _selected_batch(training, index, cfg)
            times = _round_times(index, cfg)
            assigned = [dict(case_id=case['case_id'], scenario_id=case['scenario_id'],
                             target_id=case['target_id'], times=times) for case in batch]
        schedule = dict(schema='v4r-seed-round-schedule/1', experiment_id=manifest['id'],
                        fit_seed=int(seed), morph=bool(morph), index=index,
                        parent_policy_hash=parent.identity,
                        assignments=assigned)
        if is_day(cfg):
            schedule['coverage'] = coverage(assigned)
        schedule['sha256'] = content_hash(schedule)
        _write_once(path.with_name(f'schedule_{index:02d}.json'), schedule)
        existing = _read_round(path, manifest['id'], parent.identity)
        if existing is not None:
            # A round marker alone does not prove that its consumed scientific
            # labels still exist. Rebuild only the compact view from frozen
            # records; never rerun physical jobs during completed-round replay.
            frozen = _read(path.with_name(f'consumption_{index:02d}.json'))
            allowed = [(entry['case_id'], entry['t']) for entry in frozen['tables']]
            original = store.labels_for_parent(parent, compact=True,
                                               allowed_states=allowed)
            verified = _consumed_tables(original, parent, manifest, cfg, seed, morph,
                                        index, schedule['sha256'])
            if verified['sha256'] != frozen['sha256']:
                raise IdentityMismatch('Consumed V4R label evidence changed: '+str(path))
            if existing['train_gate'] is not None or existing['acceptance_gate'] is not None:
                if existing['candidate_stage'] is None or existing['train_gate'] is None:
                    raise IdentityMismatch('Saved V4R gate lacks its validated candidate or train gate: '+str(path))
                candidate = staged_parent(parent, existing['candidate_stage'], cfg)
                base_train = _read_flight_pairs(store, training, parent)
                if existing['train_gate'].get('status') == 'EARLY_REJECTED_CERTAIN':
                    from .early_gate import verify_rejection
                    train_gate = verify_rejection(out/'training', manifest, cfg, parent,
                                                  candidate, training, base_train, 0.0)
                else:
                    cand_train = _read_flight_pairs(store, training, candidate)
                    train_gate = _paired_gate(base_train, cand_train, 0.0)
                if train_gate != existing['train_gate']:
                    raise IdentityMismatch('Saved V4R train gate differs from original flights: '+str(path))
                if existing['acceptance_gate'] is not None:
                    base_accept = _read_flight_pairs(store, acceptance, parent)
                    gain = float(cfg['v4r']['acceptance_min_gain'])
                    if existing['acceptance_gate'].get('status') == 'EARLY_REJECTED_CERTAIN':
                        from .early_gate import verify_rejection
                        accept_gate = verify_rejection(out/'training', manifest, cfg, parent,
                                                       candidate, acceptance, base_accept, gain)
                    else:
                        cand_accept = _read_flight_pairs(store, acceptance, candidate)
                        accept_gate = _paired_gate(base_accept, cand_accept, gain)
                    if accept_gate != existing['acceptance_gate']:
                        raise IdentityMismatch('Saved V4R acceptance gate differs from original flights: '+str(path))
            if existing['accepted']:
                parent = staged_parent(parent, existing['candidate_stage'], cfg)
                planned_current_parent = []
            else:
                planned_current_parent.extend(existing['label_work']['reached'])
            completed.append(existing)
            continue
        if budget.stop():
            raise InterruptedError('V4R stopped before starting the next API round')
        phase_start = time.monotonic()
        day_costs = {}
        label_work = _label_batch(out/'training', manifest, cfg, parent, batch,
                                  times, workers, budget)
        day_costs['prefix_baseline_labels_s'] = time.monotonic()-phase_start
        phase_start = time.monotonic()
        planned_current_parent.extend(label_work['reached'])
        allowed = [(row['case_id'], row['t']) for row in planned_current_parent]
        labels = store.labels_for_parent(parent, compact=True, allowed_states=allowed)
        consumption = _consumed_tables(labels, parent, manifest, cfg, seed, morph, index,
                                       schedule['sha256'])
        _write_once(path.with_name(f'consumption_{index:02d}.json'), consumption)
        day_costs['verify_consumption_s'] = time.monotonic()-phase_start
        n_scenarios = len({row['scenario_id'] for row in labels})
        candidate_stage = None
        train_gate = accept_gate = None
        accepted = False
        if n_scenarios >= int(cfg['v4r']['min_labeled_scenarios']):
            phase_start = time.monotonic()
            if is_trust(cfg):
                from .trust_learning import fit_stage as fit_trust_stage
                candidate_stage = fit_trust_stage(labels, parent, cfg, int(seed)*100+index,
                                                 cfg['v4r']['trust']['decision_times_s'][index])
            else:
                candidate_stage = fit_stage(labels, parent, cfg, int(seed)*100+index)
            day_costs['fit_and_grouped_validation_s'] = time.monotonic()-phase_start
            if candidate_stage['label_hash'] != consumption['label_set_hash']:
                raise IdentityMismatch('Fitted labels differ from frozen per-seed consumption')
            if candidate_stage['validation']['passed']:
                candidate = staged_parent(parent, candidate_stage, cfg)
                phase_start = time.monotonic()
                base_train = _flight_pairs(out/'training', manifest, cfg, parent,
                                           training, workers, budget)
                day_costs['parent_train_s'] = time.monotonic()-phase_start
                phase_start = time.monotonic()
                if is_day(cfg):
                    from .early_gate import candidate_gate
                    train_gate = candidate_gate(out/'training', manifest, cfg, parent, candidate,
                                                training, base_train, 0.0, workers, budget)
                else:
                    cand_train = _flight_pairs(out/'training', manifest, cfg, candidate,
                                               training, workers, budget)
                    train_gate = _paired_gate(base_train, cand_train, 0.0)
                day_costs['candidate_train_s'] = time.monotonic()-phase_start
                if train_gate['accepted']:
                    phase_start = time.monotonic()
                    base_accept = _flight_pairs(out/'training', manifest, cfg, parent,
                                                acceptance, workers, budget)
                    day_costs['parent_acceptance_s'] = time.monotonic()-phase_start
                    phase_start = time.monotonic()
                    gain = float(cfg['v4r']['acceptance_min_gain'])
                    if is_day(cfg):
                        accept_gate = candidate_gate(out/'training', manifest, cfg, parent, candidate,
                                                     acceptance, base_accept, gain, workers, budget)
                    else:
                        cand_accept = _flight_pairs(out/'training', manifest, cfg, candidate,
                                                    acceptance, workers, budget)
                        accept_gate = _paired_gate(base_accept, cand_accept, gain)
                    accepted = accept_gate['accepted']
                    day_costs['candidate_acceptance_s'] = time.monotonic()-phase_start
        reason = ('ACCEPTED' if accepted else
                  'INSUFFICIENT_SCENARIOS' if n_scenarios < cfg['v4r']['min_labeled_scenarios'] else
                  'GROUPED_DECISION_GATE' if not candidate_stage['validation']['passed'] else
                  'FULL_TRAIN_GATE' if train_gate is None or not train_gate['accepted'] else
                  'FULL_ACCEPTANCE_GATE')
        row = dict(schema='v4r-api-round/1', experiment_id=manifest['id'],
                   fit_seed=int(seed), morph=bool(morph), index=index,
                   parent_policy_hash=parent.identity,
                   sample_schedule_sha256=schedule['sha256'],
                   consumption_sha256=consumption['sha256'],
                   consumed_label_hash=consumption['label_set_hash'],
                   label_work=label_work, labels_current_parent=len(labels),
                   independent_scenarios=n_scenarios,
                   candidate_stage=candidate_stage,
                   train_gate=train_gate, acceptance_gate=accept_gate,
                   accepted=bool(accepted), reason=reason, completed_at=_now())
        if is_day(cfg):
            from .day_diagnostics import coverage as reached_coverage, learning_diagnostics
            row['day_wall_seconds'] = day_costs
            row['day_coverage'] = dict(planned=coverage(assigned),
                                       reached=reached_coverage(label_work['reached']),
                                       unreachable=reached_coverage(label_work['unreachable']))
            row['day_learning'] = learning_diagnostics(labels, parent, cfg, candidate_stage)
        row['sha256'] = content_hash(row)
        _write_once(path, row)
        completed.append(row)
        print(f'V4R seed={seed} morph={morph} round={index+1}: {reason}; '
              f'labels={len(labels)}, scenarios={n_scenarios}', flush=True)
        if accepted:
            parent = candidate
            planned_current_parent = []
    return parent, completed


def freeze_policy(out, manifest, cfg, seed, morph, parent):
    path = out/'policies'/f'{"morph" if morph else "fixed"}_seed_{seed}.json'
    row = dict(schema='v4r-policy/1', experiment_id=manifest['id'],
               fit_seed=int(seed), morph=bool(morph), manifest=parent.manifest,
               policy_sha256=parent.identity)
    row['artifact_sha256'] = content_hash(row)
    _write_once(path, row)
    return row


def load_frozen_policy(out, manifest, cfg, seed, morph):
    path = out/'policies'/f'{"morph" if morph else "fixed"}_seed_{seed}.json'
    row = _read(path)
    raw = {key: value for key, value in row.items() if key != 'artifact_sha256'}
    if (row.get('schema') != 'v4r-policy/1' or row.get('experiment_id') != manifest['id'] or
            row.get('fit_seed') != int(seed) or row.get('morph') != bool(morph) or
            row.get('artifact_sha256') != content_hash(raw)):
        raise IdentityMismatch('Frozen V4R policy file is incompatible')
    parent = parent_from_manifest(cfg, row['manifest'])
    if parent.identity != row['policy_sha256']:
        raise IdentityMismatch('Frozen V4R policy hash mismatch')
    return parent


def _engineering_step(out, manifest, name, budget, operation, verify=None,
                      after_step=None):
    """Resume one checked engineering unit without overwriting timing logs."""
    folder = out/'engineering'
    check = folder/'checks'/f'{name}.json'
    if check.is_file():
        row = _read(check)
        raw = {k: v for k, v in row.items() if k != 'sha256'}
        if (row.get('schema') != 'v4r-engineering-check/1' or
                row.get('identity') != manifest['id'] or row.get('name') != name or
                row.get('sha256') != content_hash(raw)):
            raise IdentityMismatch('Engineering checkpoint changed: '+str(check))
        if verify is not None:
            verify(row['result'])
        return row['result']
    attempts = folder/'attempts'/name
    attempts.mkdir(parents=True, exist_ok=True)
    prior = []
    for path in sorted(attempts.glob('*.json')):
        row = _read(path)
        if (row.get('schema') != 'v4r-engineering-attempt/1' or
                row.get('identity') != manifest['id'] or row.get('name') != name or
                row.get('sha256') != content_hash({k: v for k, v in row.items() if k != 'sha256'})):
            raise IdentityMismatch('Engineering attempt changed: '+str(path))
        prior.append(row)
    failed = [row for row in prior if row['status'] == 'FAILED']
    if failed:
        raise RuntimeError(f'Engineering {name} previously failed; inspect attempts, do not retry unchanged code')
    good = [row for row in prior if row['status'] == 'PASS']
    if good:
        result = good[0]['result']
        if any(content_hash(row['result']) != content_hash(result) for row in good):
            raise IdentityMismatch('Different successful engineering attempts exist')
        # A PASS attempt may survive a crash before the stable check is
        # published. Revalidate its external evidence before trusting it.
        if verify is not None:
            verify(result)
    else:
        if budget.stop():
            budget.checkpoint()
            raise InterruptedError('V4R paused before engineering '+name)
        started = time.perf_counter()
        result = None
        try:
            result = operation()
            if verify is not None:
                verify(result)
            status = 'PASS'
            error = None
        except BaseException as exc:
            status = 'INTERRUPTED' if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 'FAILED'
            error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        attempt = dict(schema='v4r-engineering-attempt/1', identity=manifest['id'],
                       name=name, status=status, result=result, error=error,
                       wall_s=time.perf_counter()-started, completed_at=_now())
        attempt['sha256'] = content_hash(attempt)
        _write_once(attempts/(uuid.uuid4().hex+'.json'), attempt)
        budget.checkpoint()
        if error is not None:
            raise InterruptedError(error['message']) if status == 'INTERRUPTED' else RuntimeError(
                f'Engineering {name} failed; inspect {attempts}: {error["message"]}')
    stable = dict(schema='v4r-engineering-check/1', identity=manifest['id'],
                  name=name, result=result, result_sha256=content_hash(result))
    stable['sha256'] = content_hash(stable)
    _write_once(check, stable)
    if after_step is not None:
        after_step(name)
    return result


def run_engineering(out, manifest, cfg, dev_cases, budget, *, after_step=None):
    suite = ('tests/test_v4c.py', 'tests/test_v4d.py', 'tests/test_v4e.py',
             'tests/test_v4e_plan.py', 'tests/test_plan_identity.py',
             'tests/test_plan_evidence.py', 'tests/test_plan_experiment.py',
             'tests/test_plan_learning.py', 'tests/test_plan_report.py',
             'tests/test_joint_plan.py', 'tests/test_v4r.py')
    suite = suite + ('tests/test_v4r_exceptions.py', 'tests/test_v4r_identity_resume.py',
                     'tests/test_planstore_race.py', 'tests/test_v4r_benchmark.py',
                     'tests/test_v4r_blockers.py', 'tests/test_v4r_engineering_resume.py',
                     'tests/test_v4r_frozen_parent_behavior.py',
                     'tests/test_v4r_evaluation_integrity.py',
                     'tests/test_v4r_attempt_recovery.py',
                     'tests/test_v4r_budget.py',
                     'tests/test_v4r_consumption_replay.py')
    if is_day(cfg):
        suite += ('tests/test_v4r_day.py', 'tests/test_v4r_aero_kernels.py')
    if morph_only(cfg):
        suite += ('tests/test_v4r_morph_nola.py',)
    if is_trust(cfg):
        suite += ('tests/test_v4r_trust.py',)
    from .profiles import is_pcinit, is_early, is_hitguard
    if is_pcinit(cfg):
        suite += ('tests/test_v4r_pcinit.py',)
    if is_early(cfg):
        suite += ('tests/test_v4r_early.py',)
    if is_hitguard(cfg):
        suite += ('tests/test_v4r_hitguard_learning.py', 'tests/test_v4r_hitguard_integration.py',
                  'tests/test_v4r_hitguard_targets.py', 'tests/test_v4r_hitguard_fixture.py')
    if cfg['v4r'].get('terminal_guard'):
        suite += ('tests/test_v4r_terminal_learning.py', 'tests/test_v4r_action_learning.py')
    def test_operation():
        env = dict(os.environ, TARGET_RL_CONFIG='configs/v4r_full.yaml',
                   CF_RUNTIME='configs/runtime_v4r_full.json', TARGET_RL_LIBRARY='F8D2000B',
                   PYTHONPATH=str(ROOT/'src'))
        test = subprocess.run([sys.executable, '-m', 'pytest', '-q', *suite], cwd=ROOT,
                              env=env, capture_output=True, text=True, encoding='utf-8',
                              errors='replace')
        return dict(command=[sys.executable, '-m', 'pytest', '-q', *suite],
                    exit_code=test.returncode, stdout=test.stdout, stderr=test.stderr)
    def check_test(result):
        if result['exit_code']:
            raise RuntimeError('V4R engineering tests failed; see immutable attempt evidence')
    test = _engineering_step(out, manifest, 'pytest', budget, test_operation,
                             check_test, after_step)
    from target_rl.chain import core
    from certified_flight.environment import CertifiedFlightEnvironment
    cert = core(False)['env']
    if (not isinstance(cert, CertifiedFlightEnvironment) or not cert.oracle_enabled or
            len(cert.db.candidates) != 2091):
        raise RuntimeError('Engineering used an incomplete or noncertified physical chain')
    if morph_only(cfg) and cert.lookahead_guard is not None:
        raise RuntimeError('No-lookahead experiment unexpectedly enabled the lookahead guard')
    def ocp_operation():
        from .actions import low_level_action
        from .flights import new_flight
        from certified_flight.surrogate import OracleRequired
        controlled = new_flight(dev_cases[0], True)
        controller = cert.controller
        original_predict = controller.predict
        injected = [False]
        def reject_once(context, head):
            if not injected[0]:
                injected[0] = True
                raise OracleRequired('CONTROLLED_SURROGATE_REFUSAL', context, head)
            return original_predict(context, head)
        controller.predict = reject_once
        try:
            controlled.step(low_level_action(controlled, action_manifest(cfg, True)[-1], cfg))
        finally:
            controller.predict = original_predict
        audit = controlled._evidence_stats
        return dict(t_end=controlled.t, done=controlled.done, injected=injected[0],
                    oracle_attempts=audit['oracle_attempts'],
                    oracle_accepted=audit['oracle_accepted'],
                    solver_calls=audit['oracle_solver_calls'],
                    channel_count=audit['channels'].get('TRUE_DUAL_OCP_ON_DEMAND'),
                    audit_rejections=audit['nominal_audit_rejections'])
    def check_ocp(result):
        if (not result['injected'] or result['t_end'] != 12.0 or result['done'] or
                result['oracle_attempts'] != 1 or result['oracle_accepted'] != 1 or
                result['solver_calls']['pre'] < 1 or result['solver_calls']['post'] < 1 or
                result['channel_count'] != 1 or result['audit_rejections'] != 0):
            raise RuntimeError('Controlled true-OCP takeover or independent audit failed')
    controlled = _engineering_step(out, manifest, 'controlled_ocp', budget,
                                   ocp_operation, check_ocp, after_step)
    cases = dev_cases[:1]
    rows = {}
    for morph in (False, True):
        parent = legacy_parent(cfg, morph, manifest['id'])
        store = V4RStore(out/'engineering', manifest, cfg, morph)
        def flight_operation():
            return store.flight(cases[0], 'policy', parent, evidence=True)['outcome']['result']
        def check_flight(result):
            cached = store.read_verified_flight(cases[0], 'policy', parent,
                                                evidence=True)['outcome']['result']
            if content_hash(cached) != content_hash(result):
                raise IdentityMismatch('Engineering flight/checkpoint result differs')
            if not morph and result['n_switches'] != 0:
                raise RuntimeError('Fixed-geometry engineering flight changed shape')
            if result['t_end'] < 1200-1e-7 or result['reason'] != 'END':
                raise RuntimeError('Engineering full flight did not complete 1200 s: '+
                                   ('morph' if morph else 'fixed')+' '+str(result['reason']))
        result = _engineering_step(out, manifest, 'flight_morph' if morph else 'flight_fixed',
                                   budget, flight_operation, check_flight, after_step)
        rows['morph' if morph else 'fixed'] = result
    extra = {}
    if is_pcinit(cfg):
        from .pcinit_checks import check_pc_continuation, verify_pc_continuation
        folder = out/'engineering'/'pc_continuation'
        extra['pc_continuation'] = _engineering_step(
            out, manifest, 'pc_continuation', budget,
            lambda: check_pc_continuation(folder, manifest, cfg, dev_cases[0]),
            lambda row: verify_pc_continuation(folder, row), after_step)
    if is_trust(cfg):
        from .trust_checks import check_continuation, verify_continuation
        folder = out/'engineering'/'trust_continuation'
        extra['trust_continuation'] = _engineering_step(
            out, manifest, 'trust_continuation', budget,
            lambda: check_continuation(folder, manifest, cfg, dev_cases[0]),
            lambda row: verify_continuation(folder, row), after_step)
    return dict(tests=test['stdout'].strip().splitlines()[-1],
                certified_environment_class=type(cert).__name__,
                all_candidates=len(cert.db.candidates), oracle_enabled=cert.oracle_enabled,
                lookahead_enabled=getattr(cert, 'lookahead_guard', None) is not None,
                controlled_ocp=controlled,
                complete_flights=rows, **extra)


def _probe_assignments(dev_cases):
    """Preselect both target strata at each of three macro time layers."""
    times = [0., 576., 1152.]
    by_scenario = defaultdict(dict)
    for case in dev_cases:
        by_scenario[case['scenario_id']][case['stratum']] = case
    names = sorted(by_scenario)
    if len(names) < 12 or any(len(by_scenario[name]) != 2 for name in names[:12]):
        raise ValueError('Probe needs 12 paired independent development scenarios')
    assignments = [(by_scenario[names[j]][('sampled_fixed_hull_inside' if j % 2 == 0
                                           else 'sampled_fixed_hull_outside')], times[j//4])
                   for j in range(12)]
    return assignments


def run_probe(out, manifest, cfg, dev_cases, workers, budget):
    parent = legacy_parent(cfg, True, manifest['id'])
    store = V4RStore(out/'probe', manifest, cfg, True)
    assignments = _probe_assignments(dev_cases)
    schedule = dict(schema='v4r-probe-schedule/1', experiment_id=manifest['id'],
                    assignments=[dict(case_id=case['case_id'],
                                      scenario_id=case['scenario_id'],
                                      target_id=case['target_id'], stratum=case['stratum'], t=t)
                                 for case, t in assignments])
    schedule['sha256'] = content_hash(schedule)
    _write_once(out/'probe'/'schedule.json', schedule)
    prefix = []
    _dispatch(out/'probe', manifest, cfg, parent, True,
              (dict(kind='prefix', case=case, times=[t]) for case, t in assignments),
              workers, budget, prefix.append)
    by_case = {row['case']: row for row in prefix}
    reached = [(case, t) for case, t in assignments if t in by_case[case['case_id']]['reached']]
    _dispatch(out/'probe', manifest, cfg, parent, True,
              (dict(kind='baseline', case=case, t=t) for case, t in reached),
              workers, budget)
    _dispatch(out/'probe', manifest, cfg, parent, True,
              (dict(kind='label', case=case, t=t, action_id=action.action_id)
               for case, t in reached for action in action_manifest(cfg, True)),
              workers, budget)
    labels = store.labels_for_parent(parent, compact=True,
                                     allowed_states=[(case['case_id'], t)
                                                     for case, t in reached])
    effects = [r['advantage'] for r in labels if r['action_id'] != r['baseline_action_id']]
    if not effects:
        raise RuntimeError('Probe had no complete reachable V4R action table')
    label_sizes = [store.store._plan_path(state['case'], state['t'], action.action_id).stat().st_size
                   for state in store.store.states()
                   for action in action_manifest(cfg, True)]
    forecast_count = expected_work(cfg)['maximum_alternative_suffixes']
    return dict(planned_states=len(assignments), reached_states=len(reached),
                unreachable_states=len(assignments)-len(reached),
                schedule_sha256=schedule['sha256'],
                labels=len(labels), positive=sum(x > 1e-9 for x in effects),
                negative=sum(x < -1e-9 for x in effects),
                neutral=sum(abs(x) <= 1e-9 for x in effects),
                mean_advantage=float(np.mean(effects)),
                measured_label_bytes=dict(min=min(label_sizes), median=float(np.median(label_sizes)),
                                          max=max(label_sizes)),
                projected_upper_work_label_storage_bytes_sample_range=[
                    forecast_count * min(label_sizes), forecast_count * max(label_sizes)],
                no_time_local_gains_added=True,
                warning='Probe is developer evidence; it does not establish independent policy gain')


def run_pilot(out, manifest, cfg, splits, workers, budget):
    seed = int(cfg['v4r']['training_seeds'][0])
    rounds = int(cfg['v4r']['pilot_rounds'])
    outcomes = {}
    for morph in (False, True):
        parent, records = train_rounds(out, manifest, cfg, splits, seed, morph,
                                       rounds, workers, budget)
        outcomes['morph' if morph else 'fixed'] = dict(
            rounds=len(records), accepted=sum(row['accepted'] for row in records),
            parent_policy_hash=parent.identity,
            reasons=[row['reason'] for row in records])
    passed = outcomes['morph']['accepted'] > 0
    return dict(status='PASS' if passed else 'INCONCLUSIVE',
                seed=seed, result=outcomes,
                rule='Morphing seed 17 needs at least one complete-gate adoption in its first four budgeted rounds')


def run_train(out, manifest, cfg, splits, workers, budget):
    seeds = cfg['v4r']['training_seeds']
    rounds = int(cfg['v4r']['max_api_rounds'])
    outputs = {}
    for seed in seeds:
        for morph in (False, True):
            parent, rows = train_rounds(out, manifest, cfg, splits, int(seed), morph,
                                        rounds, workers, budget)
            freeze_policy(out, manifest, cfg, int(seed), morph, parent)
            outputs[f'{"morph" if morph else "fixed"}_seed_{seed}'] = dict(
                rounds=len(rows), accepted=sum(row['accepted'] for row in rows),
                parent_policy_hash=parent.identity,
                reasons=[row['reason'] for row in rows])
    if len(outputs) != 10:
        raise RuntimeError('Five fit seeds times two geometry permissions were not frozen')
    return outputs


def run_evaluate(out, manifest, cfg, splits, workers, budget):
    from .report import validate_evaluation_outcomes
    from .stage_integrity import verify_flight_evidence

    test = splits['splits']['test']
    test_ids = [case['case_id'] for case in test]
    ntest = test_count(cfg)
    if len(test_ids) != ntest or len(set(test_ids)) != ntest:
        raise ValueError('Independent V4R test denominator changed')
    methods = []
    for name, morph, kind, seed in method_specs(cfg):
        parent = (legacy_parent(cfg, morph, manifest['id']) if kind == 'legacy' else
                  load_frozen_policy(out, manifest, cfg, seed, morph) if kind == 'rl' else None)
        methods.append((name, morph, parent))
    result = {}
    for name, morph, parent in methods:
        path = out/'evaluation'/f'{name}.json'
        cached = path.is_file()
        if cached:
            record = _read(path)
            raw = {k: v for k, v in record.items() if k != 'sha256'}
            if (record.get('schema') != 'v4r-independent-test/1' or
                    record.get('experiment_id') != manifest['id'] or
                    record.get('method') != name or
                    type(record.get('morph')) is not bool or record['morph'] != morph or
                    record.get('policy_hash') != (None if parent is None else parent.identity) or
                    record.get('sha256') != content_hash(raw)):
                raise IdentityMismatch('V4R evaluation record changed: '+str(path))
            outcomes = record.get('outcomes')
        else:
            outcomes = _flight_pairs(out/'evaluation', manifest, cfg, parent,
                                     test, workers, budget, evidence=True,
                                     method='strong_pc' if parent is None else 'policy',
                                     morph=morph)
        validate_evaluation_outcomes(outcomes, test_ids, method=name, cfg=cfg)
        for case in test:
            verify_flight_evidence(out, manifest, case, morph,
                                   None if parent is None else parent.identity,
                                   outcomes[case['case_id']])
        if not cached:
            record = dict(schema='v4r-independent-test/1', experiment_id=manifest['id'],
                          method=name, morph=morph, policy_hash=None if parent is None else parent.identity,
                          outcomes=outcomes, completed_at=_now())
            record['sha256'] = content_hash(record)
            _write_once(path, record)
        result[name] = dict(cases=ntest, path=str(path.relative_to(out)))
        print(f'V4R independent test: {name} {ntest}/{ntest}', flush=True)
    return result


def run(out, cfg, *, cpu_budget=64, workers='auto', through='report',
        max_wall_hours=None, max_core_hours=None, max_disk_gb=None):
    """Advance automatic gates, always preserving completed stages and raw failures."""
    if is_day(cfg):
        from .day import run_day
        return run_day(out, cfg, cpu_budget=cpu_budget, workers=workers, through=through,
                       max_wall_hours=max_wall_hours, max_core_hours=max_core_hours,
                       max_disk_gb=max_disk_gb)
    if through not in STAGES:
        raise ValueError('Unknown V4R stage gate')
    normalize_runtime_environment(cfg)
    if sys.platform != 'linux':
        raise RuntimeError('Formal V4R run is reserved for the Linux target server; use doctor locally')
    os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED'] = '1'
    from certified_flight import codegen
    if not codegen.enabled() or codegen.compiler() is None:
        raise RuntimeError('Formal V4R requires a working C compiler and compiled CasADi backend')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if workers != 'auto' and (int(workers) < 1 or int(workers) > int(cpu_budget)):
        raise ValueError('Worker request exceeds the global CPU budget')
    validate(cfg)
    from certified_flight.integrity import verify
    verify(ROOT)
    pools = thread_report()
    splits = split_manifest(cfg)
    # The training routines receive no independent-test records. The frozen
    # test list exists only in the manifest and is opened by run_evaluate.
    fitting_splits = dict(splits={key: splits['splits'][key]
                                  for key in ('train', 'acceptance')})
    resource = limits(out, cpu_budget)
    stable_resource = dict(cpu_budget=int(cpu_budget), logical_cpus=resource['logical_cpus'],
                           affinity_cpus=resource['affinity_cpus'],
                           cgroup_quota_cpus=resource['cgroup_quota_cpus'],
                           compiled_backend=codegen.toolchain_identity(codegen.compiler()),
                           numerical_threadpools=pools)
    pre_manifest = make_identity(cfg, splits, dict(**stable_resource, workers=1))
    budget = Budget(out, max_wall_hours, max_core_hours, max_disk_gb)
    with execution_lock(out):
        freeze_identity(out/'preflight_identity.json', pre_manifest)
        _write_once(out/'split_manifest.json', splits)
        engineering = _stage(out, 'engineering', pre_manifest['id'])
        if engineering is None:
            engineering = run_engineering(out, pre_manifest, cfg, splits['splits']['dev'], budget)
            _write_stage(out, 'engineering', pre_manifest['id'], engineering)
        else:
            for name in ('pytest', 'controlled_ocp', 'flight_fixed', 'flight_morph'):
                if not (out/'engineering'/'checks'/f'{name}.json').is_file():
                    raise IdentityMismatch('Completed engineering checkpoint is missing: '+name)
            verified = run_engineering(out, pre_manifest, cfg, splits['splits']['dev'], budget)
            if content_hash(verified) != content_hash(engineering):
                raise IdentityMismatch('Completed engineering differs from its verified evidence')
        if through == 'engineering':
            budget.checkpoint()
            return dict(stage='engineering', result=engineering)
        benchmark = _stage(out, 'benchmark', pre_manifest['id'])
        if benchmark is None:
            def load_started(count):
                budget.begin(count, 'benchmark')
            def load_ended(count, wall):
                budget.add(wall, count)
            benchmark = run_benchmark(out/'benchmark', pre_manifest, cfg,
                                      splits['splits']['dev'], cpu_budget, budget.stop,
                                      None if workers == 'auto' else int(workers),
                                      load_started, load_ended)
            _write_stage(out, 'benchmark', pre_manifest['id'], benchmark)
        else:
            from .benchmark import validate_completed_benchmark
            validate_completed_benchmark(out/'benchmark', pre_manifest, benchmark)
        budget.set_worker_memory_guard(benchmark['measured_worker_peak_bytes'], cpu_budget)
        worker_count = int(benchmark['selected_workers'])
        if workers != 'auto' and worker_count != int(workers):
            raise IdentityMismatch('Measured worker selection differs from requested value')
        if through == 'benchmark':
            budget.checkpoint()
            return dict(stage='benchmark', result=benchmark)
        manifest = make_identity(cfg, splits, dict(**stable_resource, workers=worker_count))
        freeze_identity(out/'identity.json', manifest)
        probe = _stage(out, 'probe', manifest['id'])
        if probe is None:
            probe = run_probe(out, manifest, cfg, splits['splits']['dev'], worker_count, budget)
            _write_stage(out, 'probe', manifest['id'], probe)
        else:
            from .stage_integrity import verify_probe
            verify_probe(out, manifest, cfg, splits['splits']['dev'], probe)
        if through == 'probe':
            budget.checkpoint()
            return dict(stage='probe', result=probe)
        pilot = _stage(out, 'pilot', manifest['id'])
        if pilot is None:
            pilot = run_pilot(out, manifest, cfg, fitting_splits, worker_count, budget)
            _write_stage(out, 'pilot', manifest['id'], pilot)
        else:
            _require_existing_rounds(out, cfg, cfg['v4r']['training_seeds'][:1],
                                     int(cfg['v4r']['pilot_rounds']))
            if content_hash(run_pilot(out, manifest, cfg, fitting_splits,
                                      worker_count, budget)) != content_hash(pilot):
                raise IdentityMismatch('Completed V4R pilot differs from its round evidence')
        if pilot['status'] != 'PASS':
            budget.checkpoint()
            return dict(stage='pilot', status='INCONCLUSIVE', reason=pilot['rule'], result=pilot)
        if through == 'pilot':
            budget.checkpoint()
            return dict(stage='pilot', result=pilot)
        training = _stage(out, 'train', manifest['id'])
        if training is None:
            training = run_train(out, manifest, cfg, fitting_splits, worker_count, budget)
            _write_stage(out, 'train', manifest['id'], training)
        else:
            _require_existing_rounds(out, cfg, cfg['v4r']['training_seeds'],
                                     int(cfg['v4r']['max_api_rounds']))
            if content_hash(run_train(out, manifest, cfg, fitting_splits,
                                      worker_count, budget)) != content_hash(training):
                raise IdentityMismatch('Completed V4R training differs from its round evidence')
        if through == 'train':
            budget.checkpoint()
            return dict(stage='train', result=training)
        evaluation = _stage(out, 'evaluate', manifest['id'])
        if evaluation is None:
            evaluation = run_evaluate(out, manifest, cfg, splits, worker_count, budget)
            _write_stage(out, 'evaluate', manifest['id'], evaluation)
        else:
            from .stage_integrity import verify_evaluation
            verify_evaluation(out, manifest, cfg, splits['splits']['test'], evaluation)
        if through == 'evaluate':
            budget.checkpoint()
            return dict(stage='evaluate', result=evaluation)
        report = _stage(out, 'report', manifest['id'])
        if report is None:
            from .report import build_report
            report = build_report(out, manifest, cfg, splits['splits']['test'])
            _write_stage(out, 'report', manifest['id'],
                         dict(path='V4R_REPORT_ZH.md', report_hash=report['sha256'],
                              markdown_sha256=file_sha256(out/'V4R_REPORT_ZH.md')))
        else:
            from .stage_integrity import verify_evaluation, verify_report
            methods = verify_evaluation(out, manifest, cfg, splits['splits']['test'], evaluation)
            report = verify_report(out, manifest, cfg, splits['splits']['test'],
                                   report, methods)
        budget.checkpoint()
        return dict(stage='report', result=report)

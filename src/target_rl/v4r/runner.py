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

import numpy as np

from target_rl import config
from target_rl.joint_experiment import execution_lock
from target_rl.plan_identity import (IdentityMismatch, _write_once,
                                     build_experiment_identity, content_hash,
                                     freeze_identity, verify_identity)

from .actions import action_manifest
from .benchmark import run_benchmark
from .contracts import actor_contract, expected_work, split_manifest, validate
from .learning import fit_stage, staged_parent
from .resources import limits, thread_report
from .rollout import legacy_parent, parent_from_manifest
from .scheduler import dispatch
from .store import V4RStore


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
    if not PROTOCOL.is_file():
        raise FileNotFoundError('Frozen V4R protocol is missing')
    protocol = dict(schema='v4r-protocol/1', actor=actor_contract(cfg),
                    split_manifest_sha256=splits['sha256'],
                    dev_cases_sha256=content_hash(splits['splits']['dev']),
                    test_cases_sha256=content_hash(splits['splits']['test']),
                    work=expected_work(cfg),
                    text=PROTOCOL.read_text(encoding='utf-8'))
    manifest = build_experiment_identity(
        cfg, dict(morph=actor_contract(cfg)['action_morph'],
                  fixed=actor_contract(cfg)['action_fixed']),
        splits['splits']['train'], splits['splits']['acceptance'],
        protocol=protocol, root=ROOT, resources=resources,
        extra_paths=['experiments/v4r/PROTOCOL.md', 'requirements-v4r-lock.txt',
                     cfg['v4r']['region_file']],
        require_clean=require_clean)
    if manifest['dependencies']['candidate_count'] != 2091 or manifest['dependencies']['candidate_mode'] != 'all':
        raise IdentityMismatch('V4R identity did not bind all 2091 source candidates')
    return manifest


def doctor(cfg, out, cpu_budget, workers, *, require_clean=False):
    from certified_flight.integrity import verify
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
                worker_request=workers, action_counts=dict(morph=31, fixed=6),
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
        self._disk_checked = 0.0
        self._disk_exceeded = False
        self.signal = None
        for name in (signal.SIGINT, signal.SIGTERM):
            signal.signal(name, self._signal)

    def _signal(self, number, frame):
        self.signal = number

    def stop(self):
        elapsed = time.monotonic()-self.started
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
        self.estimated_core_seconds += float(wall_s) * int(workers)
        self.checkpoint()

    def checkpoint(self):
        path = self.out/'budget_state.json'
        record = dict(schema='v4r-budget-state/1',
                      wall_seconds=self.prior_wall_seconds+time.monotonic()-self.started,
                      core_seconds=self.estimated_core_seconds,
                      signal=self.signal, updated_at=_now())
        temp = path.with_name(path.name+'.writing')
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        os.replace(temp, path)


def _dispatch(out, manifest, cfg, parent, morph, jobs, workers, budget, on_result=None):
    if budget.stop():
        raise InterruptedError('V4R resource or signal checkpoint reached')
    budget.active_workers = int(workers)
    budget.active_started = time.monotonic()
    try:
        result = dispatch(out, manifest, cfg, None if parent is None else parent.manifest,
                          morph, jobs, workers, stop=budget.stop, on_result=on_result)
    finally:
        budget.add(time.monotonic()-budget.active_started, workers)
        budget.active_started = None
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
        scenario_id = names[(round_number*n+j) % len(names)]
        stratum = 'sampled_fixed_hull_inside' if (round_number+j) % 2 == 0 else 'sampled_fixed_hull_outside'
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
    prefix = []
    _dispatch(out, manifest, cfg, parent, morph,
              (dict(kind='prefix', case=case, times=times) for case in batch),
              workers, budget, prefix.append)
    # Completion order is irrelevant; result case IDs, never zip order, bind snapshots.
    reached_by_case = {row['case']: row['reached'] for row in prefix}
    reachable = [(case, t) for case in batch for t in reached_by_case[case['case_id']]]
    _dispatch(out, manifest, cfg, parent, morph,
              (dict(kind='baseline', case=case, t=t) for case, t in reachable),
              workers, budget)
    tasks = (dict(kind='label', case=case, t=t, action_id=action.action_id)
             for case, t in reachable for action in action_manifest(cfg, morph))
    result = _dispatch(out, manifest, cfg, parent, morph, tasks, workers, budget)
    return dict(cases=len(batch), reachable_states=len(reachable),
                unreachable_states=len(batch)*len(times)-len(reachable),
                action_labels=result['completed'], times=times)


def _flight_pairs(out, manifest, cfg, parent, cases, workers, budget, *, evidence=False,
                  method='policy', morph=None):
    morph = bool(parent.manifest['morph']) if parent is not None else bool(morph)
    rows = []
    _dispatch(out, manifest, cfg, parent, morph,
              (dict(kind='flight', case=case, method=method, evidence=evidence) for case in cases),
              workers, budget, rows.append)
    by_case = {row['case']: row['outcome'] for row in rows}
    if set(by_case) != {case['case_id'] for case in cases}:
        raise RuntimeError('V4R full-flight evaluation denominator is incomplete')
    return by_case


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


def _read_round(path, identity, parent_hash):
    if not path.is_file():
        return None
    row = _read(path)
    raw = {key: value for key, value in row.items() if key != 'sha256'}
    if (row.get('schema') != 'v4r-api-round/1' or row.get('experiment_id') != identity or
            row.get('parent_policy_hash') != parent_hash or row.get('sha256') != content_hash(raw)):
        raise IdentityMismatch('Existing V4R API round changed: '+str(path))
    return row


def train_rounds(out, manifest, cfg, splits, seed, morph, stop_round, workers, budget):
    """Resume one fit seed and geometry permission; rejected rounds still count."""
    parent = legacy_parent(cfg, morph, manifest['id'])
    store = V4RStore(out/'training', manifest, cfg, morph)
    acceptance = splits['splits']['acceptance']
    training = splits['splits']['train']
    completed = []
    for index in range(int(stop_round)):
        path = _round_path(out, seed, morph, index)
        existing = _read_round(path, manifest['id'], parent.identity)
        if existing is not None:
            if existing['accepted']:
                parent = staged_parent(parent, existing['candidate_stage'], cfg)
            completed.append(existing)
            continue
        if budget.stop():
            raise InterruptedError('V4R stopped before starting the next API round')
        batch = _selected_batch(training, index, cfg)
        times = _round_times(index, cfg)
        label_work = _label_batch(out/'training', manifest, cfg, parent, batch,
                                  times, workers, budget)
        labels = store.labels_for_parent(parent, compact=True)
        n_scenarios = len({row['scenario_id'] for row in labels})
        candidate_stage = None
        train_gate = accept_gate = None
        accepted = False
        if n_scenarios >= int(cfg['v4r']['min_labeled_scenarios']):
            candidate_stage = fit_stage(labels, parent, cfg, int(seed)*100+index)
            if candidate_stage['validation']['passed']:
                candidate = staged_parent(parent, candidate_stage, cfg)
                base_train = _flight_pairs(out/'training', manifest, cfg, parent,
                                           training, workers, budget)
                cand_train = _flight_pairs(out/'training', manifest, cfg, candidate,
                                           training, workers, budget)
                train_gate = _paired_gate(base_train, cand_train, 0.0)
                if train_gate['accepted']:
                    base_accept = _flight_pairs(out/'training', manifest, cfg, parent,
                                                acceptance, workers, budget)
                    cand_accept = _flight_pairs(out/'training', manifest, cfg, candidate,
                                                acceptance, workers, budget)
                    accept_gate = _paired_gate(base_accept, cand_accept,
                                               float(cfg['v4r']['acceptance_min_gain']))
                    accepted = accept_gate['accepted']
        reason = ('ACCEPTED' if accepted else
                  'INSUFFICIENT_SCENARIOS' if n_scenarios < cfg['v4r']['min_labeled_scenarios'] else
                  'GROUPED_DECISION_GATE' if not candidate_stage['validation']['passed'] else
                  'FULL_TRAIN_GATE' if train_gate is None or not train_gate['accepted'] else
                  'FULL_ACCEPTANCE_GATE')
        row = dict(schema='v4r-api-round/1', experiment_id=manifest['id'],
                   fit_seed=int(seed), morph=bool(morph), index=index,
                   parent_policy_hash=parent.identity,
                   label_work=label_work, labels_current_parent=len(labels),
                   independent_scenarios=n_scenarios,
                   candidate_stage=candidate_stage,
                   train_gate=train_gate, acceptance_gate=accept_gate,
                   accepted=bool(accepted), reason=reason, completed_at=_now())
        row['sha256'] = content_hash(row)
        _write_once(path, row)
        completed.append(row)
        print(f'V4R seed={seed} morph={morph} round={index+1}: {reason}; '
              f'labels={len(labels)}, scenarios={n_scenarios}', flush=True)
        if accepted:
            parent = candidate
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


def run_engineering(out, manifest, cfg, dev_cases, budget):
    suite = ('tests/test_v4c.py', 'tests/test_v4d.py', 'tests/test_v4e.py',
             'tests/test_v4e_plan.py', 'tests/test_plan_identity.py',
             'tests/test_plan_evidence.py', 'tests/test_plan_experiment.py',
             'tests/test_plan_learning.py', 'tests/test_plan_report.py',
             'tests/test_joint_plan.py', 'tests/test_v4r.py')
    log = out/'engineering'/'pytest.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TARGET_RL_CONFIG='configs/v4r_full.yaml',
               PYTHONPATH=str(ROOT/'src'))
    started = time.perf_counter()
    test = subprocess.run([sys.executable, '-m', 'pytest', '-q', *suite], cwd=ROOT,
                          env=env, capture_output=True, text=True, encoding='utf-8',
                          errors='replace')
    _write_once(log.with_suffix('.json'), dict(command=[sys.executable, '-m', 'pytest', '-q', *suite],
                                               exit_code=test.returncode,
                                               stdout=test.stdout, stderr=test.stderr,
                                               wall_s=time.perf_counter()-started))
    if test.returncode:
        raise RuntimeError('V4R engineering tests failed; full output: '+str(log.with_suffix('.json')))
    from target_rl.chain import core
    from certified_flight.environment import CertifiedFlightEnvironment
    cert = core(False)['env']
    if (not isinstance(cert, CertifiedFlightEnvironment) or not cert.oracle_enabled or
            len(cert.db.candidates) != 2091):
        raise RuntimeError('Engineering used an incomplete or noncertified physical chain')
    from .actions import low_level_action
    from .flights import new_flight
    controlled = new_flight(dev_cases[0], True)
    controller = cert.controller
    original_predict = controller.predict
    injected = [False]
    def reject_once(context, head):
        if not injected[0]:
            injected[0] = True
            raise RuntimeError('controlled V4R surrogate refusal')
        return original_predict(context, head)
    controller.predict = reject_once
    try:
        controlled.step(low_level_action(controlled, action_manifest(cfg, True)[-1], cfg))
    finally:
        controller.predict = original_predict
    audit = controlled._evidence_stats
    if (not injected[0] or controlled.t != 12.0 or controlled.done or
            audit['oracle_attempts'] != 1 or audit['oracle_accepted'] != 1 or
            audit['oracle_solver_calls']['pre'] < 1 or
            audit['oracle_solver_calls']['post'] < 1 or
            audit['channels'].get('TRUE_DUAL_OCP_ON_DEMAND') != 1 or
            audit['nominal_audit_rejections'] != 0):
        raise RuntimeError('Controlled true-OCP takeover or its independent audit failed')
    cases = dev_cases[:1]
    rows = {}
    for morph in (False, True):
        parent = legacy_parent(cfg, morph, manifest['id'])
        store = V4RStore(out/'engineering', manifest, cfg, morph)
        row = store.flight(cases[0], 'policy', parent, evidence=True)
        result = row['outcome']['result']
        rows['morph' if morph else 'fixed'] = result
        if not morph and result['n_switches'] != 0:
            raise RuntimeError('Fixed-geometry engineering flight changed shape')
        if result['t_end'] < 1200-1e-7 or result['reason'] != 'END':
            raise RuntimeError('Engineering full flight did not complete 1200 s: '+
                               ('morph' if morph else 'fixed')+' '+str(result['reason']))
    return dict(tests=test.stdout.strip().splitlines()[-1],
                certified_environment_class=type(cert).__name__,
                all_candidates=len(cert.db.candidates), oracle_enabled=cert.oracle_enabled,
                controlled_ocp=dict(t_end=controlled.t, oracle_attempts=audit['oracle_attempts'],
                                    oracle_accepted=audit['oracle_accepted'],
                                    solver_calls=audit['oracle_solver_calls'],
                                    audit_rejections=audit['nominal_audit_rejections']),
                complete_flights=rows)


def run_probe(out, manifest, cfg, dev_cases, workers, budget):
    parent = legacy_parent(cfg, True, manifest['id'])
    store = V4RStore(out/'probe', manifest, cfg, True)
    times = [0., 576., 1152.]
    cases = [dev_cases[2*j] for j in range(12)]
    assignments = [(case, times[j//4]) for j, case in enumerate(cases)]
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
    labels = store.labels_for_parent(parent, compact=True)
    effects = [r['advantage'] for r in labels if r['action_id'] != r['baseline_action_id']]
    if not effects:
        raise RuntimeError('Probe had no complete reachable V4R action table')
    label_sizes = [store.store._plan_path(state['case'], state['t'], action.action_id).stat().st_size
                   for state in store.store.states()
                   for action in action_manifest(cfg, True)]
    forecast_count = expected_work(cfg)['maximum_alternative_suffixes']
    return dict(planned_states=len(assignments), reached_states=len(reached),
                unreachable_states=len(assignments)-len(reached),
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
    test = splits['splits']['test']
    if len(test) != 1024:
        raise ValueError('Independent V4R test denominator changed')
    methods = []
    for morph in (False, True):
        suffix = 'morph' if morph else 'fixed'
        methods.append((f'legacy_{suffix}', morph, legacy_parent(cfg, morph, manifest['id'])))
        methods.append((f'strong_pc_{suffix}', morph, None))
        for seed in cfg['v4r']['training_seeds']:
            methods.append((f'rl_{suffix}_s{seed}', morph,
                            load_frozen_policy(out, manifest, cfg, seed, morph)))
    result = {}
    for name, morph, parent in methods:
        path = out/'evaluation'/f'{name}.json'
        if path.is_file():
            record = _read(path)
            raw = {k: v for k, v in record.items() if k != 'sha256'}
            if (record.get('experiment_id') != manifest['id'] or
                    record.get('sha256') != content_hash(raw) or
                    len(record.get('outcomes', {})) != 1024):
                raise IdentityMismatch('V4R evaluation record changed: '+str(path))
        else:
            outcomes = _flight_pairs(out/'evaluation', manifest, cfg, parent,
                                     test, workers, budget, evidence=True,
                                     method='strong_pc' if parent is None else 'policy',
                                     morph=morph)
            record = dict(schema='v4r-independent-test/1', experiment_id=manifest['id'],
                          method=name, morph=morph, policy_hash=None if parent is None else parent.identity,
                          outcomes=outcomes, completed_at=_now())
            record['sha256'] = content_hash(record)
            _write_once(path, record)
        result[name] = dict(cases=1024, path=str(path.relative_to(out)))
        print(f'V4R independent test: {name} 1024/1024', flush=True)
    return result


def run(out, cfg, *, cpu_budget=64, workers='auto', through='report',
        max_wall_hours=None, max_core_hours=None, max_disk_gb=None):
    """Advance automatic gates, always preserving completed stages and raw failures."""
    if through not in STAGES:
        raise ValueError('Unknown V4R stage gate')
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
        if through == 'engineering':
            budget.checkpoint()
            return dict(stage='engineering', result=engineering)
        benchmark = _stage(out, 'benchmark', pre_manifest['id'])
        if benchmark is None:
            def load_started(count):
                budget.active_workers = int(count)
                budget.active_started = time.monotonic()
            def load_ended(count, wall):
                budget.add(wall, count)
                budget.active_started = None
            benchmark = run_benchmark(out/'benchmark', pre_manifest, cfg,
                                      splits['splits']['dev'], cpu_budget, budget.stop,
                                      None if workers == 'auto' else int(workers),
                                      load_started, load_ended)
            _write_stage(out, 'benchmark', pre_manifest['id'], benchmark)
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
        if through == 'probe':
            budget.checkpoint()
            return dict(stage='probe', result=probe)
        pilot = _stage(out, 'pilot', manifest['id'])
        if pilot is None:
            pilot = run_pilot(out, manifest, cfg, fitting_splits, worker_count, budget)
            _write_stage(out, 'pilot', manifest['id'], pilot)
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
        if through == 'train':
            budget.checkpoint()
            return dict(stage='train', result=training)
        evaluation = _stage(out, 'evaluate', manifest['id'])
        if evaluation is None:
            evaluation = run_evaluate(out, manifest, cfg, splits, worker_count, budget)
            _write_stage(out, 'evaluate', manifest['id'], evaluation)
        if through == 'evaluate':
            budget.checkpoint()
            return dict(stage='evaluate', result=evaluation)
        report = _stage(out, 'report', manifest['id'])
        if report is None:
            from .report import build_report
            report = build_report(out, manifest, cfg, splits['splits']['test'])
            _write_stage(out, 'report', manifest['id'],
                         dict(path='V4R_REPORT_ZH.md', report_hash=report['sha256']))
        budget.checkpoint()
        return dict(stage='report', result=report)

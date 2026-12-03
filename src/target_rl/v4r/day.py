"""Budgeted day experiment. No implicit expansion into the legacy full study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from target_rl.joint_experiment import execution_lock
from target_rl.plan_identity import IdentityMismatch, _write_once, content_hash, freeze_identity, file_sha256
from . import runner as R
from .contracts import validate, split_manifest, expected_work
from .day_benchmark import calibrate, forecast
from .profiles import assignments, coverage, training_modes, method_specs, is_trust
from .resources import limits, thread_report
from .rollout import legacy_parent


class DayBudget(R.Budget):
    def __init__(self, out, cfg, wall_hours=None, core_hours=None, disk_gb=None):
        day = cfg['v4r']['day']
        cap = day['total_wall_hours']
        if wall_hours is not None and float(wall_hours) > cap:
            raise ValueError('Day total budget cannot exceed the frozen 24 hour cap')
        super().__init__(out, cap if wall_hours is None else wall_hours, core_hours, disk_gb)
        self.soft_s = day['training_soft_hours']*3600
        self.drain_s = day['drain_reserve_minutes']*60
        self.report_s = day['report_reserve_minutes']*60
        self.reserve_s = day['test_reserve_hours']*3600
        self.phase = 'preparation'
        self._idle_started = self.started

    def checkpoint(self):
        # Charge serial preparation/fitting/reporting as one allocated worker.
        # Active pool intervals retain the inherited wall * worker accounting.
        now = time.monotonic()
        if self.active_started is None:
            if self._idle_started is not None:
                self.estimated_core_seconds += max(0., now-self._idle_started)
            self._idle_started = now
        super().checkpoint()

    def begin(self, workers, label):
        if self.active_started is None:
            self.checkpoint()
            self._idle_started = None
        super().begin(workers, label)

    def elapsed(self):
        return self.prior_wall_seconds+time.monotonic()-self.started

    def stop(self):
        return (super().stop() or
                self.elapsed() >= self.wall_limit-self.drain_s-self.report_s or
                (self.phase == 'training' and self.elapsed() >= self.soft_s))

    def admission(self, round_s, final_s):
        elapsed = self.elapsed()
        reserve = max(self.reserve_s, final_s+self.drain_s+self.report_s)
        available = min(self.soft_s, self.wall_limit-reserve)-elapsed
        return dict(start_round=bool(not self.stop() and round_s <= available),
                    elapsed_s=elapsed, predicted_round_s=round_s,
                    remaining_training_s=available, reserved_test_and_drain_s=reserve,
                    remaining_total_s=self.wall_limit-elapsed)


def _stage_time(out, name, budget, operation):
    started = time.monotonic()
    try:
        return operation()
    finally:
        budget.checkpoint()
        # Append-only attempts: interrupted work is still charged, not overwritten.
        import uuid
        _write_once(out/'day_timing'/f'{name}_{uuid.uuid4().hex}.json', dict(
            stage=name, wall_s=time.monotonic()-started,
            cumulative_wall_s=budget.elapsed(), ended_at=R._now()))


def _completed_count(out, morph):
    count = 0
    while R._round_path(out, 17, morph, count).is_file():
        count += 1
    return count


def remaining_plan(out, budget, estimate):
    """Conservative preview only; each actual round still passes admission."""
    modes = [m for m in ('morph','fixed') if m in estimate['mode_rounds']]
    completed = {m:_completed_count(out, m=='morph') for m in modes}
    pending = [(m,i) for i in range(estimate.get('rounds_max', 3)) for m in modes if i >= completed[m]]
    reserved = max(budget.reserve_s, estimate['final_test_estimate_s']+budget.drain_s+budget.report_s)
    available = min(budget.soft_s, budget.wall_limit-reserved)-budget.elapsed()
    predicted = []
    for mode,index in pending:
        cost = estimate['mode_rounds'][mode]['total_s']
        if cost > available:
            break
        predicted.append(dict(mode=mode,index=index,predicted_s=cost))
        available -= cost
    return dict(completed_rounds=completed, remaining_rounds=len(pending),
                conservatively_fitting_next_rounds=predicted, test_and_drain_reserved_s=reserved,
                full_final_case_reference=estimate.get('final_test_flights',768),
                remaining_maximum_estimated_s=sum(estimate['mode_rounds'][m]['total_s']
                                                for m,_ in pending)+estimate['final_test_estimate_s'],
                note='Conservative preview, no cache/rejection discount and no long-tail guarantee')


def train_day(out, manifest, cfg, splits, workers, budget, estimate):
    records = {}
    decisions = []
    stopped = None
    for index in range(cfg['v4r']['max_api_rounds']):
        for morph in training_modes(cfg):
            mode = 'morph' if morph else 'fixed'
            done = R._round_path(out, 17, morph, index).exists()
            admission = budget.admission(estimate['mode_rounds'][mode]['total_s'],
                                         estimate['final_test_estimate_s'])
            if not done and not admission['start_round']:
                stopped = 'TRAINING_SOFT_DEADLINE_OR_TEST_RESERVE'
                decisions.append(dict(mode=mode, round=index, **admission))
                break
            decisions.append(dict(mode=mode, round=index, cached=done, **admission))
            budget.phase = 'training'
            try:
                R.train_rounds(out, manifest, cfg, splits, 17, morph, index+1, workers, budget)
            except InterruptedError:
                if budget.signal is not None or budget._disk_exceeded or not budget.stop():
                    raise
                stopped = 'TRAINING_BUDGET_DRAINED_AT_CHECKPOINT'
                break
        if stopped:
            break
    budget.phase = 'freeze'
    for morph in training_modes(cfg):
        mode = 'morph' if morph else 'fixed'
        count = _completed_count(out, morph)
        # Completed rounds only: validate frozen labels and gates without new flight.
        parent, rows = R.train_rounds(out, manifest, cfg, splits, 17, morph, count, workers, budget)
        R.freeze_policy(out, manifest, cfg, 17, morph, parent)
        records[mode] = dict(rounds=count, accepted=sum(r['accepted'] for r in rows),
                             reasons=[r['reason'] for r in rows], parent_policy_hash=parent.identity)
    return dict(status='ACCEPTED_IMPROVEMENT' if any(r['accepted'] for r in records.values())
                else 'NO_ACCEPTED_IMPROVEMENT', result=records, stop_reason=stopped,
                decisions=decisions, independent_training_seeds=1, ensemble_members=5)


def verify_training(out, manifest, cfg, splits, workers, budget, row):
    if set(row['result']) != {'morph' if m else 'fixed' for m in training_modes(cfg)}:
        raise IdentityMismatch('Day training has an incomplete policy set')
    for morph in training_modes(cfg):
        mode = 'morph' if morph else 'fixed'
        expected = row['result'][mode]
        n = expected['rounds']
        if not 0 <= n <= cfg['v4r']['max_api_rounds'] or _completed_count(out, morph) != n:
            raise IdentityMismatch('Day completed-round count changed')
        parent, records = R.train_rounds(out, manifest, cfg, splits, 17, morph, n, workers, budget)
        if expected != dict(rounds=n, accepted=sum(x['accepted'] for x in records),
                            reasons=[x['reason'] for x in records], parent_policy_hash=parent.identity):
            raise IdentityMismatch('Day round history changed')
        if R.load_frozen_policy(out, manifest, cfg, 17, morph).identity != parent.identity:
            raise IdentityMismatch('Day frozen policy changed')


def incomplete_report(out, manifest, cfg, splits, status, reason):
    """No aggregate hit-rate for a partial test denominator."""
    from .store import V4RStore
    methods = {}
    for morph in (False, True):
        mode = 'morph' if morph else 'fixed'
        frozen = out/'policies'/f'{mode}_seed_17.json'
        policy = R.load_frozen_policy(out, manifest, cfg, 17, morph) if frozen.exists() else None
        for name, parent in [(f'legacy_{mode}', legacy_parent(cfg, morph, manifest['id'])),
                             (f'strong_pc_{mode}', None), (f'rl_{mode}_s17', policy)]:
            if name not in {s[0] for s in method_specs(cfg)}:
                continue
            completed = {}
            if name.startswith('rl_') and policy is None:
                methods[name] = dict(planned=128, completed=0, not_completed=128, policy_frozen=False)
                continue
            store = V4RStore(out/'evaluation', manifest, cfg, morph)
            for case in splits['splits']['test']:
                key = dict(case=case['case_id'], method='strong_pc' if parent is None else 'policy',
                           policy_hash=None if parent is None else parent.identity, evidence=True, morph=morph)
                if store.store.read_result('flights', key, content_hash(key)) is not None:
                    completed[case['case_id']] = store.read_verified_flight(
                        case, key['method'], parent, evidence=True)['outcome']['result']
            methods[name] = dict(planned=128, completed=len(completed), not_completed=128-len(completed),
                                 hits=sum(r['hit'] for r in completed.values()),
                                 scientific_failures=sum(r['total_failure'] for r in completed.values()),
                                 physical_violations=sum(r['physical_violation'] for r in completed.values()),
                                 outcomes=completed)
    from .day_report import attempt_inventory
    record = dict(status=status, reason=reason, experiment_id=manifest['id'], methods=methods,
                  physical_attempts=attempt_inventory(out),
                  completed_rounds={('morph' if m else 'fixed'):_completed_count(out,m) for m in training_modes(cfg)},
                  report_note='INCOMPLETE: no full-denominator success rate or method comparison')
    # Version by contents so a later verified resume cannot overwrite prior evidence.
    _write_once(out/'day_status'/(content_hash(record)+'.json'), record)
    from .report import _write_text_once
    _write_text_once(out/'day_status'/(content_hash(record)+'.md'),
        '# V4R 首日未完整完成\n\n状态：'+status+'。\n\n原因：'+str(reason)+
        '\n\n各方法完整结果计数：'+str({k:{f:r[f] for f in ('planned','completed','not_completed')}
                                      for k,r in methods.items()})+
        '\n\n未完成案例不计科学失败；不计算完整命中率。逐案例与尝试分类见同名JSON。\n')
    return record


def run_day(out, cfg, *, cpu_budget, workers, through, max_wall_hours=None,
            max_core_hours=None, max_disk_gb=None):
    if through not in ('engineering', 'benchmark', 'train', 'evaluate', 'report'):
        raise ValueError('Day stages: engineering, benchmark, train, evaluate, report (no legacy pilot)')
    if sys.platform != 'linux':
        raise RuntimeError('Formal day run requires the Linux target; local validation has a separate script')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    budget = DayBudget(out, cfg, max_wall_hours, max_core_hours, max_disk_gb)
    R.normalize_runtime_environment(cfg)
    os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED'] = '1'
    from certified_flight import codegen
    from certified_flight.integrity import verify
    if not codegen.enabled() or not codegen.compiler():
        raise RuntimeError('Day profile requires the original compiled certified backend')
    validate(cfg)
    verify(R.ROOT)
    pools = thread_report()
    allocation = limits(out, cpu_budget)
    count = allocation['effective_cpu_limit'] if workers == 'auto' else int(workers)
    if not 1 <= count <= allocation['effective_cpu_limit']:
        raise ValueError('Workers exceed actual allocation/affinity/cgroup limit')
    resources = dict(cpu_budget=cpu_budget, workers=count,
                     logical_cpus=allocation['logical_cpus'], affinity_cpus=allocation['affinity_cpus'],
                     cgroup_quota_cpus=allocation['cgroup_quota_cpus'], slurm_cpus=allocation['slurm_cpus'],
                     compiled_backend=codegen.toolchain_identity(codegen.compiler()), numerical_threadpools=pools,
                     day_budget=dict(wall_hours=budget.wall_limit/3600, core_hours=max_core_hours, disk_gb=max_disk_gb))
    splits = split_manifest(cfg)
    fitting = dict(splits={k: splits['splits'][k] for k in ('train', 'acceptance')})
    manifest = R.make_identity(cfg, splits, resources)
    with execution_lock(out):
        freeze_identity(out/'identity.json', manifest)
        _write_once(out/'split_manifest.json', splits)
        _write_once(out/'day_workload.json', dict(work=expected_work(cfg),
                    schedules=[dict(index=i, assignments=assignments(fitting['splits']['train'], i, cfg),
                                    coverage=coverage(assignments(fitting['splits']['train'], i, cfg))) for i in range(cfg['v4r']['max_api_rounds'])]))
        try:
            engineering = _stage_time(out, 'engineering', budget,
                lambda: R.run_engineering(out, manifest, cfg, splits['splits']['dev'], budget))
            saved = R._stage(out, 'engineering', manifest['id'])
            if saved is None:
                R._write_stage(out, 'engineering', manifest['id'], engineering)
            elif saved != engineering:
                raise IdentityMismatch('Day engineering marker differs')
            if through == 'engineering':
                return dict(stage=through, result=engineering)
            saved = R._stage(out, 'benchmark', manifest['id'])
            measurement = _stage_time(out, 'benchmark', budget, lambda: calibrate(
                out/'day_benchmark', manifest, cfg, splits['splits']['dev'], count, cpu_budget,
                budget, verify_only=saved is not None))
            if saved is None:
                R._write_stage(out, 'benchmark', manifest['id'], measurement)
            elif measurement != saved:
                raise IdentityMismatch('Day calibration changed')
            budget.set_worker_memory_guard(measurement['measured_worker_peak_bytes'], cpu_budget)
            estimate = forecast(cfg, measurement, count)
            _write_once(out/'day_forecast.json', estimate)
            print(json.dumps(dict(allocation=allocation, measured_mode_costs=measurement.get('modes',{}),
                forecast=estimate, remaining=remaining_plan(out,budget,estimate)), ensure_ascii=False), flush=True)
            if through == 'benchmark':
                return dict(stage=through, result=measurement)
            training = R._stage(out, 'train', manifest['id'])
            if training is None:
                minimum = sum(x['total_s'] for x in estimate['mode_rounds'].values())
                admission = budget.admission(minimum, estimate['final_test_estimate_s'])
                # Once training has begun, an elapsed deadline means freeze, not
                # a retroactive claim that the original admission was infeasible.
                has_started = any((out/'rounds').glob('*/seed_17/schedule_*.json'))
                if not has_started and not admission['start_round']:
                    return incomplete_report(out, manifest, cfg, splits, 'BUDGET_INFEASIBLE', admission)
                training = _stage_time(out, 'train', budget, lambda: train_day(
                    out, manifest, cfg, fitting, count, budget, estimate))
                R._write_stage(out, 'train', manifest['id'], training)
            else:
                verify_training(out, manifest, cfg, fitting, count, budget, training)
            if through == 'train':
                return dict(stage=through, result=training)
            if is_trust(cfg) and training['result']['morph']['accepted'] == 0:
                decision = dict(status='NEEDS_REVISION', experiment_id=manifest['id'],
                                reason='NO_ACCEPTED_IMPROVEMENT', training=training,
                                independent_test_opened=False)
                _write_once(out/'trust_decision.json', decision)
                return decision
            budget.phase = 'evaluation'
            evaluation = _stage_time(out, 'evaluate', budget, lambda: R.run_evaluate(
                out, manifest, cfg, splits, count, budget))
            saved = R._stage(out, 'evaluate', manifest['id'])
            if saved is None:
                R._write_stage(out, 'evaluate', manifest['id'], evaluation)
            elif saved != evaluation:
                raise IdentityMismatch('Day evaluation marker differs')
            if through == 'evaluate':
                return dict(stage=through, result=evaluation)
            from .day_report import build_day_report
            report = _stage_time(out, 'report', budget, lambda: build_day_report(
                out, manifest, cfg, splits['splits']['test'], evaluation, training, estimate))
            marker = dict(path='V4R_DAY_REPORT_ZH.md', report_hash=report['sha256'],
                          markdown_sha256=file_sha256(out/'V4R_DAY_REPORT_ZH.md'))
            old = R._stage(out, 'report', manifest['id'])
            if old is None:
                R._write_stage(out, 'report', manifest['id'], marker)
            elif old != marker:
                raise IdentityMismatch('Day report changed')
            if is_trust(cfg):
                from .trust_learning import final_decision
                final_decision(out, manifest, cfg, splits['splits']['test'], evaluation)
            return dict(stage='report', result=report)
        except InterruptedError as exc:
            return incomplete_report(out, manifest, cfg, splits, 'INCOMPLETE', str(exc))
        except Exception as exc:
            # Persist the primary error even if inventory verification itself
            # detects additional corrupted evidence.
            error = dict(status='ENGINEERING_EXCEPTION', experiment_id=manifest['id'],
                         type=type(exc).__name__, message=str(exc))
            _write_once(out/'day_errors'/(content_hash(error)+'.json'), error)
            incomplete_report(out, manifest, cfg, splits, 'ENGINEERING_EXCEPTION',
                              dict(type=type(exc).__name__, message=str(exc)))
            raise
        finally:
            budget.checkpoint()

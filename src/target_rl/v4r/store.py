"""Immutable, one-branch-at-a-time V4R evidence on the existing PlanStore."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import time
import traceback
import uuid

from target_rl.plan_identity import (IdentityMismatch, PlanStore, _write_once,
                                     content_hash, file_sha256, snapshot_hash)
from target_rl.plan_evidence import snapshot_flight

from .actions import action_manifest
from .rollout import ParentPolicy, paired_label, run_from_snapshot


def _now():
    return datetime.now(timezone.utc).isoformat()


def _complete_gzip(path: Path):
    if not path.is_file():
        raise IdentityMismatch("Referenced branch evidence is missing: " + str(path))
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        last = None
        for line in stream:
            last = json.loads(line)
    if last is None or last.get('kind') != 'outcome':
        raise IdentityMismatch("Branch evidence has no final outcome footer: " + str(path))


class V4RStore:
    def __init__(self, out, experiment_manifest, cfg, morph):
        self.out = Path(out).resolve()
        self.cfg = cfg
        self.morph = bool(morph)
        self.options = action_manifest(cfg, morph)
        self.store = PlanStore(self.out / ('morph' if morph else 'fixed') / 'store',
                               experiment_manifest, plan_count=len(self.options))
        self.identity = experiment_manifest['id']

    def state_case(self, case_id, parent: ParentPolicy):
        if bool(parent.manifest['morph']) != self.morph:
            raise ValueError('Policy/geometry permission mismatch')
        return f'{case_id}_{parent.identity}'

    def save_snapshot(self, case, parent: ParentPolicy, env):
        """The stored state excludes timing-only evidence counters from its dynamics hash."""
        snap = snapshot_flight(env, include_evidence=False)
        state_case = self.state_case(case['case_id'], parent)
        self.store.register_state(state_case, env.t, snapshot_hash(snap),
                                  scenario_id=case['scenario_id'], target_id=case['target_id'],
                                  parent_policy_hash=parent.identity,
                                  checkpoint=snap)
        return state_case

    def read_snapshot(self, case, t, parent):
        header = self.store.read_state(self.state_case(case['case_id'], parent), t)
        if (header['parent_policy_hash'] != parent.identity or
                header['scenario_id'] != case['scenario_id'] or
                header['target_id'] != case['target_id'] or
                header['snapshot_hash'] != snapshot_hash(header['checkpoint'])):
            raise IdentityMismatch('V4R snapshot or parent changed')
        return header['checkpoint']

    def unreachable(self, case, t, parent, reason):
        key = dict(case=case['case_id'], t=float(t), parent=parent.identity)
        row = dict(schema='v4r-unreachable/1', experiment_id=self.identity,
                   key=key, reason=reason)
        self.store.write_result('unreachable', key, row, content_hash(key))

    def _attempt(self, key, operation):
        job_id = content_hash(dict(experiment=self.identity, geometry_permission=self.morph, job=key))
        folder = self.out / ('morph' if self.morph else 'fixed') / 'attempts' / job_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (uuid.uuid4().hex + '.json')
        start = time.perf_counter()
        started_at = _now()
        try:
            output = operation()
        except BaseException as exc:
            _write_once(path, dict(schema='v4r-attempt/1', job_id=job_id, key=key,
                                   started=started_at, wall_s=time.perf_counter()-start,
                                   status='ENGINEERING_EXCEPTION', exception=type(exc).__name__,
                                   message=str(exc), traceback=traceback.format_exc()))
            raise
        _write_once(path, dict(schema='v4r-attempt/1', job_id=job_id, key=key,
                               started=started_at, wall_s=time.perf_counter()-start,
                               status='COMPLETED', result_sha256=content_hash(output)))
        return output

    def baseline(self, case, t, parent):
        state_case = self.state_case(case['case_id'], parent)
        snapshot = self.read_snapshot(case, t, parent)
        key = dict(case=state_case, t=float(t), parent=parent.identity,
                   snapshot=snapshot_hash(snapshot), action='baseline')
        dependency = content_hash(key)
        cached = self.store.read_result('baselines', key, dependency)
        if cached is not None:
            return cached
        outcome = self._attempt(key, lambda: run_from_snapshot(snapshot, parent, self.cfg))
        self.store.write_result('baselines', key, outcome, dependency)
        return outcome

    def label(self, case, t, parent: ParentPolicy, action_id: int):
        state_case = self.state_case(case['case_id'], parent)
        existing = self.store.read_plan(state_case, t, action_id)
        if existing is not None:
            return existing['row']
        snapshot = self.read_snapshot(case, t, parent)
        base = self.baseline(case, t, parent)
        action = self.options[action_id]
        key = dict(case=state_case, t=float(t), snapshot=snapshot_hash(snapshot),
                   parent=parent.identity, action_id=action_id,
                   action_manifest_hash=content_hash(parent.manifest['action_manifest']))
        row = self._attempt(key, lambda: paired_label(
            snapshot, parent, action, self.cfg, experiment_id=self.identity,
            scenario_id=case['scenario_id'], target_id=case['target_id'],
            case_id=case['case_id'], baseline=base))
        self.store.write_plan(state_case, t, action_id, row, status='completed')
        return row

    def labels_for_parent(self, parent: ParentPolicy, *, compact=False):
        """Return only complete state tables for the current parent; never mix stages."""
        labels = []
        incomplete = []
        for state in self.store.states():
            if state.get('parent_policy_hash') != parent.identity:
                continue
            status = self.store.state_status(state['case'], state['t'])
            if not status['labels_complete']:
                incomplete.append(status)
                continue
            for action in self.options:
                record = self.store.read_plan(state['case'], state['t'], action.action_id)
                row = record['row']
                if compact:
                    keep = ('schema', 'experiment_id', 'scenario_id', 'target_id', 'case_id',
                            'snapshot_hash', 'parent_policy_hash', 'action_manifest_hash',
                            'action_id', 'baseline_action_id', 'observation', 'advantage')
                    labels.append({key: row[key] for key in keep} |
                                  {'baseline': {key: row['baseline'][key] for key in
                                                ('G', 'hit', 'reason', 't_end', 'range_km', 'V_end')},
                                   'full_record_sha256': content_hash(row)})
                else:
                    labels.append(row)
        if incomplete:
            raise IdentityMismatch('Incomplete V4R action tables: '+str(incomplete[:3]))
        return labels

    def flight(self, case, method, parent=None, *, evidence=False):
        """Full t=0 certified evaluation, never a nominal TargetFlight rollout."""
        from .flights import full_policy_flight, pc_flight
        policy_hash = None if parent is None else parent.identity
        key = dict(case=case['case_id'], method=method, policy_hash=policy_hash,
                   evidence=bool(evidence), morph=self.morph)
        dep = content_hash(key)
        cached = self.store.read_result('flights', key, dep)
        if cached is not None:
            if evidence:
                path = self.out / cached['evidence_file']
                _complete_gzip(path)
                if file_sha256(path) != cached['evidence_sha256']:
                    raise IdentityMismatch('Saved full-flight evidence changed')
            return cached
        job_id = content_hash(dict(experiment=self.identity, key=key))
        # A killed process may leave an incomplete gzip without a committed
        # result. Preserve that artifact and use a fresh path on resume.
        relative = (Path('morph' if self.morph else 'fixed')/'full_evidence'/
                    f'{job_id}.{uuid.uuid4().hex}.jsonl.gz')
        evidence_path = self.out/relative if evidence else None
        if method == 'strong_pc':
            operation = lambda: pc_flight(case, self.morph, self.cfg, evidence_path)
        else:
            if parent is None:
                raise ValueError('Policy flight needs a frozen parent')
            operation = lambda: full_policy_flight(case, parent, self.cfg, evidence_path)
        outcome = self._attempt(key, operation)
        row = dict(schema='v4r-full-flight/1', key=key, outcome=outcome)
        if evidence_path is not None:
            _complete_gzip(evidence_path)
            row['evidence_file'] = relative.as_posix()
            row['evidence_sha256'] = file_sha256(evidence_path)
        self.store.write_result('flights', key, row, dep)
        return row

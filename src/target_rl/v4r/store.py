"""Immutable, one-branch-at-a-time V4R evidence on the existing PlanStore."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
from pathlib import Path
import time
import traceback
import uuid

from target_rl.plan_identity import (IdentityMismatch, PlanStore, _write_once,
                                     content_hash, file_sha256, snapshot_hash)
from target_rl.plan_evidence import snapshot_flight

from .actions import action_manifest
from .rollout import ParentPolicy, paired_label, run_from_snapshot
from .validation import validate_payload
from .paired_evidence import strict_json


def _now():
    return datetime.now(timezone.utc).isoformat()


def _complete_gzip(path: Path):
    if not path.is_file():
        raise IdentityMismatch("Referenced branch evidence is missing: " + str(path))
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        last = None
        for line in stream:
            if last is not None and last.get('kind') == 'outcome':
                raise IdentityMismatch('Records after branch outcome footer: '+str(path))
            last = strict_json(line)
            if not isinstance(last, dict):
                raise IdentityMismatch('Invalid branch evidence record: '+str(path))
    if last is None or last.get('kind') != 'outcome':
        raise IdentityMismatch("Branch evidence has no final outcome footer: " + str(path))
    return last


def _validate_flight_wrapper(row, key, cfg):
    if (not isinstance(row, dict) or row.get('schema') != 'v4r-full-flight/1' or
            row.get('key') != key):
        raise IdentityMismatch('Completed V4R flight has a different nested identity')
    validate_payload(row, context=f'cached flight {key}', cfg=cfg)
    return row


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

    def _attempt(self, key, operation, *, publish=None):
        """Durably stage the exact validated output before acknowledging completion.

        A failed publication leaves the recoverable record in place. A successful
        PlanStore publication owns the full bytes, so only its digest need remain
        in the attempt log. Read-only prefix cache checks retain their own protocol.
        """
        job_id = content_hash(dict(experiment=self.identity, geometry_permission=self.morph, job=key))
        folder = self.out / ('morph' if self.morph else 'fixed') / 'attempts' / job_id
        folder.mkdir(parents=True, exist_ok=True)
        completed_hashes = set()
        ready = None
        staging = folder/'publication.pending'
        for prior_path in sorted(folder.glob('*.json')) + ([staging] if staging.exists() else []):
            prior = strict_json(prior_path.read_text(encoding='utf-8'))
            if (not isinstance(prior, dict) or prior.get('schema') not in ('v4r-attempt/1', 'v4r-attempt/2')
                    or prior.get('job_id') != job_id or
                    content_hash(prior.get('key')) != content_hash(key) or
                    prior.get('identity', self.identity) != self.identity or
                    (prior['schema'] == 'v4r-attempt/2' and
                     ('sha256' not in prior or 'identity' not in prior)) or
                    (prior_path == staging and (prior['schema'] != 'v4r-attempt/2' or
                                               prior.get('status') != 'COMPLETED' or
                                               'result' not in prior)) or
                    prior.get('status') not in ('COMPLETED', 'INTERRUPTED', 'ENGINEERING_EXCEPTION') or
                    ('sha256' in prior and prior['sha256'] != content_hash(
                        {field: value for field, value in prior.items() if field != 'sha256'}))):
                raise IdentityMismatch('V4R attempt identity changed: '+str(prior_path))
            if prior['status'] == 'ENGINEERING_EXCEPTION':
                raise RuntimeError(
                    f'V4R job {job_id} previously had an engineering exception; '
                    f'inspect {prior_path}: {prior.get("exception")}: {prior.get("message")}; '
                    'do not retry unchanged experiment identity')
            if prior['status'] == 'COMPLETED':
                digest = prior.get('result_sha256')
                if (not isinstance(digest, str) or len(digest) != 64 or
                        any(char not in '0123456789abcdef' for char in digest)):
                    raise IdentityMismatch('Completed V4R attempt has no valid result hash: '+str(prior_path))
                completed_hashes.add(digest)
                if 'result' in prior:
                    if digest != content_hash(prior['result']):
                        raise IdentityMismatch('Unpublished attempt payload changed: '+str(prior_path))
                    validate_payload(prior['result'], context=f'restored {key}', cfg=self.cfg)
                    ready = prior
        if len(completed_hashes) > 1:
            raise IdentityMismatch('Conflicting completed V4R attempts: '+str(folder))

        def publish_ready(attempt):
            result = attempt['result']
            marker = {k: v for k, v in attempt.items() if k not in ('sha256', 'result')}
            marker['sha256'] = content_hash(marker)
            # The staged bytes are already durable. Record the physical attempt
            # before publishing so even a crash immediately after the PlanStore
            # write cannot lose its timing or count. Publication is idempotent.
            _write_once(folder/'completed.json', marker)
            publish(result)
            # Only remove the staging copy after both immutable writes succeeded.
            staging.unlink(missing_ok=True)
            return result

        if ready is not None:
            return publish_ready(ready) if publish is not None else ready['result']
        if completed_hashes and key.get('kind') != 'prefix':
            # A legacy digest alone cannot establish which parts of a new result
            # changed. Do not rerun or poison the job with an engineering failure.
            raise IdentityMismatch('Completed attempt missing its published payload: '+str(folder))
        path = folder / (uuid.uuid4().hex + '.json')
        start = time.perf_counter()
        started_at = _now()
        try:
            output = operation()
            validate_payload(output, context=f'{key}', cfg=self.cfg)
        except BaseException as exc:
            status = ('INTERRUPTED' if isinstance(exc, (InterruptedError, KeyboardInterrupt))
                      else 'ENGINEERING_EXCEPTION')
            attempt = dict(schema='v4r-attempt/2', identity=self.identity,
                           job_id=job_id, key=key, started=started_at,
                           wall_s=time.perf_counter()-start, status=status,
                           exception=type(exc).__name__, message=str(exc),
                           traceback=traceback.format_exc())
            attempt['sha256'] = content_hash(attempt)
            _write_once(path, attempt)
            raise
        digest = content_hash(output)
        if completed_hashes:
            if digest not in completed_hashes:
                raise IdentityMismatch('Cached prefix differs from completed attempt: '+str(folder))
            return output
        attempt = dict(schema='v4r-attempt/2', identity=self.identity,
                       job_id=job_id, key=key, started=started_at,
                       wall_s=time.perf_counter()-start, status='COMPLETED',
                       result_sha256=digest)
        if key.get('kind') != 'prefix':
            attempt['result'] = output
        attempt['sha256'] = content_hash(attempt)
        if publish is not None:
            _write_once(staging, attempt)
            return publish_ready(attempt)
        _write_once(path, attempt)
        return output

    def baseline(self, case, t, parent):
        state_case = self.state_case(case['case_id'], parent)
        snapshot = self.read_snapshot(case, t, parent)
        key = dict(case=state_case, t=float(t), parent=parent.identity,
                   snapshot=snapshot_hash(snapshot), action='baseline')
        dependency = content_hash(key)
        cached = self.store.read_result('baselines', key, dependency)
        if cached is not None:
            validate_payload(cached, context=f'cached baseline {key}', cfg=self.cfg)
            return cached
        return self._attempt(key, lambda: run_from_snapshot(snapshot, parent, self.cfg),
                             publish=lambda output: self.store.write_result(
                                 'baselines', key, output, dependency))

    def label(self, case, t, parent: ParentPolicy, action_id: int):
        state_case = self.state_case(case['case_id'], parent)
        existing = self.store.read_plan(state_case, t, action_id)
        if existing is not None:
            validate_payload(existing['row'], context=f'cached label {state_case}/{t}/{action_id}', cfg=self.cfg)
            return existing['row']
        snapshot = self.read_snapshot(case, t, parent)
        base = self.baseline(case, t, parent)
        action = self.options[action_id]
        key = dict(case=state_case, t=float(t), snapshot=snapshot_hash(snapshot),
                   parent=parent.identity, action_id=action_id,
                   action_manifest_hash=content_hash(parent.manifest['action_manifest']))
        return self._attempt(key, lambda: paired_label(
            snapshot, parent, action, self.cfg, experiment_id=self.identity,
            scenario_id=case['scenario_id'], target_id=case['target_id'],
            case_id=case['case_id'], baseline=base),
            publish=lambda row: self.store.write_plan(state_case, t, action_id, row, status='completed'))

    def labels_for_parent(self, parent: ParentPolicy, *, compact=False, allowed_states=None):
        """Return only the caller's planned complete tables for this parent.

        Physical records may be shared across fit seeds. Passing allowed_states
        limits what one seed/round is permitted to consume; a cache directory is
        never itself the training schedule.
        """
        labels = []
        incomplete = []
        if allowed_states is None:
            states = self.store.states()
        else:
            keys = sorted({(str(case_id), float(t)) for case_id, t in allowed_states})
            states = [self.store.read_state(self.state_case(case_id, parent), t)
                      for case_id, t in keys]
        for state in states:
            if state.get('parent_policy_hash') != parent.identity:
                raise IdentityMismatch('Scheduled V4R state has a different parent')
            status = self.store.state_status(state['case'], state['t'])
            if not status['labels_complete']:
                incomplete.append(status)
                continue
            for action in self.options:
                record = self.store.read_plan(state['case'], state['t'], action.action_id)
                row = record['row']
                validate_payload(row, context=f'training label {state["case"]}/{state["t"]}/{action.action_id}', cfg=self.cfg)
                if compact:
                    keep = ('schema', 'experiment_id', 'scenario_id', 'target_id', 'case_id',
                            'snapshot_hash', 'parent_policy_hash', 'action_manifest_hash',
                            'action_id', 'baseline_action_id', 'observation', 'advantage')
                    terminal = ('G', 'hit', 'reason', 't_end', 'range_km', 'V_end',
                                'failure_category')
                    if self.cfg['v4r'].get('terminal_guard'):
                        terminal = terminal + ('dD_km', 'dV_mps')
                    compact_row = ({key: row[key] for key in keep} |
                                   {'t': float(state['t']),
                                    'baseline': {key: row['baseline'][key] for key in terminal},
                                    'candidate': {key: row['candidate'][key] for key in terminal},
                                    'full_record_sha256': content_hash(row)})
                    scientific = {key: value for key, value in compact_row.items()
                                  if key != 'full_record_sha256'}
                    compact_row['scientific_label_sha256'] = content_hash(scientific)
                    labels.append(compact_row)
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
            _validate_flight_wrapper(cached, key, self.cfg)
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

        def prepare():
            row = dict(schema='v4r-full-flight/1', key=key, outcome=operation())
            if evidence_path is not None:
                row['evidence_file'] = relative.as_posix()
                row['evidence_sha256'] = file_sha256(evidence_path)
            return row

        def publish(row):
            _validate_flight_wrapper(row, key, self.cfg)
            if evidence:
                # On recovery, refer to the *original* immutable evidence path.
                path = (self.out/row['evidence_file']).resolve()
                if (path.parent != (self.out/relative.parent).resolve() or
                        not path.name.startswith(job_id+'.') or not path.name.endswith('.jsonl.gz')
                        or file_sha256(path) != row['evidence_sha256']):
                    raise IdentityMismatch('Staged full-flight evidence changed')
                footer = _complete_gzip(path)
                result = row['outcome']['result']
                if footer != dict(kind='outcome', **{k: v for k, v in result.items() if k != 'wall_s'}):
                    raise IdentityMismatch('Staged full-flight outcome differs from evidence')
            self.store.write_result('flights', key, row, dep)

        return self._attempt(key, prepare, publish=publish)

    def read_verified_flight(self, case, method, parent=None, *, evidence=False):
        """Read a completed flight for checkpoint verification without launching it."""
        policy_hash = None if parent is None else parent.identity
        key = dict(case=case['case_id'], method=method, policy_hash=policy_hash,
                   evidence=bool(evidence), morph=self.morph)
        cached = self.store.read_result('flights', key, content_hash(key))
        if cached is None:
            raise IdentityMismatch('Completed V4R flight is missing: '+str(key))
        _validate_flight_wrapper(cached, key, self.cfg)
        if evidence:
            path = self.out / cached['evidence_file']
            footer = _complete_gzip(path)
            if file_sha256(path) != cached['evidence_sha256']:
                raise IdentityMismatch('Saved full-flight evidence changed')
            result = cached['outcome']['result']
            for field in ('G', 't_end', 'range_km', 'V_end', 'reason', 'hit',
                          'failure_category'):
                if footer.get(field) != result.get(field):
                    raise IdentityMismatch('Saved full-flight result differs from evidence footer: '+field)
        return cached

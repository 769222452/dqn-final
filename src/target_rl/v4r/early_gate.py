"""Integer-only, irreversible gate rejection with durable proof and drain."""
from __future__ import annotations

import json
from pathlib import Path

from target_rl.plan_identity import IdentityMismatch, _write_once, content_hash
from .store import V4RStore
from .report import validate_evaluation_outcomes


def integer_rejection(baseline, partial):
    if not set(partial).issubset(baseline):
        raise IdentityMismatch('Partial gate contains an unexpected case')
    before = dict(hits=sum(r['hit'] for r in baseline.values()),
                  physical=sum(r['physical_violation'] for r in baseline.values()),
                  failures=sum(r['total_failure'] for r in baseline.values()))
    after = dict(hits=sum(r['hit'] for r in partial.values()),
                 physical=sum(r['physical_violation'] for r in partial.values()),
                 failures=sum(r['total_failure'] for r in partial.values()))
    remaining = len(baseline)-len(partial)
    reasons = []
    if after['physical'] > before['physical']:
        reasons.append('PHYSICAL_COUNT_EXCEEDS_PARENT_TOTAL')
    if after['failures'] > before['failures']:
        reasons.append('FAILURE_COUNT_EXCEEDS_PARENT_TOTAL')
    if after['hits']+remaining < before['hits']:
        reasons.append('MAXIMUM_POSSIBLE_HITS_BELOW_PARENT')
    return dict(reasons=reasons, baseline_totals=before, completed_totals=after,
                N=len(baseline), k=len(partial), remaining=remaining,
                maximum_possible_hits=after['hits']+remaining)


def _sealed(row):
    return dict(row, sha256=content_hash(row))


def _read(path):
    row = json.loads(path.read_text(encoding='utf-8'))
    if row.get('sha256') != content_hash({k: v for k, v in row.items() if k != 'sha256'}):
        raise IdentityMismatch('Early gate record changed: '+str(path))
    return row


def _context(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain):
    ids = [c['case_id'] for c in cases]
    validate_evaluation_outcomes(baseline, ids, method='gate_parent', cfg=cfg)
    key = dict(schema='v4r-certain-gate/1', experiment_id=manifest['id'],
               parent=parent.identity, candidate=candidate.identity,
               case_manifest_sha256=content_hash(cases), minimum_gain=float(minimum_gain),
               baseline_sha256=content_hash(baseline), N=len(cases))
    return Path(out)/'gates'/content_hash(key), key


def _read_completed(store, cases, candidate):
    rows = {}
    for case in cases:
        key = dict(case=case['case_id'], method='policy', policy_hash=candidate.identity,
                   evidence=False, morph=store.morph)
        if store.store.read_result('flights', key, content_hash(key)) is not None:
            rows[case['case_id']] = store.read_verified_flight(case, 'policy', candidate)['outcome']['result']
    validate_evaluation_outcomes(rows, list(rows), method='gate_partial', cfg=store.cfg)
    return rows


def _verify_decision(decision, key, baseline, completed):
    if decision.get('key') != key or decision.get('status') != 'EARLY_REJECTED_CERTAIN':
        raise IdentityMismatch('Early rejection context changed')
    hashes = decision['completed_hashes']
    if not set(hashes).issubset(completed):
        raise IdentityMismatch('Early rejection lost completed physical evidence')
    if hashes != {k: content_hash(completed[k]) for k in hashes}:
        raise IdentityMismatch('Early rejection physical record changed')
    proof = integer_rejection(baseline, {k: completed[k] for k in hashes})
    if not proof['reasons'] or proof != decision['proof']:
        raise IdentityMismatch('Early rejection no longer proves original gate impossible')


def verify_rejection(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain):
    folder, key = _context(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain)
    _reject_engineering_failure(folder, key)
    decision, terminal = _read(folder/'decision.json'), _read(folder/'terminal.json')
    store = V4RStore(out, manifest, cfg, candidate.manifest['morph'])
    completed = _read_completed(store, cases, candidate)
    _verify_decision(decision, key, baseline, completed)
    ids = {c['case_id'] for c in cases}
    if (terminal.get('key') != key or terminal.get('decision_sha256') != decision['sha256'] or
            terminal['completed_hashes'] != {k: content_hash(v) for k, v in sorted(completed.items())} or
            terminal['not_run_ids'] != sorted(ids-set(completed))):
        raise IdentityMismatch('Early rejection drain evidence changed')
    result = dict(accepted=False, status='EARLY_REJECTED_CERTAIN', cases=len(cases),
                  completed_cases=len(completed), not_run_cases=len(ids-set(completed)),
                  reasons=decision['proof']['reasons'], proof=decision['proof'],
                  decision_sha256=decision['sha256'], terminal_sha256=terminal['sha256'])
    if terminal['gate_result'] != result:
        # The terminal's own digest cannot be included in its hashed payload.
        if terminal['gate_result'] != {k: v for k, v in result.items() if k != 'terminal_sha256'}:
            raise IdentityMismatch('Early gate result changed')
    return result


def _reject_engineering_failure(folder, key):
    path = folder/'engineering_failure.json'
    if path.exists():
        record = _read(path)
        if record['key'] != key:
            raise IdentityMismatch('Gate failure context changed')
        raise RuntimeError('Candidate gate has a recorded engineering failure; inspect '+str(path))


def candidate_gate(out, manifest, cfg, parent, candidate, cases, baseline,
                   minimum_gain, workers, budget):
    from .runner import _dispatch, _paired_gate
    folder, key = _context(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain)
    _reject_engineering_failure(folder, key)
    if (folder/'terminal.json').exists():
        return verify_rejection(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain)
    store = V4RStore(out, manifest, cfg, candidate.manifest['morph'])
    completed = _read_completed(store, cases, candidate)
    decision = _read(folder/'decision.json') if (folder/'decision.json').exists() else None
    recovered = decision is not None
    if decision:
        _verify_decision(decision, key, baseline, completed)

    def reject():
        nonlocal decision
        if decision is None:
            proof = integer_rejection(baseline, completed)
            if proof['reasons']:
                decision = _sealed(dict(key=key, status='EARLY_REJECTED_CERTAIN', proof=proof,
                    completed_hashes={k: content_hash(v) for k, v in sorted(completed.items())}))
                # Persist before cancelling queued work; interruption never loses rejection.
                _write_once(folder/'decision.json', decision)
        return decision is not None

    def receive(row):
        if row['case'] in completed:
            raise IdentityMismatch('Duplicate candidate gate result')
        validate_evaluation_outcomes({row['case']: row['outcome']}, [row['case']],
                                     method='gate_candidate', cfg=cfg)
        completed[row['case']] = row['outcome']

    drain = dict(recovered_after_decision=recovered, cancelled=[], drained=[])
    if not reject():
        jobs = (dict(kind='flight', case=c, method='policy', evidence=False)
                for c in cases if c['case_id'] not in completed)
        try:
            drain.update(_dispatch(out, manifest, cfg, candidate, candidate.manifest['morph'],
                                   jobs, workers, budget, receive, reject=reject))
        except (InterruptedError, KeyboardInterrupt):
            raise  # Budget/user interruption may resume a persisted rejection.
        except BaseException as exc:
            # A post-rejection draining worker can still fail. Never turn that
            # engineering failure into a clean rejection on a later resume.
            _write_once(folder/'engineering_failure.json', _sealed(dict(
                key=key, type=type(exc).__name__, message=str(exc))))
            raise
    if decision is None:
        return _paired_gate(baseline, completed, minimum_gain)
    # Re-open the immutable store after workers have drained, including any work
    # completed after the first rejecting callback (or after a prior interruption).
    completed = _read_completed(store, cases, candidate)
    _verify_decision(decision, key, baseline, completed)
    not_run = sorted({c['case_id'] for c in cases}-set(completed))
    result = dict(accepted=False, status='EARLY_REJECTED_CERTAIN', cases=len(cases),
                  completed_cases=len(completed), not_run_cases=len(not_run),
                  reasons=decision['proof']['reasons'], proof=decision['proof'],
                  decision_sha256=decision['sha256'])
    terminal = _sealed(dict(key=key, decision_sha256=decision['sha256'], gate_result=result,
        completed_hashes={k: content_hash(v) for k, v in sorted(completed.items())},
        not_run_ids=not_run, drain=drain))
    _write_once(folder/'terminal.json', terminal)
    return verify_rejection(out, manifest, cfg, parent, candidate, cases, baseline, minimum_gain)

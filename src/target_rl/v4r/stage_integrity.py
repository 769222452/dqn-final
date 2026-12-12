"""Read-only revalidation of already-published V4R stage references."""

from __future__ import annotations

import json
from pathlib import Path

from target_rl.plan_identity import (IdentityMismatch, RECORD_SCHEMA, canonical_bytes,
                                     content_hash, file_sha256)

from .actions import action_manifest
from .report import (_paired_effects, _summarize, validate_evaluation_outcomes)
from .rollout import legacy_parent
from .store import V4RStore, _complete_gzip
from .validation import validate_payload
from .profiles import test_count


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_flight_evidence(out, manifest, case, morph, policy_hash, aggregate):
    """Read one certified result and its gzip footer without invoking a flight."""
    base = Path(out)/'evaluation'
    mode = 'morph' if morph else 'fixed'
    key = dict(case=case['case_id'],
               method='strong_pc' if policy_hash is None else 'policy',
               policy_hash=policy_hash, evidence=True, morph=bool(morph))
    path = base/mode/'store'/'results'/'flights'/(content_hash(key)+'.json')
    if not path.is_file():
        raise IdentityMismatch('Completed V4R full-flight result is missing: '+str(path))
    envelope = _read(path)
    if (envelope.get('schema') != RECORD_SCHEMA or
            envelope.get('identity') != manifest['id'] or
            canonical_bytes(envelope.get('key')) != canonical_bytes(key) or
            envelope.get('dependency_identity') != content_hash(key) or
            envelope.get('result_sha256') != content_hash(envelope.get('result'))):
        raise IdentityMismatch('Completed V4R full-flight result changed: '+str(path))
    result = envelope['result']
    if (not isinstance(result, dict) or result.get('schema') != 'v4r-full-flight/1' or
            canonical_bytes(result.get('key')) != canonical_bytes(key)):
        raise IdentityMismatch('Completed V4R full-flight payload changed: '+str(path))
    validate_payload(result, context=f'cached flight {case["case_id"]}', cfg=manifest['resolved_config'])
    outcome = result['outcome']['result']
    if outcome != aggregate:
        raise IdentityMismatch('Evaluation aggregate differs from certified flight: '+case['case_id'])
    relative = result.get('evidence_file')
    if not isinstance(relative, str):
        raise IdentityMismatch('Certified flight has no gzip evidence path: '+case['case_id'])
    evidence = (base/relative).resolve()
    if evidence.parent != (base/mode/'full_evidence').resolve() or not evidence.name.endswith('.jsonl.gz'):
        raise IdentityMismatch('Certified flight evidence path changed: '+case['case_id'])
    if not evidence.is_file():
        raise IdentityMismatch('Certified flight gzip evidence is missing: '+str(evidence))
    try:
        footer = _complete_gzip(evidence)
    except (OSError, EOFError, ValueError, UnicodeError) as exc:
        raise IdentityMismatch('Certified flight gzip evidence is incomplete: '+str(evidence)) from exc
    # The persisted terminal adds wall_s after the flight, while close_evidence
    # writes flight_result(env) without that wall-clock measurement.
    footer_outcome = {name: value for name, value in outcome.items() if name != 'wall_s'}
    if (result.get('evidence_sha256') != file_sha256(evidence) or
            footer != dict(kind='outcome', **footer_outcome)):
        raise IdentityMismatch('Certified flight gzip evidence differs from result: '+case['case_id'])
    return result


def verify_probe(out, manifest, cfg, dev_cases, marker):
    """A cached probe requires its preregistered states and complete action tables."""
    from target_rl.plan_identity import IncompleteLabels
    from .runner import _probe_assignments

    out = Path(out)
    schedule = _read(out/'probe'/'schedule.json')
    raw = {key: value for key, value in schedule.items() if key != 'sha256'}
    expected = [dict(case_id=case['case_id'], scenario_id=case['scenario_id'],
                     target_id=case['target_id'], stratum=case['stratum'], t=t)
                for case, t in _probe_assignments(dev_cases)]
    if (schedule.get('schema') != 'v4r-probe-schedule/1' or
            schedule.get('experiment_id') != manifest['id'] or
            schedule.get('sha256') != content_hash(raw) or
            schedule.get('assignments') != expected or
            marker.get('schedule_sha256') != schedule['sha256']):
        raise IdentityMismatch('Cached probe schedule changed')
    identity_path = out/'probe'/'morph'/'store'/'identity.json'
    if not identity_path.is_file():
        raise IdentityMismatch('Cached probe store is missing')
    parent = legacy_parent(cfg, True, manifest['id'])
    store = V4RStore(out/'probe', manifest, cfg, True)
    reached = []
    unreachable = []
    for case, t in _probe_assignments(dev_cases):
        try:
            store.read_snapshot(case, t, parent)
        except IncompleteLabels:
            key = dict(case=case['case_id'], t=float(t), parent=parent.identity)
            if store.store.read_result('unreachable', key, content_hash(key)) is None:
                raise IdentityMismatch('Probe state is neither reached nor recorded unreachable')
            unreachable.append((case, t))
        else:
            reached.append((case, t))
    labels = store.labels_for_parent(parent, compact=True,
                                     allowed_states=[(case['case_id'], t)
                                                     for case, t in reached])
    if (len(reached) != marker.get('reached_states') or
            len(unreachable) != marker.get('unreachable_states') or
            len(labels) != marker.get('labels') or
            len(labels) != len(reached)*len(action_manifest(cfg, True))):
        raise IdentityMismatch('Cached probe action-table count changed')
    return marker


def verify_evaluation(out, manifest, cfg, test_cases, marker):
    """A completed stage must still reference every exact certified case."""
    from .runner import load_frozen_policy

    out = Path(out)
    ids = [case['case_id'] for case in test_cases]
    ntest = test_count(cfg)
    if len(ids) != ntest or len(set(ids)) != ntest:
        raise IdentityMismatch('Frozen independent-test list has changed')
    expected = {}
    from .profiles import method_specs
    for name, morph, kind, seed in method_specs(cfg):
        identity = (legacy_parent(cfg, morph, manifest['id']).identity if kind == 'legacy' else
                    load_frozen_policy(out, manifest, cfg, seed, morph).identity if kind == 'rl' else None)
        expected[name] = (morph, identity)
    if set(marker) != set(expected):
        raise IdentityMismatch('Evaluation stage marker has an incomplete method set')
    rows = {}
    for name, (morph, policy_hash) in expected.items():
        relative = f'evaluation/{name}.json'
        # Legacy Windows archives used a single native separator in this marker.
        if marker[name] not in ({'cases': ntest, 'path': relative},
                                {'cases': ntest, 'path': relative.replace('/', '\\')}):
            raise IdentityMismatch('Evaluation stage marker points to a different method: '+name)
        record = _read(out/relative)
        raw = {key: value for key, value in record.items() if key != 'sha256'}
        if (record.get('schema') != 'v4r-independent-test/1' or
                record.get('experiment_id') != manifest['id'] or
                record.get('method') != name or
                record.get('morph') is not morph or
                record.get('policy_hash') != policy_hash or
                record.get('sha256') != content_hash(raw)):
            raise IdentityMismatch('Evaluation aggregate identity changed: '+name)
        rows[name] = validate_evaluation_outcomes(record.get('outcomes'), ids, method=name, cfg=cfg)
        for case in test_cases:
            verify_flight_evidence(out, manifest, case, morph, policy_hash,
                                   rows[name][case['case_id']])
    return rows


def verify_report(out, manifest, cfg, test_cases, marker, methods):
    """Validate report data and files without rerunning a flight or plotting."""
    out = Path(out)
    report_path = out/'V4R_REPORT.json'
    report = _read(report_path)
    raw = {key: value for key, value in report.items() if key != 'sha256'}
    if (report.get('schema') != 'v4r-final-report/1' or
            report.get('experiment_id') != manifest['id'] or
            report.get('source_commit') != manifest['source']['commit'] or
            report.get('sha256') != content_hash(raw) or
            marker != {'path': 'V4R_REPORT_ZH.md', 'report_hash': report.get('sha256'),
                       'markdown_sha256': file_sha256(out/'V4R_REPORT_ZH.md')}):
        raise IdentityMismatch('Published V4R report identity changed')
    if report.get('method_summaries') != {name: _summarize(rows)
                                          for name, rows in methods.items()}:
        raise IdentityMismatch('Report summaries differ from frozen evaluation cases')
    seeds = cfg['v4r']['training_seeds']
    comparisons = [
        _paired_effects(methods, test_cases, seeds,
                        ('rl_morph_s{seed}', 'strong_pc_morph'), cfg['experiment']['bootstrap']),
        _paired_effects(methods, test_cases, seeds,
                        ('rl_morph_s{seed}', 'rl_fixed_s{seed}'), cfg['experiment']['bootstrap']),
    ]
    if report.get('primary_comparisons') != comparisons:
        raise IdentityMismatch('Report comparisons differ from frozen evaluation cases')
    if set(report.get('figures', {})) != {'V4R_METHOD_SUMMARY.png', 'V4R_PRIMARY_COMPARISONS.png'}:
        raise IdentityMismatch('Report figure manifest is incomplete')
    for name, digest in report['figures'].items():
        if not isinstance(name, str) or '/' in name or '\\' in name or file_sha256(out/name) != digest:
            raise IdentityMismatch('Report figure is missing or changed: '+str(name))
    text = out/'V4R_REPORT_ZH.md'
    if not text.is_file() or not text.read_text(encoding='utf-8').strip():
        raise IdentityMismatch('Published Chinese report is missing or empty')
    return report

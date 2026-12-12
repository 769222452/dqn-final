"""Read-only equivalence audit of a parent flight and its no-override suffix.

All five input paths must be explicit. This audit compares the original
certified chain's recorded states and actions; it does not simulate a flight.
Wall times and evidence counters are deliberately kept separate because the
restored baseline records only the suffix.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT))
from experiments.v4r.recovery_expanded_20261211.record_integrity import compare_rows


from target_rl.plan_identity import content_hash, snapshot_hash
from target_rl.v4r.paired_evidence import strict_json


SCHEMA = 'v4r-recovery-replay-equivalence/1'
CYCLE_S = 48.0
VOLATILE_OUTCOME_KEYS = {'kind', 'evidence_path', 'evidence_stats'}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _json(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def _evidence(path):
    header, outcome, decisions = None, None, []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for number, line in enumerate(stream, start=1):
            row = strict_json(line)
            kind = row.get('kind')
            if number == 1:
                if kind != 'header':
                    raise ValueError(f'{path}: first row is not a header')
                header = row
            elif kind == 'decision':
                if outcome is not None:
                    raise ValueError(f'{path}: decision after outcome')
                decisions.append(row)
            elif kind == 'outcome':
                if outcome is not None:
                    raise ValueError(f'{path}: duplicate outcome')
                outcome = row
            else:
                raise ValueError(f'{path}: unexpected row {kind!r} at line {number}')
    if header is None or outcome is None or not decisions:
        raise ValueError(f'{path}: incomplete header/decision/outcome evidence')
    if header.get('schema') != 'plan-flight-evidence/1':
        raise ValueError(f'{path}: unexpected evidence schema')
    return header, decisions, outcome


def _same(left, right, key, errors, where):
    if (key in left) != (key in right) or left.get(key) != right.get(key):
        errors.append(f'{where}: {key} differs')


def audit(manifest_json, parent_json, baseline_json, parent_steps, baseline_steps,
          time_s=None):
    """Return explicit discrepancies and source hashes for any legal 48 s boundary."""
    paths = {name: Path(path) for name, path in (
        ('manifest_json', manifest_json),
        ('parent_json', parent_json), ('baseline_json', baseline_json),
        ('parent_steps', parent_steps), ('baseline_steps', baseline_steps))}
    hashes = {name: _sha(path) for name, path in paths.items()}
    manifest = _json(manifest_json)
    parent, baseline = _json(parent_json), _json(baseline_json)
    ph, pd, po = _evidence(parent_steps)
    bh, bd, bo = _evidence(baseline_steps)
    errors = []

    if manifest.get('schema') != 'v4r-recovery-expanded/1' or manifest.get('id') != \
            content_hash({k: v for k, v in manifest.items() if k != 'id'}):
        errors.append('Pilot manifest content identity mismatch')
    if manifest.get('id') != parent.get('experiment_id'):
        errors.append('Pilot manifest differs from parent experiment identity')
    if manifest.get('parent_policy', {}).get('content_sha256') != baseline.get('policy_sha256'):
        errors.append('Pilot manifest differs from frozen parent-policy identity')
    selected = [row for row in manifest.get('selected', [])
                if row.get('case', {}).get('case_id') == parent.get('case_id')]
    if len(selected) != 1:
        errors.append('Pilot manifest must select the parent case exactly once')
    elif (selected[0].get('historical_category') != parent.get('historical_category')
          or selected[0].get('historical_hit') != parent.get('historical_hit')):
        errors.append('Pilot manifest selected-case history differs from parent')

    matches = [(float(t), state) for t, state in parent.get('snapshots', {}).items()
               if state.get('id') == baseline.get('state_id')]
    if len(matches) != 1:
        raise ValueError('Expected exactly one parent snapshot with baseline state_id')
    checkpoint, state = matches[0]
    if time_s is not None and checkpoint != float(time_s):
        errors.append('Requested checkpoint differs from baseline state')
    if checkpoint < 0 or abs(checkpoint/CYCLE_S-round(checkpoint/CYCLE_S)) > 1e-9:
        errors.append('Snapshot time is not a legal high-level boundary')
    if checkpoint not in manifest.get('times', []):
        errors.append('Snapshot time is not registered in the pilot manifest')
    if state.get('id') != content_hash({k: v for k, v in state.items() if k != 'id'}):
        errors.append('Parent state content hash mismatch')
    if state.get('snapshot_hash') != snapshot_hash(state['flight']):
        errors.append('Parent complete-flight snapshot hash mismatch')
    if baseline.get('id') != content_hash({k: v for k, v in baseline.items() if k != 'id'}):
        errors.append('Baseline result content hash mismatch')
    if baseline.get('candidate') is not None:
        errors.append('Reference suffix is not a no-override baseline')
    for name, left, right in (
        ('experiment_id', parent, baseline),
        ('experiment_id', state, baseline),
        ('policy_sha256', state, baseline),
        ('snapshot_hash', state, baseline),
    ):
        _same(left, right, name, errors, 'record identity')
    for role, record in (('parent', parent), ('baseline', baseline)):
        if record.get('evidence_sha256') != hashes[role + '_steps']:
            errors.append(f'{role} recorded evidence digest mismatch')
    if parent.get('id') != content_hash({k: v for k, v in parent.items() if k != 'id'}):
        errors.append('Parent result content hash mismatch')
    if state.get('flight', {}).get('attributes', {}).get('t') != checkpoint:
        errors.append('Snapshot key differs from recorded time')
    if parent.get('case_id') != ph.get('metadata', {}).get('case_id'):
        errors.append('Parent evidence case identity mismatch')
    if ph.get('metadata', {}).get('branch') != 'parent' or bh.get('metadata', {}).get('branch') != 'baseline':
        errors.append('Evidence branch role mismatch')
    if ph.get('metadata', {}).get('experiment_id') != parent.get('experiment_id') or \
            bh.get('metadata', {}).get('experiment_id') != parent.get('experiment_id'):
        errors.append('Evidence experiment identity mismatch')
    if ph.get('metadata', {}).get('policy_sha256') != state.get('policy_sha256') or \
            bh.get('metadata', {}).get('parent_policy_sha256') != state.get('policy_sha256'):
        errors.append('Evidence parent-policy identity mismatch')
    if bh.get('metadata', {}).get('snapshot_hash') != state.get('snapshot_hash'):
        errors.append('Evidence complete-state hash mismatch')
    restored_initial = dict(bh.get('initial_state', {}))
    restored_initial.pop('evidence_stats', None)
    restored_initial.pop('exception', None)
    if restored_initial != state['flight']:
        errors.append('Restored evidence header differs from parent snapshot')
    if ph.get('initial_state', {}).get('attributes', {}).get('t') != 0:
        errors.append('Parent evidence does not begin at mission start')
    if ph.get('initial_state', {}).get('scenario') != state['flight'].get('scenario') or \
            ph.get('initial_state', {}).get('target') != state['flight'].get('target'):
        errors.append('Parent evidence scenario/target differs from snapshot')

    required = {'G', 'hit', 'feasible', 't_end', 'reason', 'failure_category', 'range_km',
                'V_end', 'h_end', 'dD_km', 'dV_mps', 'n_switches', 'min_margin'}
    if required - po.keys() or required - bo.keys():
        errors.append('Missing required terminal outcome fields')
    outcome_keys = sorted((set(po) | set(bo)) - VOLATILE_OUTCOME_KEYS)
    for label, record, outcome in (('parent', parent['parent'], po),
                                   ('baseline', baseline['result'], bo)):
        for key in outcome_keys:
            _same(record, outcome, key, errors, label+' evidence outcome')
    for key in outcome_keys:
        _same(parent['parent'], baseline['result'], key, errors, 'full-task terminal')
    checked = compare_rows(pd, bd, checkpoint, parent['parent']['t_end'], baseline['result']['t_end'],
                           po, bo)
    errors.extend(checked['errors'])
    return dict(schema=SCHEMA, status='VALID' if not errors else 'INVALID',
                case_id=parent.get('case_id'), snapshot_time_s=checkpoint,
                experiment_id=parent.get('experiment_id'), snapshot_hash=state.get('snapshot_hash'),
                files={name: dict(path=str(path.resolve()), sha256=hashes[name])
                       for name, path in paths.items()},
                parent_decisions=len(pd), baseline_decisions=len(bd),
                compared_suffix_decisions=checked['compared_suffix_decisions'],
                first_difference=checked['first_difference'],
                errors=errors, terminal_equal=all(parent['parent'].get(key) == baseline['result'].get(key)
                                                  for key in outcome_keys),
                evidence_stats_scope=dict(parent='whole flight', baseline='suffix only'),
                wall_time_scope=dict(parent='whole flight', baseline='suffix only'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-json', type=Path, required=True)
    parser.add_argument('--parent-json', type=Path, required=True)
    parser.add_argument('--baseline-json', type=Path, required=True)
    parser.add_argument('--parent-steps', type=Path, required=True)
    parser.add_argument('--baseline-steps', type=Path, required=True)
    parser.add_argument('--time', type=float)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    report = audit(args.manifest_json, args.parent_json, args.baseline_json, args.parent_steps,
                   args.baseline_steps, args.time)
    result = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists() and args.output.read_text(encoding='utf-8') != result:
            raise FileExistsError(f'Refusing to overwrite different audit: {args.output}')
        if not args.output.exists():
            args.output.write_text(result, encoding='utf-8')
    print(result)
    if report['status'] != 'VALID':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

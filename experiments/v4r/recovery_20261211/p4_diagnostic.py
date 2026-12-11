"""Read-only CL and morph-execution audit of archived V4R decision evidence.

This script reads an existing diagnostic ZIP. It never imports a flight model,
loads a controller, or runs a scientific trajectory. In particular, the archive
contains the quantized low-level w action and the 8 s geometry-transition
fraction, but not the continuous six-parameter policy plan or a scalar
"actual w" for an interpolated geometry. Those quantities remain missing.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


REPLAY = 'diagnostic/replay/'
FIXED_VALIDATOR_COMMIT = 'd7adef37c609006083f0b27b6952afd2270a3508'
CSV_FIELDS = (
    'case_id', 'flight_failure_category', 'flight_reason', 't_s', 't_end_s',
    'step_status', 'step_reason', 'channel', 'control_source', 'correction_status',
    'high_level_CL_target', 'CL_command', 'CL_nominal_3s_mean', 'CL_truth_3s_mean',
    'quantized_w_action', 'continuous_plan_w', 'selected_w_level', 'actual_w_numeric',
    'source_geometry', 'target_geometry', 'transition_fraction_start',
    'transition_fraction_end', 'transition_duration_s', 'transition_started',
    'transition_locked',
)


def strict_json(data):
    def invalid(token):
        raise ValueError('Non-finite JSON value: ' + token)

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('Duplicate JSON key: ' + key)
            out[key] = value
        return out

    return json.loads(data, parse_constant=invalid, object_pairs_hook=unique)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _time_bin(t):
    if t is None:
        return 'MISSING_TIME'
    if t < 400.0:
        return '0000-0399s'
    if t < 800.0:
        return '0400-0799s'
    return '0800-1200s'


def _decision_row(case_id, flight, decision):
    before = decision.get('before') or {}
    execution = decision.get('execution')
    info = execution.get('info') if isinstance(execution, dict) else None
    info = info or {}
    diag = info.get('diagnostics') or {}
    correction = info.get('post_correction') or {}
    generator = info.get('generator') or {}
    certificates = decision.get('certificates') or []
    passed = [c for c in certificates if c.get('status') == 'VERIFIED_PASS']
    after = passed[-1].get('after') or {} if passed else {}
    transition = after.get('transition') or (before.get('chain_state') or {}).get('transition') or {}
    row = dict.fromkeys(CSV_FIELDS)
    row.update(
        case_id=case_id,
        flight_failure_category=flight.get('failure_category'),
        flight_reason=flight.get('reason'),
        t_s=_finite(before.get('t')),
        t_end_s=_finite(decision.get('t_end')),
        step_status='EXECUTED' if execution is not None else 'UNEXECUTED',
        step_reason=decision.get('status_reason'),
        channel=info.get('channel'),
        control_source=correction.get('selected_source'),
        correction_status=correction.get('status'),
        high_level_CL_target=_finite(before.get('CL_target')),
        CL_command=_finite(info.get('CL_cmd')),
        CL_nominal_3s_mean=_finite(diag.get('CL_final')),
        CL_truth_3s_mean=_finite(diag.get('CL_actual')),
        quantized_w_action=_finite(before.get('requested_w')),
        # A policy's continuous w plan is not included in this trace.
        continuous_plan_w=None,
        selected_w_level=_finite(generator.get('morph_level')),
        # The transition blends two geometries, not a logged scalar w.
        actual_w_numeric=None,
        source_geometry=info.get('source_geometry'),
        target_geometry=info.get('target_geometry'),
        transition_fraction_start=_finite(info.get('fraction_start')),
        transition_fraction_end=_finite(info.get('fraction_end')),
        transition_duration_s=_finite(transition.get('duration')),
        transition_started=info.get('transition_started'),
        transition_locked=info.get('transition_locked'),
    )
    if execution is not None and not passed:
        raise ValueError(f'{case_id} executed a step without a passing certificate')
    for key in ('transition_fraction_start', 'transition_fraction_end'):
        fraction = row[key]
        if fraction is not None and not 0.0 <= fraction <= 1.0:
            raise ValueError(f'{case_id} invalid transition fraction')
    return row


def _aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        source = row['channel'] or 'NO_EXECUTION'
        controller = row['control_source'] or 'NO_CONTROL_SOURCE'
        groups[(source, controller, _time_bin(row['t_s']))].append(row)

    def mean_abs(values):
        return sum(abs(x) for x in values) / len(values) if values else None

    result = []
    for (source, controller, period), group in sorted(groups.items()):
        command_nominal = [r['CL_nominal_3s_mean'] - r['CL_command'] for r in group
                           if r['CL_nominal_3s_mean'] is not None and r['CL_command'] is not None]
        nominal_truth = [r['CL_truth_3s_mean'] - r['CL_nominal_3s_mean'] for r in group
                         if r['CL_truth_3s_mean'] is not None and r['CL_nominal_3s_mean'] is not None]
        command_truth = [r['CL_truth_3s_mean'] - r['CL_command'] for r in group
                         if r['CL_truth_3s_mean'] is not None and r['CL_command'] is not None]
        result.append({
            'channel': source, 'control_source': controller, 'time_bin': period,
            'decisions': len(group),
            'executed': sum(r['step_status'] == 'EXECUTED' for r in group),
            'unexecuted': sum(r['step_status'] == 'UNEXECUTED' for r in group),
            'CL_complete_triplets': sum(all(r[k] is not None for k in
                                        ('CL_command', 'CL_nominal_3s_mean', 'CL_truth_3s_mean')) for r in group),
            'mean_abs_command_minus_nominal_CL': mean_abs(command_nominal),
            'mean_abs_nominal_minus_truth_CL': mean_abs(nominal_truth),
            'mean_abs_command_minus_truth_CL': mean_abs(command_truth),
            'mean_signed_command_to_truth_CL': sum(command_truth)/len(command_truth) if command_truth else None,
            'transition_started': sum(r['transition_started'] is True for r in group),
            'transition_locked': sum(r['transition_locked'] is True for r in group),
            'geometry_interpolating_within_step': sum(
                r['source_geometry'] != r['target_geometry'] and
                r['transition_fraction_start'] is not None and
                r['transition_fraction_start'] < 1.0 for r in group if r['step_status'] == 'EXECUTED'),
            'missing_by_field': {key: sum(r[key] is None for r in group) for key in (
                'CL_command', 'CL_nominal_3s_mean', 'CL_truth_3s_mean',
                'quantized_w_action', 'continuous_plan_w', 'actual_w_numeric',
                'transition_fraction_start', 'transition_fraction_end')},
        })
    return result


def _recheck_complete_evidence(archive, flights, fixed_validator_repo):
    """Run the corrected timeline auditor on the original compressed bytes."""
    repo = Path(fixed_validator_repo).resolve()
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                     text=True).strip()
    if commit != FIXED_VALIDATOR_COMMIT:
        raise ValueError('Expected the reviewed fixed validator commit ' + FIXED_VALIDATOR_COMMIT)
    source_dir = str(repo / 'src')
    sys.path.insert(0, source_dir)
    from target_rl.v4r.paired_evidence import audit_rows

    manifest = strict_json(archive.read(REPLAY + 'manifest.json'))
    with tempfile.TemporaryDirectory(prefix='v4r-p4-readonly-') as folder:
        evidence_root = Path(folder) / 'evidence'
        target_dir = evidence_root / 'mbrl_policy'
        target_dir.mkdir(parents=True)
        for flight in flights:
            case_id = flight['case_id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+', case_id):
                raise ValueError('Unsafe case id')
            member = REPLAY + 'evidence/mbrl_policy/' + case_id + '.jsonl.gz'
            (target_dir / (case_id + '.jsonl.gz')).write_bytes(archive.read(member))
        report = audit_rows(flights, manifest['methods'], manifest['cases'],
                            manifest['controllers'], evidence_root,
                            cfg=manifest['resolved_config'])
    if (report.get('status') != 'VALID' or
            report.get('decision_timelines_verified') != len(flights) or
            report.get('controller_identity') != 'VERIFIED' or
            report.get('evidence_files') != 'DIGEST_HEADER_OUTCOME_VERIFIED'):
        raise ValueError('Fixed validator did not accept the original evidence')
    return report


def audit_archive(path, fixed_validator_repo=None):
    path = Path(path)
    archive_bytes = path.read_bytes()
    rows = []
    cases = []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        opened = strict_json(archive.read(REPLAY + 'opened.json'))
        if opened.get('evidence') is not True:
            raise ValueError('Archive does not contain enabled decision evidence')
        flights = [strict_json(line) for line in archive.read(REPLAY + 'flights.jsonl').splitlines() if line]
        if len(flights) != len({f['case_id'] for f in flights}):
            raise ValueError('Duplicate flight case')
        original_validation = strict_json(archive.read(REPLAY + 'validation.json'))
        original_errors = original_validation.get('errors', [])
        known_endpoint_error = (original_validation.get('status') == 'INVALID' and
                                len(original_errors) == len(flights) and
                                all(re.fullmatch(r'line \d+: execution endpoint differs from recorded state', str(e))
                                    for e in original_errors))
        posthoc = (_recheck_complete_evidence(archive, flights, fixed_validator_repo)
                   if fixed_validator_repo is not None else None)
        for flight in flights:
            case_id = flight['case_id']
            member = REPLAY + 'evidence/mbrl_policy/' + case_id + '.jsonl.gz'
            compressed = archive.read(member)
            digest = hashlib.sha256(compressed).hexdigest()
            if digest != flight['evidence_sha256']:
                raise ValueError('Evidence digest mismatch: ' + case_id)
            evidence = [strict_json(line) for line in gzip.decompress(compressed).splitlines() if line]
            if not evidence or evidence[0].get('kind') != 'header' or evidence[-1].get('kind') != 'outcome':
                raise ValueError('Incomplete evidence: ' + case_id)
            header = evidence[0]
            if (header.get('metadata', {}).get('case') != case_id or
                    header.get('metadata', {}).get('policy_sha256') !=
                    flight.get('controller', {}).get('policy_sha256')):
                raise ValueError('Evidence controller identity mismatch: ' + case_id)
            outcome = evidence[-1]
            if any(outcome.get(k) != flight.get(k) for k in
                   ('reason', 't_end', 'G', 'failure_category')):
                raise ValueError('Evidence outcome mismatch: ' + case_id)
            decisions = [e for e in evidence[1:-1] if e.get('kind') == 'decision']
            if len(decisions) != len(evidence) - 2:
                raise ValueError('Unexpected evidence row: ' + case_id)
            case_rows = [_decision_row(case_id, flight, d) for d in decisions]
            cases.append({'case_id': case_id, 'failure_category': flight['failure_category'],
                          'reason': flight['reason'], 't_end_s': flight['t_end'],
                          'evidence_sha256': digest, 'decisions': len(case_rows),
                          'executed': sum(r['step_status'] == 'EXECUTED' for r in case_rows),
                          'unexecuted': sum(r['step_status'] == 'UNEXECUTED' for r in case_rows)})
            rows.extend(case_rows)
    report = {
        'schema': 'v4r-p4-archived-decision-diagnostic/1',
        'scope': 'four archived diagnostic replays; no new flight and no whole-cohort inference',
        'archive_sha256': hashlib.sha256(archive_bytes).hexdigest(),
        'source_commit': opened['source']['commit'],
        'policy_content_sha256': opened['models']['mbrl_policy']['sha256'],
        'original_replay_validation_status': original_validation.get('status'),
        'original_replay_validation_errors': original_errors,
        'original_validation_known_endpoint_index_bug': known_endpoint_error,
        'original_validation_interpretation': (
            'Original frozen validator compared truth_rollout.x[0] (first substep endpoint) '
            'with the pre-step state; the pre-step state is in samples[0:4][0]. '
            'The original FAILED job and INVALID file remain unmodified.'
            if known_endpoint_error else
            'No known endpoint-index explanation established for this original validation status.'),
        'posthoc_fixed_validator_commit': FIXED_VALIDATOR_COMMIT if posthoc is not None else None,
        'posthoc_fixed_full_audit': posthoc if posthoc is not None else 'NOT_RUN',
        'posthoc_audit_scope': (
            'Same original compressed evidence and rows; corrected audit_rows checks all decision '
            'timelines, SHA-256, header, outcomes and controller identity. No flights executed.'
            if posthoc is not None else 'Not run by this invocation'),
        'time_binning_s': [[0, 400], [400, 800], [800, 1200]],
        'CL_mean_semantics': {
            'CL_nominal_3s_mean': 'diagnostics.CL_final: predicted 3 s dense audit of surrogate controls',
            'CL_truth_3s_mean': 'diagnostics.CL_actual: executed RK4 quadrature first 3 s mean',
            'CL_command': 'execution.info.CL_cmd: requested 3 s action after command clipping',
        },
        'w_semantics': {
            'quantized_w_action': 'before.requested_w: low-level six-level action after nearest-level mapping',
            'selected_w_level': 'execution.info.generator.morph_level: generator target when recorded',
            'transition_fraction_start/end': 'executed geometry interpolation fraction over the recorded transition_duration_s',
            'continuous_plan_w': 'UNAVAILABLE: six-parameter pre-quantization policy plan not archived in this trace',
            'actual_w_numeric': 'UNAVAILABLE: interpolated geometry is not a logged scalar w',
        },
        'cases': cases,
        'failure_categories': dict(sorted(Counter(c['failure_category'] for c in cases).items())),
        'decisions': len(rows),
        'executed_decisions': sum(r['step_status'] == 'EXECUTED' for r in rows),
        'unexecuted_decisions': sum(r['step_status'] == 'UNEXECUTED' for r in rows),
        'by_source_and_time': _aggregate(rows),
        'not_in_archived_evidence': ['continuous policy plan w before six-level quantization',
                                     'numeric actual w during geometry interpolation'],
    }
    return report, rows


def write_results(report, rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        'p4_summary.json': (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'),
    }
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=CSV_FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    outputs['p4_decisions.csv'] = text.getvalue().encode('utf-8')
    for name, data in outputs.items():
        dest = output_dir / name
        if dest.exists():
            if dest.read_bytes() != data:
                raise FileExistsError('Refusing different existing file: ' + str(dest))
        else:
            dest.write_bytes(data)
    return [str(output_dir / name) for name in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', help='existing diagnostic_replay_original.zip')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--fixed-validator-repo',
                        help='checkout at d7adef3; run corrected full audit on unchanged archive bytes')
    args = parser.parse_args(argv)
    report, rows = audit_archive(args.archive, args.fixed_validator_repo)
    report['recheck_command'] = (
        'python -B experiments/v4r/recovery_20261211/p4_diagnostic.py '
        f'{args.archive} --output-dir {args.output_dir} '
        f'--fixed-validator-repo {args.fixed_validator_repo}'
        if args.fixed_validator_repo else None)
    files = write_results(report, rows, args.output_dir)
    print(json.dumps({'cases': len(report['cases']), 'decisions': len(rows),
                      'executed': report['executed_decisions'], 'files': files}, ensure_ascii=False))


if __name__ == '__main__':
    main()

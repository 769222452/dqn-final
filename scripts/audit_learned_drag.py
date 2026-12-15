"""Audit an existing paired report against a separately supplied case/method manifest."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r.paired_evidence import audit_rows, check_evidence_endpoints, strict_json


def load(path):
    return strict_json(path.read_text(encoding='utf-8'))


def compare_summary(expected, recorded, path='summary', legacy=False):
    # Legacy reports predate the new descriptive fields, but all original fields are required.
    optional = {'timing_and_events', 'nonhits', 'strata', 'table', 'descriptive_stratum_hit_difference',
                'terminal_error_denominators', 'common_completed_terminal_errors',
                'all_flights', 'completed_flights', 'early_terminated_flights',
                'completed_flight_wall_s', 'early_terminated_flight_wall_s',
                'wall_s_scope', 'not_separately_identified_wall_s'}
    if isinstance(expected, dict) and isinstance(recorded, dict):
        extra = set(recorded)-set(expected)
        if extra:
            raise ValueError(f"unexpected fields at {path}: {sorted(extra)}")
        for key, value in expected.items():
            if legacy and key not in recorded and key in optional:
                continue
            if key not in recorded:
                raise ValueError(f"missing {path}.{key}")
            compare_summary(value, recorded[key], f"{path}.{key}", legacy)
    elif isinstance(expected, list) and isinstance(recorded, list):
        if len(expected) != len(recorded):
            raise ValueError(f"length mismatch at {path}")
        for i, (a, b) in enumerate(zip(expected, recorded)):
            compare_summary(a, b, f"{path}[{i}]", legacy)
    elif type(expected) is float and type(recorded) is float:
        if not math.isclose(expected, recorded, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"mismatch at {path}")
    elif type(expected) != type(recorded) or expected != recorded:
        raise ValueError(f"mismatch at {path}")


def check_archive_index(path, rows, cases):
    """Check archived compressed-byte digests and first/last records against independent inputs."""
    pending = {(r['method'], r['case_id']): r for r in rows}
    by_id = {c['case_id']: c for c in cases}
    with path.open(encoding='utf-8') as stream:
        for line, text in enumerate(stream, 1):
            receipt = strict_json(text)
            key = (receipt['method'], receipt['case_id'])
            if key not in pending:
                raise ValueError(f"unexpected or repeated archive entry on line {line}: {key}")
            row = pending.pop(key)
            if row['evidence_sha256'] != receipt['sha256'] or len(receipt['sha256']) != 64:
                raise ValueError(f"archive digest mismatch: {key}")
            try:
                check_evidence_endpoints(receipt['header'], receipt['outcome'], row, by_id[key[1]])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"archive entry {key}: {exc}") from exc
    if pending:
        raise ValueError(f"archive index missing {len(pending)} entries")
    return len(rows)


def audit_files(manifest_path, opened_path, flights_path, result_path, evidence=None, archive_index=None):
    from v4r_learned_drag import _summarize_valid_rows, policy_test_gates, reporting_horizon
    if evidence is not None and archive_index is not None:
        raise ValueError("select one evidence source")
    manifest, opened, result = map(load, (manifest_path, opened_path, result_path))
    methods, cases = manifest['methods'], manifest['cases']
    if result.get('schema') not in ('v4r-learned-drag-paired-test/2', 'v4r-learned-drag-paired-test/3'):
        raise ValueError("unknown result schema")
    bootstrap = {}
    if result['schema'].endswith('/3'):
        bootstrap = opened.get('bootstrap')
        if (not isinstance(bootstrap, dict) or set(bootstrap) != {'seed', 'replicates'}
                or any(type(v) is not int for v in bootstrap.values())
                or bootstrap['seed'] < 0 or bootstrap['replicates'] <= 0):
            raise ValueError('missing or invalid bootstrap identity')
    if (methods != opened['methods'] or len(cases) != opened['cases'] or result['opened'] != opened
            or opened['models'] != manifest['models']):
        raise ValueError("opening, independent manifest and result identities differ")
    if 'manifest_sha256' in opened and content_hash(manifest) != opened['manifest_sha256']:
        raise ValueError("frozen manifest digest mismatch")
    if 'manifest_sha256' in opened and 'resolved_config' not in manifest:
        raise ValueError("bound manifest is missing the resolved configuration")
    if 'source' in manifest and opened['source']['commit'] != manifest['source']['commit']:
        raise ValueError("source commit mismatch")
    for name, identity in manifest['models'].items():
        ctrl = manifest['controllers'][name]
        if ctrl.get('policy_sha256', ctrl.get('model_sha256')) != identity['sha256']:
            raise ValueError(f"manifest controller identity inconsistent: {name}")
    rows = []
    parse_errors = []
    with flights_path.open(encoding='utf-8') as stream:
        for line, text in enumerate(stream, 1):
            try:
                rows.append(strict_json(text))
            except ValueError as exc:
                rows.append(None)  # retain subsequent original line numbers
                parse_errors.append(f"line {line}: {exc}")
    audit = audit_rows(rows, methods, cases, manifest['controllers'], evidence, cfg=manifest.get('resolved_config'))
    audit['errors'][:0] = parse_errors
    audit['manifest_origin'] = ('BOUND_AT_OPENING' if 'manifest_sha256' in opened
                                else 'EXTERNALLY_SUPPLIED_HISTORICAL_MANIFEST')
    if not audit['errors']:
        if archive_index is not None:
            audit['archive_files_matched'] = check_archive_index(archive_index, rows, cases)
            audit['evidence_files'] = 'EXPORTED_DIGEST_HEADER_OUTCOME_MATCHED'
        if opened.get('target_design') != manifest.get('target_design'):
            raise ValueError('different sampling designs at opening and evaluation')
        current = _summarize_valid_rows(rows, methods, cases, duration_s=reporting_horizon(manifest), **bootstrap)
        legacy = 'manifest_sha256' not in opened
        compare_summary(current, result['summary'], legacy=legacy)
        formal = methods == ['strong_pc_morph', 'mbrl_policy'] and opened.get('seeds') == [72000, 72255]
        if formal:
            audit['historical_preregistered_gates'] = policy_test_gates(current, historical=True)
            audit['directional_superiority'] = policy_test_gates(current)
        if 'preregistered_gates' in result or (formal and not legacy):
            compare_summary(policy_test_gates(current, historical=True), result['preregistered_gates'], 'preregistered_gates')
        if 'directional_superiority' in result:
            compare_summary(policy_test_gates(current), result['directional_superiority'], 'directional_superiority')
        audit['summary'] = current
    audit['physical_trajectory_replay'] = 'NOT_PERFORMED'
    audit['inputs_sha256'] = {k: file_sha256(v) for k, v in
                              [('manifest', manifest_path), ('opened', opened_path),
                               ('flights', flights_path), ('result', result_path)]}
    if archive_index is not None:
        audit['inputs_sha256']['archive_index'] = file_sha256(archive_index)
    audit['status'] = 'INVALID' if audit['errors'] else 'VALID'
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'opened', 'flights', 'result', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--evidence', type=Path, help='directory of method/case.jsonl.gz files')
    group.add_argument('--archive-index', type=Path, help='JSONL from index_paired_archive.py on the archive host')
    a = parser.parse_args()
    # Resolve paths before importing the historical driver (which sets its working directory).
    paths = [path.resolve() for path in (a.manifest, a.opened, a.flights, a.result)]
    output = a.output.resolve()
    evidence = a.evidence.resolve() if a.evidence else None
    archive_index = a.archive_index.resolve() if a.archive_index else None
    if output.exists():
        parser.error("output exists; choose a new audit file")
    try:
        report = audit_files(*paths, evidence, archive_index)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        report = dict(status='INVALID', errors=[str(exc)])
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(report['status'], output)
    return int(report['status'] != 'VALID')


if __name__ == '__main__':
    raise SystemExit(main())

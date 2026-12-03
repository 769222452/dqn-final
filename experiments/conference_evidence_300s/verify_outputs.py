"""Verify generated records against source bytes and this package's schema requirements."""
import argparse
import json
from pathlib import Path
import re

from common import (BASE, HERE, ROOT, SCHEMA, digest, evidence, finite, git,
                    read_json, sha, validate_inventory, write_output)


def schema_check(value, schema, where='$'):
    """Subset used by the bundled schemas; no remote schema fetch or dynamic code."""
    typ = schema.get('type')
    checks = {'object': lambda x: isinstance(x, dict), 'array': lambda x: isinstance(x, list),
              'string': lambda x: isinstance(x, str), 'boolean': lambda x: isinstance(x, bool),
              'null': lambda x: x is None,
              'integer': lambda x: isinstance(x, int) and not isinstance(x, bool),
              'number': lambda x: isinstance(x, (float, int)) and not isinstance(x, bool)}
    if typ and not any(checks[t](value) for t in ([typ] if isinstance(typ, str) else typ)):
        raise ValueError(where+': wrong type')
    if 'const' in schema and value != schema['const']:
        raise ValueError(where+': wrong schema constant')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(where+': invalid enum')
    if isinstance(value, dict):
        if set(schema.get('required', []))-set(value):
            raise ValueError(where+': missing required fields')
        for k, v in value.items():
            if k in schema.get('properties', {}):
                schema_check(v, schema['properties'][k], where+'.'+k)
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0):
            raise ValueError(where+': too few items')
        for i, v in enumerate(value):
            if 'items' in schema:
                schema_check(v, schema['items'], where+f'[{i}]')
    if isinstance(value, str):
        if len(value) < schema.get('minLength', 0) or ('pattern' in schema and not re.search(schema['pattern'], value)):
            raise ValueError(where+': string constraint')
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if value < schema.get('minimum', -float('inf')) or value <= schema.get('exclusiveMinimum', -float('inf')):
            raise ValueError(where+': number constraint')
    finite(value)


def verify(folder):
    rows = read_json(folder/'RESULTS_LONG.json')
    report = read_json(folder/'REPORT.json')
    audit = read_json(folder/'SOURCE_AND_ASSET_AUDIT.json')
    case_schema = read_json(HERE/'schemas/case.schema.json')
    schema_check(read_json(HERE/'EXPECTED_CASES.json'), read_json(HERE/'schemas/protocol.schema.json'))
    errors = []
    paths = {}
    for row in rows:
        try:
            schema_check(row, case_schema)
        except ValueError as exc:
            errors.append(str(exc))
        if digest(row['source_evidence']) != row['data_manifest_hash']:
            errors.append('Per-case manifest mismatch:'+row['method_id'])
        for item in row['source_evidence']:
            paths[item['path']] = item['sha256']
    for item in audit['source_files']:
        paths[item['path']] = item['sha256']
    for model in audit['surrogate_assets']:
        paths[model['metadata']['path']] = model['metadata']['sha256']
        for link in model['links']:
            paths[link['path']] = link['actual_sha256']
    for archive in audit['training_archives']:
        item = archive['evidence']
        paths[item['path']] = item['sha256']
    for item in audit['database']['asset_checks']:
        paths[audit['database']['path']+'/'+item['path']] = item['actual_sha256']
    paths[report['original_report']['path']] = report['original_report']['sha256']
    arch = report['seven_seed_historical_archive']['evidence']
    paths[arch['path']] = arch['sha256']
    budget = read_json(folder/'BUDGET_COVERAGE.json')
    for item in budget['training_runs'] + budget['flight_timing_records']:
        if item.get('evidence'):
            paths[item['evidence']['path']] = item['evidence']['sha256']
    for rel, expected in paths.items():
        path = (ROOT/rel).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != expected:
            errors.append('Source bytes changed or unreadable:'+rel)
    baseline_diff = git('diff', '--name-only', BASE, '--', '.', ':(exclude)experiments/conference_evidence_300s').splitlines()
    if baseline_diff:
        errors.append('Original tracked files changed')
    if report['record_count'] != len(rows):
        errors.append('Record count mismatch')
    if report['exact_prefix_observations'] != sum(r['observation_available'] for r in rows):
        errors.append('Observation count mismatch')
    inv = validate_inventory(rows)
    if inv['invalid_rows'] or inv['duplicates']:
        errors.append('Invalid or duplicate output rows')
    # Inspect only newly added deliverables, never print file contents or environment secrets.
    secret_patterns = [r'gh[pousr]_[A-Za-z0-9]{30,}', r'github_pat_[A-Za-z0-9_]{40,}',
                       r'-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----']
    flagged = []
    for path in HERE.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.md', '.json', '.csv', '.txt', '.ini', '.log'):
            content = path.read_text(encoding='utf-8-sig')
            if any(re.search(p, content) for p in secret_patterns):
                flagged.append(path.relative_to(ROOT).as_posix())
    if flagged:
        errors.append('Potential credential pattern detected')
    result = {'schema_version': SCHEMA, 'status': 'VERIFIED' if not errors else 'BLOCKED',
              'meaning': 'Evidence tooling integrity only; not validation of scientific claims',
              'source_files_rehashed': len(paths), 'case_schema_records_checked': len(rows),
              'unchanged_base_commit': BASE, 'base_file_differences': baseline_diff,
              'potential_credential_files': flagged, 'errors': errors,
              'report_artifacts': [evidence(p) for p in sorted(folder.iterdir())
                                   if p.is_file() and p.name != 'DELIVERY_VERIFICATION.json']}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'reports')
    a = p.parse_args()
    result = verify(a.out)
    write_output(a.out, 'DELIVERY_VERIFICATION.json', result)
    print('Evidence integrity:', result['status'], '; source files:', result['source_files_rehashed'])
    if result['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

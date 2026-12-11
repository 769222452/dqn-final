"""Verify the stopped run, expose readable records, and build an upload index."""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('D:/work/v4r-dagger-results-20261211')
OUT = ROOT / 'evidence/v4r_dagger/20261211'
OPS = Path('D:/work/v4r-results-transfer-20261211')
FROZEN = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'
MANIFEST_SHA = '82d5c125f46e8a9c9b7fb0e2e3fd7fb5ae937a76592ffceaa576b658535d32ea'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, 'Refusing different existing file: ' + str(path)
    else:
        path.write_bytes(data)

def json_write(path, obj):
    write(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))

def strict_load(data):
    def reject(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    return json.loads(data, parse_constant=reject)

def main():
    raw = (OUT / 'cloud_manifest.json').read_bytes()
    assert sha(raw) == MANIFEST_SHA
    manifest = strict_load(raw)
    assert manifest['frozen_scientific_commit'] == FROZEN
    assert manifest['source_status_porcelain'] == '' and manifest['cloud_queue'].strip() == ''
    secrets = [v.encode() for k,v in os.environ.items()
               if re.search(r'TOKEN|PASSWORD|SECRET|API_KEY|PRIVATE_KEY', k, re.I) and len(v) >= 10]
    markers = [b'-----BEGIN PRIVATE KEY-----', b'-----BEGIN RSA PRIVATE KEY-----',
               b'-----BEGIN OPENSSH PRIVATE KEY-----']
    pats = [rb'gh[pousr]_[A-Za-z0-9]{30,}', rb'github_pat_[A-Za-z0-9_]{50,}']
    def scan(data, label):
        assert not any(v in data for v in secrets), 'Credential value found in ' + label
        assert not any(v in data for v in markers), 'Private key found in ' + label
        assert not any(re.search(p, data) for p in pats), 'Token pattern found in ' + label
    files = {}
    archives = {}
    scan(raw, 'cloud_manifest.json')
    for info in manifest['archives']:
        path = OUT / 'archives' / info['name']
        blob = path.read_bytes()
        assert len(blob) == info['bytes'] and sha(blob) == info['sha256'], path
        z = zipfile.ZipFile(path)
        archives[info['name']] = z
        expected = {f['path']: f for f in manifest['files'] if f['archive'] == info['name']}
        assert len(z.namelist()) == len(set(z.namelist())) == len(expected)
        assert set(z.namelist()) == set(expected)
        for name, item in expected.items():
            data = z.read(name)
            assert len(data) == item['bytes'] and sha(data) == item['sha256'], name
            assert name not in files, 'Duplicate member across archives: ' + name
            files[name] = (z, item)
            scan(data, name)
            if name.endswith('.gz'):
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
                    for line in g:
                        scan(line, name)
            elif name.endswith('.npz'):
                with zipfile.ZipFile(io.BytesIO(data)) as nz:
                    for nn in nz.namelist():
                        scan(nz.read(nn), name + ':' + nn)
    def read(name):
        z, _ = files[name]
        return z.read(name)
    def load(name):
        return strict_load(read(name))
    def expose(name):
        write(OUT / 'raw' / name, read(name))

    histories = []
    dev_rows = {}
    round_counts = []
    for number in range(1, 13):
        prefix = 'results/seed_17/'
        gen_name = prefix + 'generation_%02d.json' % number
        gen = load(gen_name)
        assert gen['generation'] == number and gen['seed'] == 17
        model = prefix + 'policy_v%02d.json' % number
        assert sha(read(model)) == gen['model_file_sha256']
        round_name = prefix + 'round_%02d/index.json' % (number-1)
        index = load(round_name)
        assert sha(read(round_name)) == gen['collection_index_sha256']
        assert len(index['flights']) == gen['collected_flights'] == 800
        assert len({r['case'] for r in index['flights']}) == 800
        total_plans = 0
        for row in index['flights']:
            data_name = prefix + 'round_%02d/' % (number-1) + row['case'] + '.npz'
            assert sha(read(data_name)) == row['sha256']
            total_plans += row['n_plans']
        assert total_plans == gen['collected_plans']
        round_counts.append({'round': number-1, 'flights': 800, 'plans': total_plans})
        dp = prefix + 'development_v%02d/' % number
        result = load(dp + 'result.json')
        assert sha(read(dp + 'result.json')) == gen['development_result_sha256']
        opened = load(dp + 'opened.json')
        assert opened['evidence'] is False
        canonical_manifest = json.dumps(load(dp + 'manifest.json'), sort_keys=True,
                                        separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        assert sha(canonical_manifest) == opened['manifest_sha256']
        rows = [strict_load(line) for line in read(dp + 'flights.jsonl').splitlines() if line.strip()]
        assert len(rows) == len({r['case_id'] for r in rows}) == 800
        assert Counter(r['stratum'] for r in rows) == {'F': 400, 'M': 400}
        pairs = Counter(r['scenario_id'] for r in rows)
        assert len(pairs) == 400 and set(pairs.values()) == {2}
        counts = dict(Counter(r['failure_category'] for r in rows))
        assert counts == gen['development_failure_categories']
        assert sum(r['hit'] for r in rows) == gen['development_hits']
        assert abs(sum(r['G'] for r in rows)/800 - gen['development_mean_G']) < 1e-12
        summary = result['summary']['methods']['mbrl_policy']
        assert summary['failure_categories'] == counts and summary['hits'] == gen['development_hits']
        for row in rows:
            assert row['controller']['policy_sha256'] == gen['model_content_sha256']
            assert row['hit'] == (row['failure_category'] == 'COMPLETED_HIT')
        dev_rows[number] = {r['case_id']:r for r in rows}
        for name in files:
            if name.startswith(dp):
                expose(name)
        expose(gen_name)
        expose(prefix + 'round_%02d_timing.jsonl' % (number-1))
        expose(round_name)
        expose(prefix + 'round_%02d/collection_manifest.json' % (number-1))
        histories.append(gen)
    assert read('results/seed_17/round_12/progress.jsonl') == b''
    assert not any('final_test' in p or 'generation_13' in p for p in files)
    assert sum(r['plans'] for r in round_counts) == histories[-1]['fitted_plans'] == 236970
    for name in files:
        if name.startswith('operations/') or name.startswith('frozen_source/') or name in [
            'results/identity.json','results/seed_17/convergence.json','results/seed_17/policy_v12.json']:
            expose(name)

    replay = [strict_load(s) for s in read('diagnostic/replay/flights.jsonl').splitlines()]
    comparisons = []
    for row in replay:
        name = 'diagnostic/replay/evidence/mbrl_policy/' + row['case_id'] + '.jsonl.gz'
        assert sha(read(name)) == row['evidence_sha256']
        original = dev_rows[12][row['case_id']]
        fields = ['reason', 't_end', 'G', 'dD_km', 'dV_mps', 'failure_category']
        assert all(row[k] == original[k] for k in fields)
        comparisons.append({'case_id': row['case_id'], 'matches': fields,
                            'evidence_sha256': row['evidence_sha256']})
    for name in files:
        if name.startswith('diagnostic/') and not name.endswith('.gz'):
            expose(name)
    repaired = Path('D:/work/v4r-cert-diagnostic-replay-20261211/validation_repaired.json').read_bytes()
    assert strict_load(repaired)['status'] == 'VALID'
    write(OUT/'diagnostics/validation_repaired_posthoc.json', repaired)
    report_dir = ROOT/'experiments/v4r/full_dagger_convergence_20261210'
    for name in ['CERTIFICATION_DIAGNOSTICS_20261211_ZH.md', 'CERTIFICATION_REPLAY_V12_20261211_ZH.md']:
        write(OUT/'diagnostics'/name, (report_dir/name).read_bytes())

    columns = ['seed','generation','round','collected_flights','collected_plans','fitted_flights','fitted_plans',
               'development_cases','development_hits','development_hit_rate','development_mean_G',
               'training_error','internal_validation_error','normalized_policy_difference',
               'collection_seconds','fit_seconds','development_seconds','model_file_sha256']
    table = io.StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=columns, lineterminator='\n', extrasaction='ignore')
    writer.writeheader(); writer.writerows(histories)
    write(OUT/'generation_history.csv', table.getvalue().encode('utf-8'))
    totals = {k:sum(g[k] for g in histories) for k in ['collection_seconds','fit_seconds','development_seconds']}
    summary = {'status':'USER_STOPPED_PARTIAL_RUN','scientific_commit':FROZEN,
               'evidence_fixes_commit':'d7adef37c609006083f0b27b6952afd2270a3508',
               'available_fit_seed':17,'completed_generations':12,'planned_fit_seeds':[17,23,41,59,83],
               'archived_training_flight_records':9600,'training_plan_labels':236970,
               'r0_flights_reused_from_prior_collection':800,
               'development_evaluations':9600,'unique_development_cases':800,'unique_development_scenarios':400,
               'final_test_opened':False,'final_test_flights':0,
               'observed_best_generation':12,'model_selection_is_final_protocol_complete':False,
               'timing_note':'Recorded stage totals include the migrated R0 collection. They are not the elapsed wall time of persistent job 39439466.',
               'convergence':load('results/seed_17/convergence.json'),
               'latest_generation':histories[-1], 'recorded_stage_seconds_totals':totals,
               'slurm_job_elapsed_seconds':41449,'slurm_job_id':'39439466','slurm_job_status':'CANCELLED',
               'diagnostic_job_id':'39454620','diagnostic_elapsed_seconds':432,'diagnostic_job_status':'FAILED',
               'diagnostic_failure_scope':'Original final evidence validation failed after four flights completed.',
               'replay_comparisons':comparisons,
               'round_12':'Incomplete metadata only; zero collected flights; no generation 13.',
               'full_decision_evidence_available':'Only four diagnostic replay flights; original 9600 development evaluations had evidence=false.'}
    json_write(OUT/'partial_run_summary.json',summary)
    validation = {'status':'VERIFIED','archives_verified':len(archives),
                  'archive_members_verified':len(files),'training_npz_verified':9600,
                  'model_file_hashes_verified':12,'development_rows_verified':9600,
                  'replay_hashes_and_endpoints_verified':4,
                  'credentials_scan':'No active-environment credential values or private-key/GitHub-token patterns found in the packaged content; compressed evidence and NPZ members inspected.',
                  'original_cloud_data_modified':False,'training_or_flight_code_executed':False}
    json_write(OUT/'package_validation.json',validation)
    write(OUT/'.gitattributes', b'raw/** -text\narchives/** -text\ncloud_manifest.json -text\ndiagnostics/** -text\n')
    for name in ['package_cloud_results.py','prepare_results.py']:
        write(OUT/'tools'/name,(OPS/name).read_bytes())
    for z in archives.values():
        z.close()
    print(json.dumps({'validation':validation,'stage_seconds':totals,'last_hits':histories[-1]['development_hits']},indent=2))

if __name__=='__main__':
    main()

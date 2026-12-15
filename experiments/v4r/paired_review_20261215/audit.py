"""Verify and tabulate the stopped two-network run. Never trains or dispatches a job."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from target_rl import config
from target_rl.plan_identity import file_sha256
from target_rl.v4r import paired_evidence as ev
from .coverage_audit import training_zone
from .progress import load_progress
from .trace import validate_trace

EXPERIMENT = '6a0c48edbbc3531602b784fd47397c11df123f5353232f5db9fb3b78c02c1dd0'
SOURCE = 'eb80a4c2300c3b4a03027e4e57617ae98ae38067'
LEDGER = 'f979f1b502f99f197e0f46de20591d077d1f2e55c6844db31e4c6c0577a1c828'
ARMS = ('fixed', 'morph')
CTRL = {'fixed': 'dagger_fixed_s17', 'morph': 'mbrl_policy'}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return ev.strict_json(path.read_text(encoding='utf8'))


def load_manifest(root):
    meta = read(root/'identity.json')
    check(meta['id'] == EXPERIMENT == sha(canonical({k: v for k, v in meta.items() if k != 'id'})),
          'identity mismatch')
    check(meta['source'] == SOURCE and meta['model_content'] == meta['protocol']['hashes'], 'code or policy')
    check(file_sha256(root/'cases.json') == meta['cases_hash'] and
          file_sha256(config.ROOT/meta['config']['v4r']['region_file']) == meta['region_sha256'],
          'manifest or region file changed')
    ids = meta['physical']['candidate_geometry_ids']
    check(len(ids) == len(set(ids)) == 2091 and ids[1262] == 'F8D_01351', 'library index mapping')
    cases = read(root/'cases.json')
    check(len(cases) == len({c['case_id'] for c in cases}) == len({c['scenario_id'] for c in cases})
          == len({(c['target']['range_km'], c['target']['speed_mps']) for c in cases}) == 5000, 'design')
    check(file_sha256(root/'progress-39550075.jsonl') == LEDGER, 'different stop snapshot')
    check(not (root/'done.json').exists() and not (root/'results/done.json').exists(), 'unexpected full result')
    return meta, {c['case_id']: c for c in cases}


def record_path(r):
    return r['case_id'] + '_' + r['method'] + '.json.gz'


def verify(root, meta, case, r):
    method = r['method']
    cfg = meta['config']
    raw = (root/'records'/record_path(r)).read_bytes()
    check(sha(raw) == r['trace_sha256'], 'raw digest')
    archive = ev.strict_json(gzip.decompress(raw).decode('utf8'))
    data = archive['data']
    check(sha(canonical(data)) == archive['sha256'] and data['experiment'] == meta['id']
          and data['method'] == method and canonical(data['case']) == canonical(case), 'payload or case')
    flight = data['flight']
    row = flight['row']
    policy = meta['model_content'][method]
    check(row['case_id'] == case['case_id'] and row['method'] == CTRL[method] and
          row['seed'] == case['scenario']['seed'] and row['level'] == case['scenario']['level'], 'identity')
    ev.check_controller(row, {CTRL[method]: dict(kind=CTRL[method], policy_sha256=policy, certifier_q_margin=.05)})
    ev.check_row(row, case, cfg, *ev.validate_paired_config(cfg))
    if method == 'fixed':
        check(row['controller']['geometry'] == 'F8D_01351' and row['controller']['morph'] is False, 'lock')
    detail = validate_trace(flight, method, cfg)
    st = row['evidence_stats']
    check(row['controller']['cycles'] == len(flight['plans']) and flight['labels'] == [], 'cycles or labels')
    expected = {k: case[k] for k in ('case_id', 'scenario_id', 'panel', 'site', 'zone', 'rep')}
    expected.update(method=method, model_sha256=policy, trace_sha256=sha(raw),
                    inference_s=row['controller']['inference_wall_s'], ocp_attempts=st['oracle_attempts'])
    for k in ('target_range_km', 'target_speed_mps', 'hit', 'failure_category', 'reason', 'dD_km',
              'dV_mps', 'G', 'n_switches', 'wall_s', 'V_end', 'range_km', 'h_end', 'min_margin',
              't_end', 'physical_violation'):
        expected[k] = row[k]
    check(canonical(r) == canonical(expected), 'trace/ledger disagreement')
    reasons = row.get('not_certified', {}).get('reasons', {})
    violations = sorted(k for k, v in st['minimum_margins'].items() if v < -1e-7)
    check(violations == sorted(row['violated_constraints']), 'constraint labels')
    return dict(r, **detail, ocp_pre=st['oracle_solver_calls']['pre'], ocp_post=st['oracle_solver_calls']['post'],
                ocp_accepted=st['oracle_accepted'], channels=row['channels'],
                final_refusal_reasons=reasons, violated_constraints=violations,
                at_horizon=row['t_end'] == cfg['mission']['duration_s'], complete=ev.completed(row))


def error_class(r):
    if not r['complete']:
        return r['failure_category']
    d, v = r['dD_km'], r['dV_mps']
    return ('short' if d < -5 else 'long' if d > 5 else 'ok') + '/' + (
        'slow' if v < -25 else 'fast' if v > 25 else 'ok')


def count_events(rows, key):
    c = Counter()
    for r in rows:
        c.update(r[key])
    return dict(c)


def describe(rows):
    completed = [r for r in rows if r['complete']]
    refused = [r for r in rows if r['failure_category'] == 'CERTIFICATION_REJECTED']
    return dict(n=len(rows), hits=sum(r['hit'] for r in rows),
                categories=dict(Counter(r['failure_category'] for r in rows)),
                constraints=count_events(rows, 'violated_constraints'),
                ended_before_horizon=sum(not r['at_horizon'] for r in rows),
                noncompleted=len(rows)-len(completed),
                refusal_flights_by_reason=dict(Counter('|'.join(sorted(r['final_refusal_reasons']))
                                                       or 'unreported' for r in refused)),
                refusal_candidate_counts=count_events(refused, 'final_refusal_reasons'),
                refused_without_oracle_events=sum(not r['ocp_attempts'] for r in refused),
                refused_last_300s=sum(r['t_end'] >= 900 for r in refused),
                completed_error_counts=dict(Counter(map(error_class, completed))),
                channels=count_events(rows, 'channels'),
                **{k: sum(r[k] for r in rows) for k in ('ocp_attempts','ocp_accepted','ocp_pre','ocp_post',
                                                        'n_switches', 'zero_level_switches')})


def endpoints(rows):
    check(all(r['complete'] for r in rows), 'partial endpoint compared')
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), mean_dD_km=mean(r['dD_km'] for r in rows),
                mean_dV_mps=mean(r['dV_mps'] for r in rows),
                mae_D_km=mean(abs(r['dD_km']) for r in rows),
                mae_V_mps=mean(abs(r['dV_mps']) for r in rows),
                median_switches=median(r['n_switches'] for r in rows),
                median_positive_request_s=median(r['positive_request_s'] for r in rows))


def paired(group):
    both = [p for p in group if all(p[k]['complete'] for k in ARMS)]
    result = dict(n=len(group), outcomes=dict(Counter(p['outcome'] for p in group)),
                  completed_both={k: endpoints([p[k] for p in both]) for k in ARMS})
    for k in ARMS:
        result[k] = describe([p[k] for p in group])
    return result


def summarize(cases, rows, cfg):
    by = defaultdict(dict)
    for r in rows:
        arms = by[r['case_id']]
        check(r['method'] not in arms, 'repeated arm')
        arms[r['method']] = r
    sites = []
    for cid, c in cases.items():
        d = by[cid]
        if len(d) < 2:
            outcome = 'unobserved' if not d else 'unpaired_' + next(iter(d))
        else:
            outcome = ('neither', 'morph_only', 'fixed_only', 'both')[2*int(d['fixed']['hit']) + int(d['morph']['hit'])]
        sites.append(dict(case_id=cid, scenario_id=c['scenario_id'], panel=c['panel'], historical_hulls=c['zone'],
                          training_zone=training_zone(c, cfg), target_km=c['target']['range_km'],
                          target_mps=c['target']['speed_mps'], outcome=outcome, **d))
    matched = [p for p in sites if all(k in p for k in ARMS)]
    panels = {'paired': matched}
    for field, keys in [('panel', ['grid','dense']), ('training_zone', ['F','M','outside']),
                        ('outcome', ['fixed_only','morph_only', 'both', 'neither'])]:
        for key in keys:
            panels[key] = [p for p in matched if p[field] == key]
    report = dict(status='CANCELLED_PARTIAL', planned_sites=len(sites), observations=len(rows),
                  completed_pairs=len(matched), outcomes=dict(Counter(p['outcome'] for p in sites)),
                  observed_arms={k: describe([r for r in rows if r['method'] == k]) for k in ARMS},
                  groups={name: paired(group) for name, group in panels.items()})
    report['coverage'] = {p: dict(Counter(q['training_zone'] for q in sites if q['outcome'] == p))
                          for p in report['outcomes']}
    report['by_panel_and_support'] = {
        panel: {zone: dict(Counter(q['outcome'] for q in sites if q['panel'] == panel and q['training_zone'] == zone))
                for zone in ('F','M','outside')} for panel in ('grid','dense')}
    return report, sites


def export_sites(file, sites):
    cols = ['case_id','scenario_id','panel','historical_hulls','training_zone','target_km','target_mps','outcome']
    vals = ['failure_category','hit','G','t_end','dD_km','dV_mps','n_switches','positive_request_s',
            'zero_level_switches','ocp_attempts','ocp_pre','ocp_post','ocp_accepted','min_margin',
            'final_refusal_reasons','violated_constraints','trace_sha256']
    with file.open('x', encoding='utf-8-sig', newline='') as f:
        out = csv.writer(f)
        out.writerow(cols + [k+'_'+v for k in ARMS for v in vals])
        for q in sites:
            row = [q[c] for c in cols]
            for k in ARMS:
                for v in vals:
                    x = q[k][v] if k in q else ''
                    row.append(canonical(x).decode() if isinstance(x, (list,dict)) else x)
            out.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, out = args.snapshot, args.output
    meta, cases = load_manifest(root)
    rows = load_progress(root)
    check(len(rows) == 5998 and all(r['case_id'] in cases and r['method'] in ARMS for r in rows), 'unexpected observation')
    check({p.name for p in (root/'records').glob('*.json.gz')} == {record_path(r) for r in rows}, 'trace inventory')
    checked = []
    for r in rows:
        try:
            checked.append(verify(root, meta, cases[r['case_id']], r))
        except Exception as e:
            raise ValueError(record_path(r)) from e
    report, sites = summarize(cases, checked, meta['config'])
    report.update(source=SOURCE, original_experiment=EXPERIMENT, flight_ledger=LEDGER,
                  verified_traces=len(checked), policy_sha256=meta['model_content'])
    out.mkdir(parents=True, exist_ok=False)
    export_sites(out/'sites.csv', sites)
    export_sites(out/'fixed_only.csv', [q for q in sites if q['outcome']=='fixed_only'])
    with (out/'verified.jsonl').open('xb') as f:
        for row in checked:
            f.write(canonical(row)+b'\n')
    report['files'] = {p.name: file_sha256(p) for p in out.iterdir()}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(report['status'], len(checked), report['completed_pairs'], report['outcomes'])


if __name__ == '__main__':
    main()

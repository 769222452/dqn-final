"""Pure Python evidence verifier for paired, full P34 flights.

Read-only and independent of simulator code, custom packages and NumPy.
Validates manifests, model and task identities, re-derives flight hit bits from
terminal records, and computes the two-sided exact paired test by binomial sums.
This is an outcome audit, not a second integration of the physics or an
independent reproduction of training.
"""
import argparse
import csv
import hashlib
import json
import lzma
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = ('historical', 'rescue_fit', 'fresh_fit')
DEV = ('development', 'focus_dev')
TEST = ('confirm', 'archive', 'focus_confirm')

def require(ok, note):
    if not ok:
        raise ValueError(note)

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def digest(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode())

def load(path):
    return json.loads(path.read_bytes())

def seal(key):
    base = HERE / 'runs' / key
    meta, jobs, rows = [load(base / (x + '.json')) for x in ('seal', 'plan', 'records')]
    require(meta == dict(uid=digest(jobs), n=len(rows), records=digest(rows)), 'seal ' + key)
    return meta['uid'], jobs, rows

def candidates(name, cohort, uid, tasks, binding):
    require(name.isidentifier() and cohort not in FIT, 'only locked candidates')
    if cohort in TEST:
        require(name == 'confirm', 'one candidate per audit')
    model = load(HERE / 'freeze' / (name + '.json'))
    require(model['name'] == name and digest(model['policy']) == model['policy_sha']
            and model['binding'] == binding
            and model['cohorts'] == sha((HERE / 'cohorts/index.json').read_bytes())
            and model['protocol'] == sha((HERE / 'protocol.md').read_bytes()), 'model binding')
    for stem, expected in model['modules'].items():
        require(stem.isidentifier() and sha((HERE / (stem + '.py')).read_bytes()) == expected, 'module ' + stem)
    if cohort in TEST:
        d = model['description']
        require(d['winner'].isidentifier() and d['winner'] in d['audit_candidates'], 'selection identity')
        original = load(HERE / 'freeze' / (d['winner'] + '.json'))
        require(digest(original) == d['parent'] and model['policy_sha'] == original['policy_sha']
                and model['entry'] == original['entry'] and model['modules'] == original['modules'],
                'selection mismatch')
    key = 'eval_' + name + '_' + cohort
    uid_j, plan, rows = seal(key)
    require(plan['tasks'] == tasks and plan['cohort'] == cohort and plan['basis'] == uid
            and plan['frozen_id'] == digest(model) and plan['policy_sha'] == model['policy_sha']
            and set(rows) == {x['seed'] + '_J' for x in tasks}, 'paired candidate')
    return uid_j, rows, key, digest(model)

def endpoint(r, x):
    distance, speed = x['target_range_km'], x['target_speed_mps']
    require(r['case_id'] == x['task'] and str(r['seed']) == x['seed']
            and r['level'] == 'L2' and (r['target_range_km'], r['target_speed_mps']) == (distance, speed),
            'target or scenario')
    require(all(math.isfinite(r[k]) for k in ('G', 'range_km', 'V_end', 'dD_km',
            'dV_mps', 'min_margin', 't_end')), 'invalid record')
    d, v = r['range_km'] - distance, r['V_end'] - speed
    require(abs(d - r['dD_km']) < 1e-8 and abs(v - r['dV_mps']) < 1e-8, 'terminal residual')
    ok = r['reason'] == 'END' and r['t_end'] == 1200 and abs(d) <= 5 and abs(v) <= 25
    require(ok == r['hit'] == (r['failure_category'] == 'COMPLETED_HIT')
            and not (ok and r['physical_violation']), 'inconsistent success or physical violation')
    return dict(hit=int(ok), d=r['dD_km'], v=r['dV_mps'], G=r['G'], time=r['t_end'],
                reason=r['failure_category'], violation=int(r['physical_violation']),
                margin=r['min_margin'], switch=r['n_switches'])

def evidence(folder, uid, receipt, role, x, binding, frozen):
    key = x['seed'] + '_' + role
    data = (folder / uid[:20] / (key + '.xz')).read_bytes()
    require(sha(data) == receipt['sha'] and len(data) == receipt['size'], 'evidence ' + key)
    item = json.loads(lzma.decompress(data))
    stamp, body = item['stamp'], item['body']
    case = stamp['case']
    require(stamp['key'] == key and stamp['uid'] == uid and stamp['method'] == role
            and stamp['extra'] == frozen and case['case_id'] == x['task']
            and str(case['scenario']['seed']) == x['seed'] and case['scenario']['level'] == 'L2'
            and case['target']['range_km'] == x['target_range_km']
            and case['target']['speed_mps'] == x['target_speed_mps'], 'paired scenario ' + key)
    r = body['data']['row']
    o = endpoint(r, x)
    require(receipt == dict(key=key, seed=x['seed'], method=role, tile=x['tile'], sha=sha(data),
                            size=len(data), **o), 'receipt ' + key)
    c = r['controller']
    require(c['morph'], 'permission')
    if role == 'T':
        require(c['teacher_sha256'] == binding['teacher'] and 'policy_sha256' not in c, 'teacher')
        start = body['data']['labels'][0][0]
    else:
        require(c['policy_sha256'] == binding['model'] and 'teacher_sha256' not in c
                and not body['labels'], 'student')
        start = body['decisions'][0]['obs']
    if role == 'J':
        require(body['restart_s'] == 0 and body['frozen_id'] == frozen, 'intervention replay')
    return case, start, o

def paired(hits, a, b):
    plus = sum(v[a] > v[b] for v in hits)
    minus = sum(v[a] < v[b] for v in hits)
    n = plus + minus
    numerator = 2 * sum(math.comb(n, j) for j in range(min(plus, minus) + 1))
    return dict(win=plus, loss=minus, net=plus-minus, paired_p=min(1., numerator / (1 << n)))

def verify(folder, cohort, policy=None):
    require(cohort in FIT + DEV + TEST and (cohort in FIT) == (policy is None), 'wrong partition')
    idx = load(HERE / 'cohorts/index.json')
    tasks = load(HERE / 'cohorts' / (cohort + '.json'))
    h = idx['files'][cohort]
    require(sha((HERE / 'population.py').read_bytes()) == idx['entry']
            and digest(tasks) == h['sha'] and len(tasks) == h['n'] == len({x['seed'] for x in tasks})
            and all(x['seed'].isdecimal() for x in tasks), 'cohort')
    uid, plan, rec = seal(cohort)
    require(plan['tasks'] == tasks and set(rec) == {x['seed'] + '_' + r for x in tasks for r in 'IT'}, 'anchors')
    binding = plan['binding']
    sources = {r: (uid, rec, None) for r in 'IT'}
    out = cohort
    if policy:
        new, jrec, out, frozen = candidates(policy, cohort, uid, tasks, binding)
        sources['J'] = (new, jrec, frozen)
    rep = HERE / 'reports' / out
    hits = []
    with (rep / 'pairs.csv').open(encoding='utf-8-sig', newline='') as handle:
        lines = list(csv.DictReader(handle))
    require(len(lines) == len(tasks), 'paired counts')
    for x, line in zip(tasks, lines):
        require(line['seed'] == x['seed'] and line['tile'] == x['tile'], 'CSV order')
        cases, obs, bits = [], [], {}
        for m, (run, seq, model) in sources.items():
            case, start, r = evidence(folder, run, seq[x['seed'] + '_' + m], m, x, binding, model)
            require(all(line[m + '_' + k] == str(v) for k,v in r.items()), 'CSV endpoints')
            cases.append(case)
            obs.append(start)
            bits[m] = r['hit']
        require(all(c == cases[0] for c in cases) and all(o == obs[0] for o in obs),
                'different input ' + x['seed'])
        hits.append(bits)
    check = load(rep / 'totals.json')
    counts = {m: sum(v[m] for v in hits) for m in sources}
    require(check['stats']['n'] == len(hits) and all(check['stats'][m + '_hit'] == n
            for m, n in counts.items()), 'summary counts')
    comparisons = {}
    for k in (['T-I', 'J-I', 'J-T'] if policy else ['T-I']):
        score = paired(hits, *k.split('-'))
        require(all((math.isclose(check['comparisons'][k][a], b, rel_tol=1e-10, abs_tol=1e-300)
            if a == 'paired_p' else check['comparisons'][k][a] == b) for a, b in score.items()),
            'paired contrast ' + k)
        comparisons[k] = score
    return dict(cohort=cohort, policy=policy, n=len(hits), counts=counts, contrasts=comparisons)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('vault', type=Path)
    ap.add_argument('cohort', choices=FIT + DEV + TEST)
    ap.add_argument('policy', nargs='?')
    a = ap.parse_args()
    print(json.dumps(verify(a.vault, a.cohort, a.policy), sort_keys=True))

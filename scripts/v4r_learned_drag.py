"""Learned-drag strong PC: telemetry collection, model fit, paired certified evaluation.

  telemetry --seeds LO HI --out DIR [--workers N]
  fit       --telemetry DIR [DIR ...] --out MODEL.json
  evaluate  --seeds LO HI --model MODEL.json --out DIR [--workers N] [--evidence] [--methods a,b]
            [--certifier-q-margin M]

Seeds name disturbance scenarios; each scenario carries its F and M target (the frozen
V4R target sampler). Output directories are created exclusively and never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TARGET_RL_CONFIG', 'configs/v4r_decision_restart_s23.yaml')
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, str(ROOT/'src'))
os.chdir(ROOT)

METHODS = ('strong_pc_morph', 'learned_drag_pc_morph')


def cases_for(lo, hi, allow_configured=False):
    from target_rl import config
    from target_rl.v4r.contracts import split_cases
    cfg = config.load()
    used = {name: tuple(v) for name, v in cfg['v4r']['splits'].items()}
    for name, (a, b) in used.items():
        if not (hi < a or lo > b) and not allow_configured:
            raise SystemExit(f'Seeds {lo}..{hi} overlap the configured {name} split {a}..{b}')
    cfg = dict(cfg, v4r=dict(cfg['v4r'], splits=dict(cfg['v4r']['splits'], test=[lo, hi])))
    out = []
    for c in split_cases(cfg, 'test'):
        c = dict(c, case_id=c['case_id'].replace('test_', 'ld_', 1))
        out.append(c)
    return out


def _write(path, text):
    # LF on every platform, so hashes of committed artifacts match their git checkout.
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _source():
    import subprocess
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return dict(commit=commit, tracked_changes=bool(dirty))


# ------------------------------------------------------------------------------------------- telemetry
def _telemetry_job(args):
    case, out = args
    from target_rl import config
    from target_rl.v4r.drag_residual import telemetry_flight
    t0 = time.perf_counter()
    result, rows = telemetry_flight(case, config.load())
    path = Path(out)/f"{case['case_id']}.npy"
    np.save(path, rows)
    return dict(case=case['case_id'], stratum=case['case_id'][-1], hit=bool(result['hit']), G=result['G'],
                dD=result['dD_km'], dV=result['dV_mps'], category=result['failure_category'],
                n_rows=int(len(rows)), sha256=_sha(path), wall=time.perf_counter()-t0)


def telemetry(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cases = cases_for(a.seeds[0], a.seeds[1])
    rows = _pool(_telemetry_job, [(c, str(out)) for c in cases], a.workers)
    from target_rl.v4r.drag_residual import TELEMETRY_SCHEMA, TELEMETRY_COLUMNS
    index = dict(schema=TELEMETRY_SCHEMA, columns=list(TELEMETRY_COLUMNS), seeds=list(a.seeds),
                 source=_source(), created=datetime.now(timezone.utc).isoformat(),
                 flights=sorted(rows, key=lambda r: r['case']))
    _write(out/'index.json', json.dumps(index, indent=1))
    print('TELEMETRY_COMPLETE', sum(r['hit'] for r in rows), '/', len(rows), flush=True)


# ------------------------------------------------------------------------------------------- fit
def fit(a):
    from target_rl.plan_identity import content_hash
    from target_rl.v4r.drag_residual import fit_model, measurements
    out = Path(a.out)
    if out.exists():
        raise SystemExit('Model output exists; never overwritten')
    flights, identity = [], []
    for d in a.telemetry:
        d = Path(d)
        index = json.loads((d/'index.json').read_text(encoding='utf-8'))
        for f in index['flights']:
            path = d/f"{f['case']}.npy"
            if _sha(path) != f['sha256']:
                raise SystemExit('Telemetry file changed: '+str(path))
            flights.append((f['case'], measurements(np.load(path))))
        identity.append(dict(seeds=index['seeds'], source=index['source'], index_sha256=_sha(d/'index.json')))
    model = fit_model(flights, fit_identity=dict(telemetry=identity, id=content_hash(identity)))
    _write(out, json.dumps(model, indent=1))
    print(json.dumps({k: model[k] for k in ('n_flights', 'n_measurements', 'sha256')}))
    for key in ('h', 'g'):
        print(key, {k: v for k, v in model[key].items() if k != 'beta'})


# ------------------------------------------------------------------------------------------- evaluate
_MODEL = {}


def _eval_job(args):
    method, case, model_path, evidence_dir, q_margin = args
    from target_rl import config
    from target_rl.v4r.flights import pc_flight
    from target_rl.v4r.drag_residual import learned_pc_flight, verify_model
    cfg = config.load()
    evidence = None
    if evidence_dir:
        evidence = Path(evidence_dir)/method/f"{case['case_id']}.jsonl.gz"
        evidence.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if method == 'strong_pc_morph':
        out = pc_flight(case, True, cfg, evidence)
    elif method == 'learned_drag_pc_morph':
        if model_path not in _MODEL:
            _MODEL[model_path] = verify_model(json.loads(Path(model_path).read_text(encoding='utf-8')))
        out = learned_pc_flight(case, cfg, _MODEL[model_path], evidence, q_margin)
    else:
        raise ValueError(method)
    r = out['result']
    keep = ('G', 'hit', 'feasible', 'reason', 't_end', 'range_km', 'V_end', 'h_end', 'dD_km', 'dV_mps',
            'n_switches', 'failure_category', 'total_failure', 'physical_violation', 'min_margin', 'channels')
    row = dict(method=method, case_id=case['case_id'], scenario_id=case['scenario_id'],
               stratum=case['case_id'][-1], **{k: r.get(k) for k in keep},
               evidence_stats=r.get('evidence_stats'), wall_s=time.perf_counter()-t0,
               controller=out['controller'])
    if evidence is not None:
        row['evidence_sha256'] = _sha(evidence)
    return row


def cluster_bootstrap(rows, left, right, n=10000, seed=20261207):
    by = {}
    for r in rows:
        by.setdefault(r['scenario_id'], {}).setdefault(r['method'], {})[r['case_id']] = r
    diffs = []
    for sid in sorted(by):
        a, b = by[sid][left], by[sid][right]
        if set(a) != set(b):
            raise ValueError('Unpaired cluster '+sid)
        diffs.append([np.mean([float(a[c]['hit'])-float(b[c]['hit']) for c in a]),
                      np.mean([float(a[c]['G'])-float(b[c]['G']) for c in a])])
    d = np.asarray(diffs)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean(axis=0) for _ in range(n)])
    return dict(comparison=f'{left} minus {right}', clusters=len(d), mean_hit_difference=float(d[:, 0].mean()),
                hit_95pct=np.quantile(boot[:, 0], [.025, .975]).tolist(),
                mean_G_difference=float(d[:, 1].mean()), G_95pct=np.quantile(boot[:, 1], [.025, .975]).tolist(),
                bootstrap=n, resampling='whole disturbance scenario with both targets')


def summarize(rows, methods, cases):
    ids = sorted(c['case_id'] for c in cases)
    per = {m: {r['case_id']: r for r in rows if r['method'] == m} for m in methods}
    for m in methods:
        if sorted(per[m]) != ids:
            raise ValueError('Incomplete denominator for '+m)
    out = dict(cases=len(ids), scenarios=len({c['scenario_id'] for c in cases}), methods={})
    for m in methods:
        rr = list(per[m].values())
        out['methods'][m] = dict(
            hits=sum(r['hit'] for r in rr), hit_rate=float(np.mean([r['hit'] for r in rr])),
            by_stratum={s: [sum(r['hit'] for r in rr if r['stratum'] == s), sum(r['stratum'] == s for r in rr)]
                        for s in 'FM'},
            mean_G=float(np.mean([r['G'] for r in rr])),
            mean_abs_dD_km=float(np.mean([abs(r['dD_km']) for r in rr])),
            mean_abs_dV_mps=float(np.mean([abs(r['dV_mps']) for r in rr])),
            physical_violations=sum(bool(r['physical_violation']) for r in rr),
            total_failures=sum(bool(r['total_failure']) for r in rr),
            failure_categories=dict(sorted(Counter(r['failure_category'] for r in rr).items())),
            mean_switches=float(np.mean([r['n_switches'] for r in rr])))
    if len(methods) == 2:
        a, b = methods[1], methods[0]
        out['paired'] = cluster_bootstrap(rows, a, b)
        out['rescued'] = [c for c in ids if not per[b][c]['hit'] and per[a][c]['hit']]
        out['lost'] = [c for c in ids if per[b][c]['hit'] and not per[a][c]['hit']]
    return out


def evaluate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    methods = tuple(a.methods.split(',')) if a.methods else METHODS
    model = json.loads(Path(a.model).read_text(encoding='utf-8'))
    from target_rl.v4r.drag_residual import verify_model
    verify_model(model)
    cases = cases_for(a.seeds[0], a.seeds[1], a.development_reuse)
    if {int(c['scenario']['seed']) for c in cases} & {int(c.rsplit('_', 2)[1]) for c in model['fit_cases']}:
        raise SystemExit('Evaluation scenarios overlap the model-fit scenarios')
    opened = dict(opened=datetime.now(timezone.utc).isoformat(), seeds=list(a.seeds), methods=list(methods),
                  cases=len(cases), model_sha256=model['sha256'], model_file_sha256=_sha(a.model),
                  source=_source(), workers=a.workers, evidence=bool(a.evidence),
                  certifier_q_margin=a.certifier_q_margin,
                  development_reuse_of_configured_split=bool(a.development_reuse))
    _write(out/'opened.json', json.dumps(opened, indent=1))
    jobs = [(m, c, str(Path(a.model).resolve()), str(out/'evidence') if a.evidence else None,
             a.certifier_q_margin) for c in cases for m in methods]
    stream = (out/'flights.jsonl').open('a', encoding='utf-8')
    rows = _pool(_eval_job, jobs, a.workers, stream)
    stream.close()
    summary = summarize(rows, methods, cases)
    result = dict(schema='v4r-learned-drag-paired-test/1', opened=opened, summary=summary)
    _write(out/'result.json', json.dumps(result, indent=1))
    print('EVALUATION_RESULT '+json.dumps(summary), flush=True)


def _pool(fn, jobs, workers, stream=None):
    from multiprocessing import get_context
    rows = []
    ctx = get_context('spawn')
    with ctx.Pool(workers) as pool:
        for row in pool.imap_unordered(fn, jobs):
            rows.append(row)
            line = json.dumps(row)
            if stream is not None:
                stream.write(line+'\n')
                stream.flush()
            brief = {k: row.get(k) for k in ('method', 'case_id', 'case', 'hit', 'dD_km', 'dV_mps', 'dD', 'dV')
                     if k in row}
            print(json.dumps(brief), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('telemetry')
    t.add_argument('--seeds', nargs=2, type=int, required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--workers', type=int, default=6)
    f = sub.add_parser('fit')
    f.add_argument('--telemetry', nargs='+', required=True)
    f.add_argument('--out', required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--seeds', nargs=2, type=int, required=True)
    e.add_argument('--model', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--workers', type=int, default=6)
    e.add_argument('--evidence', action='store_true')
    e.add_argument('--methods', default='')
    e.add_argument('--certifier-q-margin', type=float, default=None,
                   help='learned PC plans must keep the standard-atmosphere dynamic pressure below (1-margin) q_max')
    e.add_argument('--development-reuse', action='store_true',
                   help='allow already exposed configured splits; never for an independent test')
    a = ap.parse_args()
    dict(telemetry=telemetry, fit=fit, evaluate=evaluate)[a.cmd](a)


if __name__ == '__main__':
    main()

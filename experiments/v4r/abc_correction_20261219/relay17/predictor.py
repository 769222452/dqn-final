"""Forecast endpoint errors if the frozen ARS policy continues from its own states.

Fit and diagnostics use only the 120 P0S17 base flights on the fit panel.
This is a warning model. It does not estimate the effect of a different plan.
Run with python -B -m relay17.predictor for a JSON out-of-fold report.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SEEDS = tuple(range(45312000, 45312120))
TIMES = tuple(range(0, 1200, 48))
LEVELS = (0., .2, .4, .6, .8, 1.)
# policy_control.observe: obs[23] = clipped LearnedDrag.scale(env) minus 1.
# obs[15] is the last requested w, not the realized geometry.
OBS = (0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 23)
RIDGE = 10.
NFOLDS = 5
SCHEMA = 'relay17-ars-forecast/1'
PARENT = '10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47'
KEY = '9da59639ee7ca2037097078934a76b13442dc4e54d43bd01735daf105e14fd58'
BASE = '46ae439df871fb28abe86bae185dd7f20a715ed5414f65a7cae873caff83f03e'


def _digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _vector(values, shape, name):
    x = np.asarray(values, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'{name} must have shape {shape} and finite values')
    return x


def _features(t, obs, u):
    if t not in TIMES:
        raise ValueError(f'expected 48 s update in [0,1152], got t={t}')
    o = _vector(obs, (30,), 'observation')
    p = _vector(u, (6,), 'ARS plan before pressure cap')
    if abs(o[3] - t / 1200.) > 1e-10 or o[17] != 0 or o[18] != 1:
        raise ValueError(f't={t}: inconsistent clock, stale or incomplete nominal prediction')
    if np.any((p[:3] < .3) | (p[:3] > .95)) or np.any((p[3:] < 0) | (p[3:] > 1)):
        raise ValueError(f't={t}: out-of-bounds ARS plan')
    # Same deterministic lower-index tie handling as joint_plan.nearest_index.
    w = p[3 + int(t >= 400) + int(t >= 800)]
    dist = np.abs(np.asarray(LEVELS) - w)
    requested = LEVELS[np.flatnonzero(dist <= dist.min() + 1e-12)[0]]
    x = np.r_[o[list(OBS)], p[2], p[5], requested]
    return x, 100. * o[13:15]


def _read(seed):
    if seed not in SEEDS:
        raise ValueError('fit panel only')
    path = Path(os.environ['P0S17_ROOT']) / 'flights' / 'base' / f'{seed}.json.gz'
    with gzip.open(path, 'rb') as f:
        record = json.load(f)
    case, d = record['case'], record['data']
    r = d['row']
    if not (record['key'] == KEY and record['backbone'] == PARENT and record['model'] == BASE
            and record['role'] == 'base' and record['digest'] == _digest(d)
            and case['split'] == 'fit' and case['scenario']['seed'] == seed == r['seed']
            and case['case_id'] == r['case_id'] == f'center17_fit_{seed}_0'
            and r['controller']['policy_sha256'] == PARENT and r['controller']['morph'] is True
            and r['level'] == 'L2' and r['t_end'] == 1200 and not r['failed']
            and not r['physical_violation'] and len(d['requests']) == 100):
        raise ValueError(f'{seed}: incomplete or mismatched frozen base flight')
    y = _vector([r['dD_km'], r['dV_mps']], (2,), 'endpoint errors')
    direct = [r['range_km'] - case['target']['range_km'], r['V_end'] - case['target']['speed_mps']]
    if not np.allclose(y, direct, atol=1e-8, rtol=0) or r['hit'] != bool(np.all(abs(y) <= [5., 25.])):
        raise ValueError(f'{seed}: reported endpoint or hit mismatch')
    features, nominal = [], []
    for t, tr, plan in zip(TIMES, d['trace'], d['plans'], strict=True):
        req = d['requests'][t // 12]
        x, z = _features(t, tr[2], plan[1])
        if not (t == tr[0] == plan[0] == req['t'] and plan[1] == req['retained']
                and x[-1] == req['requested_w']):
            raise ValueError(f'{seed} t={t}: observation, plan or requested level mismatch')
        features.append(x)
        nominal.append(z)
    return features, nominal, y, record['digest']


def _data():
    x, z, y, sha = zip(*(_read(s) for s in SEEDS))
    return np.array(x), np.array(z), np.array(y), _digest(list(zip(SEEDS, sha)))


def _regress(x, residual):
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-6)
    bias = residual.mean(axis=0)
    a = (x - mu) / sd
    coef = np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (residual - bias))
    if not np.isfinite(coef).all():
        raise FloatingPointError('nonfinite ridge coefficients')
    return dict(mu=mu.tolist(), sd=sd.tolist(), bias=bias.tolist(), coef=coef.tolist())


def _evaluate(head, x, nominal):
    size = len(OBS) + 3
    mu = _vector(head['mu'], (size,), 'mu')
    sd = _vector(head['sd'], (size,), 'sd')
    coef = _vector(head['coef'], (size, 2), 'coef')
    bias = _vector(head['bias'], (2,), 'bias')
    if (sd <= 0).any():
        raise ValueError('normalization scale must be positive')
    out = nominal + ((x - mu) / sd) @ coef + bias
    if not np.isfinite(out).all():
        raise FloatingPointError('nonfinite endpoint forecast')
    return out


def fit():
    """Fit all 25 residual heads on the entire fit panel and return a JSON-compatible model."""
    x, z, y, sha = _data()
    heads = {str(t): _regress(x[:, i], y - z[:, i]) for i, t in enumerate(TIMES)}
    return dict(schema=SCHEMA, parent=PARENT, source_key=KEY, source_model=BASE,
                fit_seeds=list(SEEDS), data_sha256=sha, obs_indices=list(OBS), ridge=RIDGE, heads=heads)


def forecast(model, t, obs, u):
    """Return (actual minus target) in km and m/s, given obs and the unmodified ARS proposal."""
    if (model['schema'] != SCHEMA or model['parent'] != PARENT or model['source_key'] != KEY
            or model['source_model'] != BASE or model['obs_indices'] != list(OBS) or model['ridge'] != RIDGE):
        raise ValueError('incompatible ARS forecast model')
    x, nominal = _features(t, obs, u)
    out = _evaluate(model['heads'][str(int(t))], x, nominal)
    return float(out[0]), float(out[1])


def _counts(truth, alarm):
    return dict(tp=int(sum(truth & alarm)), fp=int(sum(~truth & alarm)),
                fn=int(sum(truth & ~alarm)), tn=int(sum(~truth & ~alarm)))


def oof():
    """Grouped 5-fold diagnosis of the warning model, conditional on the frozen ARS policy.

    The backbone itself was trained on these scenarios. This is neither an
    independent policy evaluation nor evidence of counterfactual recoveries.
    """
    x, z, y, sha = _data()
    folds = np.arange(len(SEEDS)) % NFOLDS
    miss = np.any(abs(y) > [5., 25.], axis=1)
    short = y[:, 0] < -10.
    rows = {}
    for i, t in enumerate(TIMES):
        pred = np.full_like(y, np.nan)
        for f in range(NFOLDS):
            train = folds != f
            head = _regress(x[train, i], y[train] - z[train, i])
            pred[~train] = _evaluate(head, x[~train, i], z[~train, i])
        if not np.isfinite(pred).all():
            raise FloatingPointError(f't={t}: missing out-of-fold predictions')
        rows[str(t)] = dict(
            mae=np.mean(abs(y - pred), axis=0).tolist(),
            nominal_mae=np.mean(abs(y - z[:, i]), axis=0).tolist(),
            miss=_counts(miss, np.any(abs(pred) > [5., 25.], axis=1)),
            short=_counts(short, pred[:, 0] < -10.))
    return dict(schema=SCHEMA, parent=PARENT, data_sha256=sha, n=len(SEEDS), folds=NFOLDS,
                fold_rule='(scenario_seed - 45312000) % 5', ridge=RIDGE,
                units=['km', 'm/s'], short_rule='dD_km < -10', by_time=rows)


if __name__ == '__main__':
    print(json.dumps(oof(), allow_nan=False, indent=2))

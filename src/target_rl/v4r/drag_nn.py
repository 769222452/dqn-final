"""Neural-network ensemble for the within-flight drag residual, tabulated for use in flight.

Same targets and within-flight loss as the polynomial model in drag_residual:
the unknown per-flight scale is removed by demeaning both the label and the
network output inside every flight, so only the shape over (Mach, CL, morph)
is learned. Each member is a 3-32-32-1 tanh network trained with Adam on a
subset of distinct flights from a bootstrap draw; repeated indices carry no extra
weight. Early stopping uses omitted flights when available.
For flight the ensemble mean and spread are tabulated on a fixed grid and read
by trilinear interpolation, which keeps a prediction as fast as before.
"""
from __future__ import annotations

import math

import numpy as np

SCHEMA = 'v4r-learned-drag-nn/2'
ANCHOR = (6., .06, 0.)
GRID = dict(mach=(3.5, 8.25, 39), cl=(-.02, .14, 33), w=(0., 1., 11))
HIDDEN = 32
TRAIN = dict(steps=4000, lr=3e-3, flights_per_batch=32, points_per_flight=256, eval_every=200, patience=6,
             l2=1e-6)


def features(mach, cl, w):
    mach, cl, w = np.broadcast_arrays(np.asarray(mach, float), np.asarray(cl, float), np.asarray(w, float))
    return np.stack([(mach-6.)/2., (cl-.06)/.04, w], axis=-1)


# ---------------------------------------------------------------------------------------------- network
def init(rng, sizes=(3, HIDDEN, HIDDEN, 1)):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params += [rng.normal(0., 1./math.sqrt(a), (a, b)), np.zeros(b)]
    return params


def forward(params, X):
    acts = [X]
    h = X
    n = len(params)//2
    for k in range(n):
        h = h@params[2*k]+params[2*k+1]
        if k < n-1:
            h = np.tanh(h)
        acts.append(h)
    return h[:, 0], acts


def backward(params, acts, dout):
    grads = [None]*len(params)
    g = dout[:, None]
    n = len(params)//2
    for k in reversed(range(n)):
        grads[2*k] = acts[k].T@g
        grads[2*k+1] = g.sum(axis=0)
        if k > 0:
            g = (g@params[2*k].T)*(1.-acts[k]**2)
    return grads


def anchor_value(params):
    return float(forward(params, features(*ANCHOR)[None, :])[0][0])


def predict(members, X):
    """Every member is anchored to zero at ANCHOR: the within-flight demeaned loss leaves the
    network's global constant unidentified, and the flight-time scale recovery assumes the
    same zero-at-anchor convention as the polynomial basis (which has no intercept column)."""
    return np.stack([forward(p, X)[0]-anchor_value(p) for p in members])


# ---------------------------------------------------------------------------------------------- training
def within_r2(groups, y, pred):
    res = tot = 0.
    for g in np.unique(groups):
        s = groups == g
        yy = y[s]-y[s].mean()
        pp = pred[s]-pred[s].mean()
        res += ((yy-pp)**2).sum()
        tot += (yy**2).sum()
    return float(1.-res/tot)


def train_member(data, train_ids, val_ids, seed, cfg=TRAIN):
    """data: list of (X, y) per flight. Returns parameters with the best out-of-bag within-flight R2."""
    rng = np.random.default_rng(seed)
    params = init(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = .9, .999, 1e-8
    vX = np.concatenate([data[i][0] for i in val_ids])
    vy = np.concatenate([data[i][1] for i in val_ids])
    vg = np.concatenate([np.full(len(data[i][1]), i) for i in val_ids])
    best, best_params, bad, history = -np.inf, [p.copy() for p in params], 0, []
    for step in range(1, cfg['steps']+1):
        chosen = rng.choice(train_ids, min(cfg['flights_per_batch'], len(train_ids)), replace=False)
        Xs, ys = [], []
        for i in chosen:
            X, y = data[i]
            idx = rng.integers(0, len(y), cfg['points_per_flight'])
            Xs.append(X[idx])
            ys.append(y[idx]-y[idx].mean())
        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        out, acts = forward(params, X)
        k = cfg['points_per_flight']
        out_c = (out.reshape(len(chosen), k)-out.reshape(len(chosen), k).mean(axis=1, keepdims=True)).ravel()
        # Demeaning is a projection, so the gradient of the demeaned loss w.r.t. the raw output is the residual.
        r = out_c-y
        grads = backward(params, acts, 2.*r/len(r))
        for j, (p, g) in enumerate(zip(params, grads)):
            g = g+cfg['l2']*p
            m[j] = b1*m[j]+(1-b1)*g
            v[j] = b2*v[j]+(1-b2)*g*g
            p -= cfg['lr']*(m[j]/(1-b1**step))/(np.sqrt(v[j]/(1-b2**step))+eps)
        if step % cfg['eval_every'] == 0:
            score = within_r2(vg, vy, forward(params, vX)[0])
            history.append([step, score])
            if score > best+1e-5:
                best, best_params, bad = score, [p.copy() for p in params], 0
            else:
                bad += 1
                if bad >= cfg['patience']:
                    break
    return best_params, dict(best_oob_within_r2=float(best), history=history)


def _member_job(args):
    data, train_ids, val_ids, seed, cfg = args
    return train_member(data, train_ids, val_ids, seed, cfg)


def fit_ensemble(data, n_members, seed, cfg=TRAIN, pool=None):
    """Deduplicate sampled indices; if all flights were drawn, validation overlaps training."""
    rng = np.random.default_rng(seed)
    n = len(data)
    jobs = []
    for k in range(n_members):
        boot = rng.integers(0, n, n)
        oob = np.setdiff1d(np.arange(n), boot)
        if len(oob) == 0:
            oob = rng.choice(n, max(1, n//5), replace=False)
        jobs.append((data, np.unique(boot), oob, int(rng.integers(2**31)), cfg))
    results = list(pool.map(_member_job, jobs)) if pool is not None else [_member_job(j) for j in jobs]
    return [r[0] for r in results], [r[1] for r in results]


# ---------------------------------------------------------------------------------------------- tables
def axes():
    return [np.linspace(*GRID[k]) for k in ('mach', 'cl', 'w')]


def tabulate(members):
    am, ac, aw = axes()
    M, C, W = np.meshgrid(am, ac, aw, indexing='ij')
    P = predict(members, features(M.ravel(), C.ravel(), W.ravel()))
    shape = M.shape
    return P.mean(axis=0).reshape(shape), P.std(axis=0).reshape(shape)


class Table:
    """Trilinear interpolation on the fixed grid; inputs outside the grid are clamped to its edge."""

    def __init__(self, values):
        self.v = np.asarray(values, float)
        self.lo = [GRID[k][0] for k in ('mach', 'cl', 'w')]
        self.step = [(GRID[k][1]-GRID[k][0])/(GRID[k][2]-1) for k in ('mach', 'cl', 'w')]
        self.n = [GRID[k][2] for k in ('mach', 'cl', 'w')]
        if self.v.shape != tuple(self.n):
            raise ValueError('Table shape does not match the grid')
        self.flat = self.v.tolist()

    def _locate(self, x, a):
        u = (x-self.lo[a])/self.step[a]
        u = min(max(u, 0.), self.n[a]-1.)
        i = min(int(u), self.n[a]-2)
        return i, u-i

    def __call__(self, mach, cl, w):
        i, fi = self._locate(mach, 0)
        j, fj = self._locate(cl, 1)
        k, fk = self._locate(w, 2)
        t = self.flat
        c00 = t[i][j][k]*(1-fk)+t[i][j][k+1]*fk
        c01 = t[i][j+1][k]*(1-fk)+t[i][j+1][k+1]*fk
        c10 = t[i+1][j][k]*(1-fk)+t[i+1][j][k+1]*fk
        c11 = t[i+1][j+1][k]*(1-fk)+t[i+1][j+1][k+1]*fk
        return (c00*(1-fj)+c01*fj)*(1-fi)+(c10*(1-fj)+c11*fj)*fi


# ---------------------------------------------------------------------------------------------- model
def _targets(A, key):
    if key == 'h':
        return features(A[:, 1], A[:, 2], A[:, 3]), np.log(A[:, 5]/A[:, 7])
    return features(A[:, 1], A[:, 2], np.clip(A[:, 4], 0., 1.)), np.log(A[:, 5]/A[:, 6])


def fit_nn_model(flights, n_members=5, seed=20261207, holdout_frac=.25, fit_identity=None, cfg=TRAIN,
                 pool=None, log_clip=.7, scale_bounds=(.5, 2.)):
    """flights: list of (case_id, measurement array from drag_residual.measurements)."""
    from target_rl.plan_identity import content_hash
    if len(flights) < 8:
        raise ValueError('Too few model-fit flights')
    names = [c for c, _ in flights]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model-fit flight')
    scen = np.array([c.rsplit('_', 1)[0] for c in names])
    uniq = np.unique(scen)
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(uniq, int(round(len(uniq)*holdout_frac)), replace=False).tolist())
    out = dict(schema=SCHEMA, grid={k: list(v) for k, v in GRID.items()}, hidden=HIDDEN, members=n_members,
               training=dict(cfg), log_clip=log_clip, scale_bounds=list(scale_bounds), n_flights=len(flights),
               n_measurements=int(sum(len(m) for _, m in flights)), holdout_scenarios=sorted(hold),
               fit_identity=fit_identity, fit_cases=sorted(names), seed=seed)
    for key in ('h', 'g'):
        data = [_targets(m, key) for _, m in flights]
        tr = [i for i in range(len(data)) if scen[i] not in hold]
        te = [i for i in range(len(data)) if scen[i] in hold]
        # Scenario holdout: an ensemble trained without the held-out scenarios, for reporting only.
        hm, _ = fit_ensemble([data[i] for i in tr], n_members, seed+1, cfg, pool)
        hy = np.concatenate([data[i][1] for i in te])
        hg = np.concatenate([np.full(len(data[i][1]), i) for i in te])
        hp = predict(hm, np.concatenate([data[i][0] for i in te])).mean(axis=0)
        members, diags = fit_ensemble(data, n_members, seed+2, cfg, pool)
        mean, std = tabulate(members)
        table = Table(mean)
        X = np.concatenate([d[0] for d in data])
        y = np.concatenate([d[1] for d in data])
        groups = np.concatenate([np.full(len(d[1]), i) for i, d in enumerate(data)])
        exact = predict(members, X).mean(axis=0)
        sub = np.random.default_rng(seed+3).choice(len(y), min(20000, len(y)), replace=False)
        raw = np.column_stack([X[sub, 0]*2.+6., X[sub, 1]*.04+.06, X[sub, 2]])
        tab = np.array([table(*r) for r in raw])
        icpt = np.array([np.mean(y[groups == g]-exact[groups == g]) for g in np.unique(groups)])
        out[key] = dict(table=mean.tolist(), spread=std.tolist(),
                        weights=[[p.tolist() for p in mp] for mp in members],
                        member_diagnostics=diags,
                        all_within_r2=within_r2(groups, y, exact),
                        holdout_within_r2=within_r2(hg, hy, hp),
                        table_max_abs_error=float(np.max(np.abs(tab-exact[sub]))),
                        mean_spread=float(std.mean()),
                        intercept_mean=float(icpt.mean()), intercept_sd=float(icpt.std()))
    out['prior_log_scale'] = out['g']['intercept_mean']
    out['sha256'] = content_hash(out)
    return out


def verify_nn_model(model):
    from target_rl.plan_identity import content_hash
    if model.get('schema') != SCHEMA or model.get('sha256') != content_hash({k: v for k, v in model.items()
                                                                           if k != 'sha256'}):
        raise ValueError('Learned drag model identity mismatch')
    if model['grid'] != {k: list(v) for k, v in GRID.items()}:
        raise ValueError('Learned drag model grid mismatch')
    for key in ('h', 'g'):
        t = np.asarray(model[key]['table'], float)
        if t.shape != tuple(GRID[k][2] for k in ('mach', 'cl', 'w')) or not np.isfinite(t).all():
            raise ValueError('Malformed learned drag table')
    return model

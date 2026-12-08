"""Neural-network ensemble drag residual: gradients, tabulation, fitting and dispatch."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl.plan_identity import content_hash
from target_rl.v4r import drag_nn as N
from target_rl.v4r import drag_residual as D

FAST_CFG = dict(steps=600, lr=3e-3, flights_per_batch=8, points_per_flight=64, eval_every=100, patience=3,
                l2=1e-6)


def synthetic_flights(n=16, seed=5):
    """Measurement arrays in drag_residual.measurements layout with a smooth nonlinear shape."""
    rng = np.random.default_rng(seed)
    flights = []
    for i in range(n):
        k = rng.uniform(-.2, .3)
        m = np.linspace(7.8, 4., 300)
        cl = .06+.03*np.sin(np.linspace(0, 6, 300))
        w = rng.choice([0., .2, .4, .6, .8, 1.], 300)
        weff = np.clip(w+rng.normal(0, .02, 300), 0, 1)
        shape = .2*np.sin(1.2*(m-6.)/2.)-.35*w+.1*((cl-.06)/.04)*(w-.5)
        fast = 0.02+0.01*w
        lib = fast*np.exp(rng.normal(0, .01, 300))
        ratio_fast = np.exp(k+shape+rng.normal(0, .005, 300))*fast
        flights.append((f'ld_{2000+i//2}_{"FM"[i % 2]}',
                        np.column_stack([np.arange(300)*.5, m, cl, w, weff, ratio_fast, lib, fast,
                                         np.full(300, 1.)])))
    return flights, shape


@pytest.fixture(scope='module')
def fitted():
    flights, _ = synthetic_flights()
    return N.fit_nn_model(flights, n_members=2, seed=7, cfg=FAST_CFG)


def test_backward_matches_finite_differences():
    rng = np.random.default_rng(0)
    params = N.init(rng, (3, 6, 6, 1))
    X = rng.normal(0, 1, (25, 3))
    dout = rng.normal(0, 1, 25)
    _, acts = N.forward(params, X)
    grads = N.backward(params, acts, dout)
    eps = 1e-6
    for k, (p, g) in enumerate(zip(params, grads)):
        assert g.shape == p.shape
        if p.ndim > 1:
            coords = [rng.integers(0, s, 3) for s in p.shape]
            indices = [tuple(int(v) for v in ij) for ij in zip(*coords)]
        else:
            indices = [(0,)]
        for idx in indices:
            orig = p[idx]
            p[idx] = orig+eps
            up = (N.forward(params, X)[0]*dout).sum()
            p[idx] = orig-eps
            dn = (N.forward(params, X)[0]*dout).sum()
            p[idx] = orig
            assert g[idx] == pytest.approx((up-dn)/(2*eps), rel=1e-4, abs=1e-6)


def test_table_is_exact_for_trilinear_values():
    am, ac, aw = N.axes()
    M, C, W = np.meshgrid(am, ac, aw, indexing='ij')
    x, y, z = (M-M.min())/(M.max()-M.min()), (C-C.min())/(C.max()-C.min()), (W-W.min())/(W.max()-W.min())
    values = .3+1.1*x-.7*y+.4*z+.9*x*y-.5*x*z+.2*y*z+.6*x*y*z
    table = N.Table(values)
    rng = np.random.default_rng(1)
    for m, c, w in zip(rng.uniform(3.5, 8.25, 40), rng.uniform(-.02, .14, 40), rng.uniform(0, 1, 40)):
        u, v, q = (m-3.5)/(8.25-3.5), (c+.02)/.16, w
        want = .3+1.1*u-.7*v+.4*q+.9*u*v-.5*u*q+.2*v*q+.6*u*v*q
        assert table(m, c, w) == pytest.approx(want, abs=1e-9)
    for i in (0, 12, 38):
        assert table(am[i], ac[5], aw[3]) == pytest.approx(values[i, 5, 3], abs=1e-12)


def test_table_clamps_outside_the_grid():
    table = N.Table(np.arange(np.prod([39, 33, 11]), dtype=float).reshape(39, 33, 11))
    assert table(2., .5, .5) == table(3.5, .5, .5)
    assert table(9., .5, .5) == table(8.25, .5, .5)
    assert table(6., -.1, .5) == table(6., -.02, .5)
    assert table(6., .06, 2.) == table(6., .06, 1.)


def test_fit_nn_model_learns_the_shape(fitted):
    for key in ('h', 'g'):
        part = fitted[key]
        assert part['all_within_r2'] > .5
        assert part['holdout_within_r2'] > .3
        assert part['table_max_abs_error'] < .05
        assert part['mean_spread'] >= 0.
        assert len(part['weights']) == 2
    assert fitted['schema'] == N.SCHEMA
    assert fitted['sha256'] == content_hash({k: v for k, v in fitted.items() if k != 'sha256'})


def test_prediction_is_anchored_to_zero(fitted):
    # The global constant is unidentified by the demeaned loss; the model must be exactly
    # zero at the polynomial basis's anchor so the flight-time scale recovery is unbiased.
    am, ac, aw = N.axes()
    i, j, k = list(am).index(6.), list(np.round(ac, 9)).index(.06), 0
    for key in ('h', 'g'):
        assert fitted[key]['table'][i][j][k] == pytest.approx(0., abs=1e-9)
        assert N.Table(fitted[key]['table'])(*N.ANCHOR) == pytest.approx(0., abs=1e-9)


def test_verify_nn_model_rejects_tampering(fitted):
    assert D.verify_model(copy.deepcopy(fitted))['schema'] == N.SCHEMA
    bad = copy.deepcopy(fitted)
    bad['h']['table'][0][0][0] += 1e-3
    with pytest.raises(ValueError):
        D.verify_model(bad)


def test_learned_drag_reads_the_nn_tables(fitted):
    ld = D.LearnedDrag(copy.deepcopy(fitted))
    th, tg = N.Table(fitted['h']['table']), N.Table(fitted['g']['table'])
    for m, c, w in [(5., .05, .3), (7.2, .09, 1.), (3.6, -.01, 0.)]:
        assert ld.h(m, c, w) == pytest.approx(th(m, c, w), abs=1e-12)
        assert ld.g(m, c, w) == pytest.approx(tg(m, c, min(max(w, 0.), 1.)), abs=1e-12)


def test_learned_drag_clips_nn_output(fitted):
    model = copy.deepcopy(fitted)
    shape = tuple(v[2] for v in N.GRID.values())
    model['h']['table'] = (np.ones(shape)*5.).tolist()
    model['sha256'] = content_hash({k: v for k, v in model.items() if k != 'sha256'})
    ld = D.LearnedDrag(model)
    assert ld.h(6., .06, .5) == pytest.approx(model['log_clip'])
    assert ld.g(6., .06, .5) <= model['log_clip']

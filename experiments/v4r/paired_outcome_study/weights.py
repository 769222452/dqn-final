"""One offline factor: preserve total weight per case, balance its observed classes."""
from __future__ import annotations

import numpy as np


def case_weights(cases, changed):
    """Use only IDs and label classes in the fit fold, pooled across visits."""
    cases, changed = np.asarray(cases), np.asarray(changed)
    if (cases.ndim != 1 or not cases.size or cases.dtype.kind not in "US" or
            np.any(cases == "") or changed.shape != cases.shape or changed.dtype.kind != "b"):
        raise ValueError("Expected aligned nonempty fit IDs and boolean change flags")
    names, inverse = np.unique(cases, return_inverse=True)
    inverse = inverse.ravel()
    group = inverse * 2 + changed.astype(int)
    counts = np.bincount(group, minlength=len(names) * 2).reshape(-1, 2)
    totals = counts.sum(axis=1)
    types = (counts > 0).sum(axis=1)
    weights = totals[inverse] / (types[inverse] * counts.ravel()[group])
    if not np.allclose(np.bincount(inverse, weights), totals, rtol=1e-12, atol=1e-10):
        raise ValueError("Case mass changed")
    return weights


def fit_balanced(X, Y, vX, vY, hidden, seed, cfg, weights):
    """Offline twin of policy_control._train_head. Only the fit residual is weighted.

    Uniform draws and a fixed batch denominator are important. Normalizing within
    a mini-batch would change the estimator. Validation stays unweighted.
    """
    from target_rl.v4r.policy_control import init, forward, backward

    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (len(X),) or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isclose(weights.sum(), len(X))):
        raise ValueError("Invalid fitting mass")
    for x, y in ((X, Y), (vX, vY)):
        if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Invalid regression panel")
    rng = np.random.default_rng(seed)
    sizes = (X.shape[1], hidden, hidden, Y.shape[1])
    params = init(rng, sizes)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = .9, .999, 1e-8
    best, best_params, bad, history = np.inf, None, 0, []
    for step in range(1, cfg["steps"] + 1):
        idx = rng.integers(0, len(X), min(cfg["batch"], len(X)))
        z, acts = forward(params, X[idx])
        s = 1. / (1. + np.exp(-z))
        r = (s - Y[idx]) * weights[idx, None]
        grads = backward(params, acts, 2. * r * s * (1. - s) / r.size)
        for j, (p, g) in enumerate(zip(params, grads)):
            g = g + cfg["l2"] * p
            m[j] = b1 * m[j] + (1 - b1) * g
            v[j] = b2 * v[j] + (1 - b2) * g * g
            p -= cfg["lr"] * (m[j] / (1 - b1 ** step)) / (np.sqrt(v[j] / (1 - b2 ** step)) + eps)
        if step % cfg["eval_every"] == 0:
            vz = forward(params, vX)[0]
            score = float(np.mean((1. / (1. + np.exp(-vz)) - vY) ** 2))
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation loss")
            history.append([step, score])
            if score < best - 1e-7:
                best, best_params, bad = score, [p.copy() for p in params], 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_params is None:
        raise ValueError("Missing validation checkpoint")
    return best_params, history

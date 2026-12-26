"""Frozen, one-intervention return estimators; no dependency on the student.

Callers bind a single frozen collector, the verified fit split and real paired
suffixes. No held-out outcomes or future plant variables are inputs to score().
Risk is an empirical diagnostic for loss of a previous hit, not a certificate.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import math
from numbers import Integral, Real

import numpy as np


SPEC = dict(
    schema="frozen17/advantage/1", methods=["network", "ridge", "direction"],
    scale=[.06, .2], heads=["initial", "correction"], tolerance=1.e-12,
    features="(dq,dw,abs(dq),abs(dw),dq*dw) x (1,normalized observation)",
    weight="equal total per scene, split across measured interventions",
    ridge=1., width=12, members=5, epochs=120, adam_lr=.01, l2=.1,
    risk="shared loss logistic ridge with intercept; constant if one class",
    risk_l2=1., risk_steps=100, clip_z=3., min_sd=1.e-8,
)


def _vector(a, length):
    v = np.asarray(a)
    if v.shape != (length,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("invalid numeric vector")
    return v.astype(float)


def _encode(obs, delta):
    """Use only the realized six-dimensional step, never pre-clip intentions."""
    x, d = _vector(obs, 30), _vector(delta, 6)
    if not 0 <= x[3] < 1:
        raise ValueError("invalid normalized decision clock")
    head = "initial" if x[3] == 0. else "correction"
    d[np.abs(d) <= SPEC["tolerance"]] = 0.
    phase = np.unique(np.flatnonzero(d) % 3)
    if len(phase) != 1:
        raise ValueError("expected one nonzero single-phase step")
    raw = d[[phase[0], phase[0]+3]]
    if np.any(abs(raw) > np.asarray(SPEC["scale"]) + SPEC["tolerance"]):
        raise ValueError("step outside candidate family")
    q, w = raw / SPEC["scale"]
    key = str(int(np.sign(q))) + "," + str(int(np.sign(w)))
    return head, key, x, np.array([q, w, abs(q), abs(w), q*w])


def _features(obs, action, stats):
    sd = np.asarray(stats["sd"])
    keep = sd > SPEC["min_sd"]
    z = (obs[:, keep] - np.asarray(stats["mu"])[keep]) / sd[keep]
    z = np.clip(z, -SPEC["clip_z"], SPEC["clip_z"]) / math.sqrt(max(1, z.shape[1]))
    states = np.column_stack((np.ones(len(obs)), z))
    return (action[:, :, None]*states[:, None, :]).reshape(len(obs), -1)


def _mlp(X, y, weight, seed):
    """One-hidden-layer tanh ensemble. No bias, so a null change maps to zero."""
    width = SPEC["width"]
    rng = np.random.default_rng(seed)
    A = rng.normal(0., math.sqrt(2/(X.shape[1]+width)), (X.shape[1], width))
    b = rng.normal(0., 1/math.sqrt(width), width)
    params = [A, b]
    first, second = [[np.zeros_like(v) for v in params] for _ in range(2)]
    for step in range(1, SPEC["epochs"]+1):
        h = np.tanh(X @ A)
        error = weight * (h @ b - y)
        grad = [X.T @ (error[:, None]*(1-h*h)*b), h.T @ error]
        for v, g, m, s in zip(params, grad, first, second):
            g += SPEC["l2"] * v
            m *= .9
            m += .1*g
            s *= .999
            s += .001*g*g
            v -= SPEC["adam_lr"]*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1.e-8)
    return dict(seed=seed, hidden=A.tolist(), output=b.tolist())


def _logistic(X, losses, weight):
    if np.all(losses == losses[0]):
        return dict(constant=float(losses[0]))
    # A fixed bound on the Hessian gives a deterministic full-batch step.
    Z = np.column_stack((np.ones(len(X)), X))
    reg = SPEC["risk_l2"]
    rate = 1. / (.25*np.sum(weight[:, None]*Z**2)+reg)
    logits = np.zeros(Z.shape[1])
    logits[0] = np.log(weight[losses].sum()/weight[~losses].sum())
    for _ in range(SPEC["risk_steps"]):
        p = 1./(1.+np.exp(-np.clip(Z @ logits, -40., 40.)))
        gradient = Z.T @ (weight*(p-losses))
        gradient[1:] += reg*logits[1:]
        logits -= rate*gradient
    return dict(weights=logits.tolist())


def _fit_head(rows, counts, seeds):
    groups = defaultdict(lambda: defaultdict(list))
    for scene, key, _, _, adv, _ in rows:
        groups[key][scene].append(adv)
    direction = {}
    for key, scenes in sorted(groups.items()):
        direction[key] = dict(support=len(scenes), mean=float(np.mean(
            [np.mean(v) for v in scenes.values()])))
    scenes, _, obs, action, y, losses = zip(*rows)
    y, losses, obs = np.asarray(y), np.asarray(losses), np.asarray(obs)
    weight = np.array([1./counts[k] for k in scenes])
    mu = np.average(obs, axis=0, weights=weight)
    sd = np.sqrt(np.average((obs-mu)**2, axis=0, weights=weight))
    stats = dict(mu=mu.tolist(), sd=sd.tolist())
    X = _features(obs, np.asarray(action), stats)
    Y = np.sqrt(weight)*y
    M = np.sqrt(weight)[:, None]*X
    beta = M.T @ np.linalg.solve(M@M.T+SPEC["ridge"]*np.eye(len(M)), Y)
    risk = _logistic(X, losses, weight)
    return dict(n_rows=len(rows), n_scenes=len(set(scenes)), n_losses=int(losses.sum()),
                risk_identifiable="constant" not in risk, risk=risk, stats=stats,
                direction=direction, ridge=beta.tolist(),
                network=[_mlp(X, y, weight, s) for s in seeds])


def fit(rows, seed=17):
    """Fit once, returning portable weights without storing training IDs."""
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("invalid learner seed")
    by_head, counts, seen = defaultdict(list), Counter(), set()
    n_losses = 0
    for row in rows:
        if set(row) != {"scene", "obs", "delta", "adv", "loss"}:
            raise ValueError("unexpected row fields")
        scene, adv, loss = row["scene"], row["adv"], row["loss"]
        if (not isinstance(scene, Integral) or isinstance(scene, bool)
                or not isinstance(adv, Real) or isinstance(adv, bool)
                or not math.isfinite(adv) or not isinstance(loss, (bool, np.bool_))):
            raise ValueError("invalid paired training label")
        head, key, x, a = _encode(row["obs"], row["delta"])
        identity = (scene, tuple(x), tuple(a))
        if identity in seen:
            raise ValueError("duplicate measured action at a scene observation")
        seen.add(identity)
        by_head[head].append((scene, key, x, a, float(adv), bool(loss)))
        counts[scene] += 1
        n_losses += int(loss)
    if not seen:
        raise ValueError("no training evidence")
    heads = {}
    for i, head in enumerate(SPEC["heads"]):
        if by_head[head]:
            seeds = [int(seed)+i*SPEC["members"]+j for j in range(SPEC["members"])]
            heads[head] = _fit_head(by_head[head], counts, seeds)
    return dict(schema=SPEC["schema"], spec=deepcopy(SPEC), seed=int(seed), heads=heads,
                n_rows=len(seen), n_scenes=len(counts), n_losses=n_losses)


def score(model, method, obs, delta):
    """std is network disagreement only, never a confidence bound.

    Unseen directions MUST abstain. A one-class loss model returns the observed
    constant (including 0 if no losses); see risk_identifiable before interpreting.
    """
    if (model["schema"] != SPEC["schema"] or model["spec"] != SPEC
            or method not in SPEC["methods"]):
        raise ValueError("wrong estimator identity or method")
    head, key, x, a = _encode(obs, delta)
    h = model["heads"].get(head)
    if h is None or key not in h["direction"]:
        return dict(mean=0., std=0., risk=1., support=0)
    group = h["direction"][key]
    X = _features(x[None, :], a[None, :], h["stats"])[0]
    rx = h["risk"]
    if "constant" in rx:
        risk = rx["constant"]
    else:
        logit = np.r_[1., X] @ rx["weights"]
        risk = float(1./(1.+np.exp(-np.clip(logit, -40., 40.))))
    std = 0.
    if method == "direction":
        mean = group["mean"]
    elif method == "ridge":
        mean = float(X @ h["ridge"])
    else:
        preds = [np.tanh(X @ m["hidden"]) @ m["output"] for m in h["network"]]
        mean, std = float(np.mean(preds)), float(np.std(preds))
    if not np.isfinite([mean, std, risk]).all() or not 0 <= risk <= 1:
        raise ValueError("invalid model score")
    return dict(mean=mean, std=std, risk=risk, support=group["support"])

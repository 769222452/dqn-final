"""One-step, measured return advantages under a frozen continuation.

Each state contributes four alternate returns paired with its own baseline.
The model may decline the switch. Evaluation here selects an observed branch
once per snapshot, never the sum of advantages as a closed-loop result.
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter, defaultdict

import numpy as np

from .observables import FEATURE_NAMES, STATE_NAMES
from .records import digest, require


METHODS = ("mean", "ridge", "ensemble")
SCHEMA = "v4r-paired-advantage/1"
LEVELS = np.array([-.005, -.0025, 0., .0025, .005])
FAILURES = {
    "CERTIFICATION_REJECTED", "EXECUTION_REJECTED",
    "PHYSICAL_CONSTRAINT_VIOLATION", "AERODYNAMIC_MODEL_DOMAIN_EXIT",
}
WIDTH = 24
RIDGE = 1.0
EPS = 1.e-9
# Repeating one-hot indicators make the candidate and parent indices categorical.
N_INPUTS = len(FEATURE_NAMES) - 1 + 10
RULES = dict(features=FEATURE_NAMES, levels=LEVELS.tolist(), width=WIDTH,
             input="features_except_index + base_onehot + candidate_onehot",
             std_floor=EPS, ridge=RIDGE, mlp_alpha=1., max_iter=150, n_models=5,
             activation="tanh", solver="lbfgs", score="mean_minus_population_sd",
             tie="hold_at_threshold_else_lowest_alternative_level",
             target="executed_G_minus_same_state_hold_G", threshold_unit="G",
             no_observed_alternatives="exclude_level", bootstrap_replicates=5000)


def _sha(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _seed(v):
    require(type(v) is int and 0 <= v <= 2**32 - 5, "invalid seed")
    return list(range(v, v + 5))


def _matrix(x, shape):
    a = np.asarray(x)
    require(a.dtype.kind in "fiu" and a.shape == shape and np.isfinite(a).all(),
            f"expected finite numeric array {shape}")
    return a.astype(float, copy=False)


def _inputs(panels):
    """Transform only the frozen pre-decision information. Slot 0 is the anchor."""
    require(len(panels) > 0, "empty feature panel")
    x = _matrix(panels, (len(panels), 5, len(FEATURE_NAMES)))
    require(np.all(x[:, :, :len(STATE_NAMES)] == x[:, :1, :len(STATE_NAMES)]),
            "inconsistent state within action set")
    idx = x[:, :, -1]
    require(np.all(np.sort(idx, axis=1) == np.arange(5)) and
            np.all(np.diff(idx[:, 1:], axis=1) > 0), "bad level order")
    levels = idx.astype(int)
    require(np.all(x[:, :, FEATURE_NAMES.index("delta_cl")] == LEVELS[levels]) and
            np.all(x[:, :, FEATURE_NAMES.index("base_delta_cl")] == LEVELS[levels[:, :1]]),
            "unbound CL action")
    code = np.eye(5)[levels]
    prior = np.repeat(code[:, :1], 4, axis=1)
    feats = np.concatenate((x[:, 1:, :-1], prior, code[:, 1:]), axis=2)
    return feats.reshape(-1, N_INPUTS), levels[:, 1:].reshape(-1)


def _data(rows, identity, split):
    require(_sha(identity), "experiment identity must be SHA-256")
    groups = defaultdict(dict)
    receipts, scene_of = set(), {}
    fields = ("split", "scenario_id", "case_id", "t", "action", "level_index",
              "features", "G", "hit", "failure_category", "record_sha256", "identity")
    for r in rows:
        require(isinstance(r, dict) and all(k in r for k in fields), "incomplete label")
        require(r["identity"] == identity and r["split"] == split, "wrong identity or split")
        sid, cid, step = r["scenario_id"], r["case_id"], r["t"]
        require(all(isinstance(k, str) and k.strip() == k and k for k in (cid, sid))
                and scene_of.setdefault(cid, sid) == sid, "case has invalid scene identity")
        require(type(step) is int and 0 <= step < 1200 and step % 12 == 0, "invalid time")
        sig, slot, level = r["record_sha256"], r["action"], r["level_index"]
        require(_sha(sig) and sig not in receipts, "missing or duplicate record hash")
        receipts.add(sig)
        block = groups[sid, cid, step]
        require(all(type(k) is int and 0 <= k < 5 for k in (slot, level))
                and slot not in block, "invalid or duplicate action")
        f = r["features"]
        require(isinstance(f, list) and len(f) == len(FEATURE_NAMES) and all(map(_number, f))
                and f[-1] == level and f[FEATURE_NAMES.index("t_s")] == step, "unbound feature row")
        g, hit, cat = r["G"], r["hit"], r["failure_category"]
        require(type(hit) is bool and _number(g) and isinstance(cat, str) and
                ((hit and cat == "COMPLETED_HIT" and g == 1.)
                 or (not hit and cat == "COMPLETED_MISS" and -3. <= g <= 0.)
                 or (not hit and cat in FAILURES and g == -4.)), "invalid outcome or reward")
        block[slot] = {k: r[k] for k in fields}
    require(groups and all(len(group) == 5 for group in groups.values()),
            "need all five measured actions for each snapshot")
    blocks = [[group[i] for i in range(5)] for _, group in sorted(groups.items())]
    features = [[r["features"] for r in block] for block in blocks]
    x, levels = _inputs(features)
    reward = np.array([[r["G"] for r in block] for block in blocks], float)
    y = (reward[:, 1:] - reward[:, :1]).reshape(-1)
    return blocks, x, levels, y


def _manifest(blocks):
    return dict(n_states=len(blocks), n_rows=5 * len(blocks),
                case_ids=sorted({g[0]["case_id"] for g in blocks}),
                scenario_ids=sorted({g[0]["scenario_id"] for g in blocks}),
                receipts=sorted(r["record_sha256"] for g in blocks for r in g),
                labels_sha256=digest(blocks),
                failure_categories=dict(Counter(r["failure_category"] for g in blocks for r in g)))


def _normalize(x, center, scale):
    # A coordinate constant on the fit fold conveys no learnable information.
    out = np.zeros_like(x)
    np.divide(x - center, scale, out=out, where=scale >= EPS)
    require(np.isfinite(out).all(), "invalid normalized features")
    return out


def _net(x, weights):
    w, bias, out, offset = weights
    return np.tanh(x @ w + bias) @ out + offset


def _train_net(x, y, seed):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    if np.ptp(y) == 0:
        # Exact empirical constant prevents numerical switches on all-zero labels.
        weights = [np.zeros((N_INPUTS, WIDTH)), np.zeros(WIDTH), np.zeros(WIDTH), y[0]]
        status, steps, loss = "CONSTANT_LABEL", 0, 0.
    else:
        reg = MLPRegressor(hidden_layer_sizes=(WIDTH,), activation=RULES["activation"],
                           solver=RULES["solver"], max_iter=RULES["max_iter"],
                           alpha=RULES["mlp_alpha"], random_state=seed)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            reg.fit(x, y)
        for w in captured:
            if not issubclass(w.category, ConvergenceWarning):
                raise ValueError(f"fit warning: {w.message}")
        status = "SOLVER_WARNING" if captured else "FINISHED"
        steps, loss = int(reg.n_iter_), float(reg.loss_)
        weights = [reg.coefs_[0], reg.intercepts_[0], reg.coefs_[1][:, 0], reg.intercepts_[1][0]]
        require(np.allclose(_net(x, weights), reg.predict(x), rtol=1e-11, atol=1e-11),
                "export changes fitted predictions")
    return dict(seed=seed, steps=steps, status=status, loss=loss,
                weights=[w.tolist() for w in weights])


def fit(rows, identity, seed=17, threshold=0.0):
    """Fit three alternatives using only complete fit-fold decisions."""
    import sklearn
    from threadpoolctl import threadpool_limits

    seeds = _seed(seed)
    require(_number(threshold) and threshold >= 0, "invalid threshold")
    blocks, raw, levels, y = _data(rows, identity, "fit")
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    x = _normalize(raw, center, scale)
    support = np.bincount(levels, minlength=5)
    mean = np.zeros(5)
    ridge = np.zeros((5, N_INPUTS + 1))
    with threadpool_limits(limits=1, user_api="blas"):
        # Independent offsets and slopes by absolute CL level, intercept not penalized.
        for level in np.flatnonzero(support):
            a, z = x[levels == level], y[levels == level]
            mean[level] = z.mean()
            cx = a.mean(axis=0)
            a = a - cx
            beta = np.linalg.solve(a.T @ a + RIDGE * np.eye(N_INPUTS), a.T @ (z - z.mean()))
            ridge[level, :-1] = beta
            ridge[level, -1] = z.mean() - cx @ beta
        members = [_train_net(x, y, s) for s in seeds]
    bundle = dict(schema=SCHEMA, identity=identity, contract=dict(RULES, features=list(FEATURE_NAMES)),
                  seed=seed, threshold=float(threshold), numpy=np.__version__, sklearn=sklearn.__version__,
                  fit=_manifest(blocks), center=center.tolist(), scale=scale.tolist(),
                  support=support.tolist(), mean=mean.tolist(), ridge=ridge.tolist(),
                  ensemble=members, signs=dict(positive=int(sum(y > 0)), negative=int(sum(y < 0)),
                                              zero=int(sum(y == 0))))
    bundle["sha256"] = digest(bundle)
    return verify(bundle, identity)


def verify(bundle, identity):
    """Verify JSON integrity, experiment binding, training roles and dimensions."""
    require(_sha(identity) and isinstance(bundle, dict) and bundle.get("schema") == SCHEMA
            and bundle.get("identity") == identity and bundle.get("contract") == RULES,
            "incompatible frozen selector")
    require(bundle.get("sha256") == digest({k: v for k, v in bundle.items() if k != "sha256"}),
            "altered selector")
    try:
        meta = bundle["fit"]
        n = meta["n_states"]
        require(type(n) is int and n > 0 and meta["n_rows"] == 5 * n
                and _sha(meta["labels_sha256"]), "fit provenance")
        for key in ("case_ids", "scenario_ids", "receipts"):
            ids = meta[key]
            require(ids and all(isinstance(x, str) and x for x in ids)
                    and ids == sorted(set(ids)), "invalid group membership")
        require(len(meta["receipts"]) == 5 * n and all(map(_sha, meta["receipts"]))
                and len(meta["scenario_ids"]) <= len(meta["case_ids"]) <= n, "invalid ledger")
        require(_number(bundle["threshold"]) and bundle["threshold"] >= 0, "invalid gate")
        support = _matrix(bundle["support"], (5,))
        require(np.all(support == support.astype(int)) and np.all((support >= 0) & (support <= n))
                and support.sum() == 4 * n, "invalid support")
        _matrix(bundle["mean"], (5,))
        _matrix(bundle["ridge"], (5, N_INPUTS+1))
        _matrix(bundle["center"], (N_INPUTS,))
        require(np.all(_matrix(bundle["scale"], (N_INPUTS,)) >= 0.), "invalid scale")
        for seed, net in zip(_seed(bundle["seed"]), bundle["ensemble"], strict=True):
            require(seed == net["seed"] and _number(net["loss"])
                    and net["status"] in {"CONSTANT_LABEL", "SOLVER_WARNING", "FINISHED"},
                    "invalid ensemble")
            for w, shape in zip(net["weights"], ((N_INPUTS, WIDTH), (WIDTH,), (WIDTH,), ()), strict=True):
                _matrix(w, shape)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed frozen selector") from exc
    return bundle

class Frozen:
    """Verify once at policy load. No scikit-learn or historical labels needed to predict."""
    def __init__(self, bundle, identity):
        verify(bundle, identity)
        self.threshold = bundle["threshold"]
        self.center = np.array(bundle["center"])
        self.scale = np.array(bundle["scale"])
        self.support = np.array(bundle["support"])
        self.mean = np.array(bundle["mean"])
        self.ridge = np.array(bundle["ridge"])
        self.members = [[np.array(w) for w in m["weights"]] for m in bundle["ensemble"]]

    def _scores(self, method, raw, levels):
        require(method in METHODS, "unknown selection method")
        x = _normalize(raw, self.center, self.scale)
        if method == "mean":
            score = self.mean[levels]
        elif method == "ridge":
            r = self.ridge[levels]
            score = (r[:, :-1] * x).sum(axis=1) + r[:, -1]
        else:
            predictions = np.stack([_net(x, params) for params in self.members])
            score = predictions.mean(axis=0) - predictions.std(axis=0)
        require(np.isfinite(score).all(), "non-finite model score")
        # No measured alternatives for a CL level means it may only be retained.
        values = np.where(self.support[levels] > 0, score, -np.inf).reshape(-1, 4)
        return np.column_stack((np.zeros(len(values)), values))

    def _choices(self, method, raw, levels):
        scores = self._scores(method, raw, levels)
        return np.where(scores.max(axis=1) > self.threshold, scores.argmax(axis=1), 0)

    def select_batch(self, method, panels):
        return self._choices(method, *_inputs(panels)).tolist()

    def select(self, method, features):
        return self.select_batch(method, [features])[0]


def frozen(bundle, identity):
    return Frozen(bundle, identity)


def select_batch(bundle, method, panels):
    return frozen(bundle, bundle["identity"]).select_batch(method, panels)


def select(bundle, method, features):
    return select_batch(bundle, method, [features])[0]


def _ci(by_scene, seed):
    """Paired scenario resampling with all associated states retained."""
    groups = np.asarray(by_scene, float)
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, RULES["bootstrap_replicates"], 100):
        size = min(100, RULES["bootstrap_replicates"] - start)
        draws = rng.integers(len(groups), size=(size, len(groups)))
        totals = groups[draws].sum(axis=1)
        samples.extend(totals[:, 1:] / totals[:, :1])
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return dict(avg_advantage=[float(lo[0]), float(hi[0])],
                delta_hit_rate=[float(lo[1]), float(hi[1])])


def _report(blocks, actions, seed):
    scenes = defaultdict(list)
    base_counts, chosen_counts = Counter(), Counter()
    for group, act in zip(blocks, actions, strict=True):
        base, chosen = group[0], group[int(act)]
        base_counts[base["failure_category"]] += 1
        chosen_counts[chosen["failure_category"]] += 1
        scenes[base["scenario_id"]].append(dict(
            case_id=base["case_id"], t=base["t"], action=int(act),
            level_index=chosen["level_index"], base_level_index=base["level_index"],
            baseline_G=base["G"], selected_G=chosen["G"], advantage=chosen["G"] - base["G"],
            delta_hit=int(chosen["hit"]) - int(base["hit"]),
            regret=max(r["G"] for r in group) - chosen["G"],
            baseline_category=base["failure_category"], category=chosen["failure_category"],
            record_sha256=chosen["record_sha256"], baseline_sha256=base["record_sha256"]))
    stats = []
    for sid, choices in scenes.items():
        n = len(choices)
        net = sum(c["delta_hit"] for c in choices)
        gain = sum(c["advantage"] for c in choices)
        stats.append(dict(scenario_id=sid, n_states=n, avg_advantage=gain/n,
                          net_hits=net, delta_hit_rate=net/n, choices=choices))
    rows = [c for group in scenes.values() for c in group]
    n = len(rows)
    gains = sum(c["delta_hit"] == 1 for c in rows)
    losses = sum(c["delta_hit"] == -1 for c in rows)
    value = sum(c["advantage"] for c in rows)
    best = value + sum(c["regret"] for c in rows)
    return dict(n_states=n, n_scenarios=len(stats), scenarios=stats,
                avg_advantage=value/n, mean_selected_G=sum(c["selected_G"] for c in rows)/n,
                mean_baseline_G=sum(c["baseline_G"] for c in rows)/n,
                mean_regret=sum(c["regret"] for c in rows)/n,
                recovered_fraction=value/best if best > 1e-12 else None,
                positive=sum(c["advantage"] > 0 for c in rows),
                negative=sum(c["advantage"] < 0 for c in rows),
                zero=sum(c["advantage"] == 0 for c in rows),
                switches=int(sum(actions != 0)), gains=gains, losses=losses, net_hits=gains-losses,
                hit_rate=chosen_counts["COMPLETED_HIT"]/n, delta_hit_rate=(gains-losses)/n,
                baseline_hit_rate=base_counts["COMPLETED_HIT"]/n,
                baseline_counts=dict(base_counts), selected_counts=dict(chosen_counts),
                ci95=_ci([[s["n_states"], s["avg_advantage"]*s["n_states"], s["net_hits"]]
                          for s in stats], seed))


def _contrast(blocks, left, right, seed):
    """Compare two policies on identical states before resampling whole scenes."""
    scenes = defaultdict(list)
    for group, a, b in zip(blocks, left, right, strict=True):
        lhs, rhs = group[int(a)], group[int(b)]
        scenes[lhs["scenario_id"]].append((lhs["G"] - rhs["G"],
                                           int(lhs["hit"]) - int(rhs["hit"])))
    paired = []
    for sid, values in scenes.items():
        n = len(values)
        gains = sum(h == 1 for _, h in values)
        losses = sum(h == -1 for _, h in values)
        paired.append(dict(scenario_id=sid, n_states=n, gains=gains, losses=losses,
                           avg_advantage=sum(g for g, _ in values)/n,
                           net_hits=gains-losses, delta_hit_rate=(gains-losses)/n))
    n = len(blocks)
    gains = sum(s["gains"] for s in paired)
    losses = sum(s["losses"] for s in paired)
    return dict(n_states=n, n_scenarios=len(paired), scenarios=paired,
                gains=gains, losses=losses, net_hits=gains-losses,
                avg_advantage=sum(s["avg_advantage"]*s["n_states"] for s in paired)/n,
                delta_hit_rate=(gains-losses)/n,
                ci95=_ci([[s["n_states"], s["avg_advantage"]*s["n_states"], s["net_hits"]]
                          for s in paired], seed))


def evaluate(bundle, rows, identity):
    """Holdout-only diagnostics. No model selection, tuning or admission occurs here."""
    agent = frozen(bundle, identity)
    blocks, x, levels, y = _data(rows, identity, "holdout")
    meta = _manifest(blocks)
    for k in ("scenario_ids", "case_ids", "receipts"):
        require(set(meta[k]).isdisjoint(bundle["fit"][k]), "fit/holdout leakage: " + k)
    choices = {m: agent._choices(m, x, levels) for m in METHODS}
    summaries = {m: _report(blocks, choices[m], bundle["seed"]) for m in METHODS}
    pairwise = {f"{m}_minus_{ref}": _contrast(blocks, choices[m], choices[ref], bundle["seed"])
                for i, m in enumerate(METHODS) for ref in METHODS[:i]}
    return dict(scope="observed one-step interventions only, not deployment or admission",
                identity=identity, bundle_sha256=bundle["sha256"],
                holdout_sha256=meta["labels_sha256"], methods=summaries, pairwise=pairwise,
                n_states=len(blocks), n_scenarios=len(meta["scenario_ids"]), n_rows=meta["n_rows"],
                alternative_signs=dict(positive=int(sum(y > 0)), zero=int(sum(y == 0)),
                                       negative=int(sum(y < 0))),
                resampling="whole scenarios, state-weighted mean, paired percentile",
                seed=bundle["seed"], replicates=RULES["bootstrap_replicates"])

"""Scenario-held-out plan learning, with complete, reloadable frozen selectors.

This module changes no flight dynamics, plan, reward, or certification setting.
Its protocol is frozen before the first label is generated.  An outer test fold
is used only for reporting; both G and S targets are retained for deployment.
Each neural member bootstraps *scenarios*, not individual decision states.  Its
normalizer, label scale, gradient training, and checkpoint selection use only
the applicable training fold; out-of-bag scenarios select the checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import config
from .ensemble import EVAL_EVERY, L2, LEARNING_RATE, MEMBERS, STEPS, as_arrays, fit_member, mlp_forward
from .offline import smooth_return
from .offline_plan import BASE, MARGINS, PLANS, PLAN_TIMES, inputs, plan_name
from .policy import NAMES

SCHEMA = "target_rl.plan_selector/1"
FAMILIES = ("fixed", "schedule", "ridge", "mlp")
TARGETS = ("G", "S")
FIT_SEEDS = (0, 1, 2, 3, 4)


def protocol():
    """All learning choices; no fit or deployment outcome is used to fill this."""
    return dict(
        schema="target_rl.plan_learning/1", plans=PLANS, base=BASE, times=PLAN_TIMES,
        input_names=[NAMES[i] for i in inputs()], input_indices=inputs(),
        targets=TARGETS, families=FAMILIES, fit_seeds=FIT_SEEDS,
        outer_folds=4, inner_folds=3, final_inner_folds=4,
        ridge_alpha=3., hidden=list(config.load()["training"]["hidden"]),
        members=MEMBERS, steps=STEPS, learning_rate=LEARNING_RATE, l2=L2,
        checkpoint_eval_every=EVAL_EVERY,
        member_bootstrap="whole_scenarios_with_replacement",
        member_preprocessing="bootstrap_training_rows_only",
        member_checkpoint="minimum_error_on_disjoint_out_of_bag_scenarios",
        margins=["never" if not math.isfinite(m) else m for m in MARGINS],
        margin_tuning="inner_group_cv_mean_G_gain; ties_choose_larger_margin",
        fixed_fit="single_plan_maximising_training_target_mean_at_t0",
        fixed_margin_tuning="t0_only_in_inner_group_cv",
        schedule_fit="separate_training_target_mean_argmax_at_each_plan_time",
        score="ridge_advantage; mlp_per_plan_mean_minus_std_then_subtract_base",
        targets_never_selected_on_outer_or_acceptance_results=True,
    )


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        if value == math.inf:
            return "never"
        raise ValueError("Non-finite numeric artifact value")
    return value


def _canonical(value):
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(_jsonable(value), fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_checked(path, record):
    record = _jsonable(record)
    record["content_sha256"] = digest({k: v for k, v in record.items() if k != "content_sha256"})
    _write_json(path, record)


def build_dataset(rows, expected_states=None):
    """Build complete 16-plan states, preserving an explicit coverage manifest.

    Conflicting duplicates and partially completed states are errors, not
    silently dropped samples.  A state whose baseline prefix ended before its
    decision time is represented by 16 explicit ``unreachable`` records.  Such
    a state has no online decision and is listed separately, never scored as a
    successful/failed candidate flight.  Finite returns from failed candidate
    flights remain in the fitting data.
    """
    states = {}
    duplicates = []
    for record in rows:
        r = dict(record)
        key = (int(r["case"]), float(r["t"]))
        p = int(r["plan"])
        if p not in range(len(PLANS)):
            raise ValueError(f"Unknown plan {p} at {key}")
        previous = states.setdefault(key, {}).get(p)
        if previous is not None:
            if digest(previous) != digest(r):
                raise ValueError(f"Conflicting duplicate label {key}, plan {p}")
            duplicates.append(dict(case=key[0], t=key[1], plan=p))
        states[key][p] = r
    expected = set((int(c), float(t)) for c, t in expected_states) if expected_states is not None else set(states)
    extra = set(states) - expected
    if extra:
        raise ValueError(f"Unexpected states: {sorted(extra)}")
    incomplete = [dict(case=c, t=t, missing_plans=sorted(set(range(len(PLANS))) - set(states.get((c, t), {}))))
                  for c, t in sorted(expected) if len(states.get((c, t), {})) != len(PLANS)]
    if incomplete:
        raise ValueError("Incomplete plan states: " + json.dumps(incomplete))
    eligible, unreachable = [], []
    for key in sorted(states):
        rs = [states[key][p] for p in range(len(PLANS))]
        statuses = [str(r.get("record_status", r.get("status", "completed"))).lower() for r in rs]
        unresolved = [dict(plan=p, status=status, reason=rs[p].get("reason"))
                      for p, status in enumerate(statuses)
                      if status not in ("completed", "unreachable", "prefix_terminated")]
        if unresolved:
            raise ValueError(f"Unresolved non-completed plan labels at {key}: {unresolved}")
        unreach = [status in ("unreachable", "prefix_terminated") or bool(r.get("unreachable", False))
                   for r, status in zip(rs, statuses)]
        if any(unreach):
            if not all(unreach):
                raise ValueError(f"Mixed reachable/unreachable labels at {key}")
            unreachable.append(dict(case=key[0], t=key[1], plans=len(rs),
                                    reasons=sorted({str(r.get("reason", "prefix_terminated")) for r in rs})))
            continue
        f = np.asarray(rs[0]["features"], float)
        if f.shape != (len(NAMES),) or not np.isfinite(f).all():
            raise ValueError(f"Invalid features at {key}")
        if any(not np.array_equal(f, np.asarray(r["features"], float)) for r in rs):
            raise ValueError(f"Plans do not share identical features at {key}")
        eligible.append(key)
    if not eligible:
        raise ValueError("No reachable complete decision states; fit not applicable")
    n, pcount = len(eligible), len(PLANS)
    d = dict(keys=eligible, X=np.array([states[k][BASE]["features"] for k in eligible], float),
             groups=np.array([k[0] for k in eligible], int), t=np.array([k[1] for k in eligible], float))
    for name in ("G", "S", "D", "V"):
        d[name] = np.empty((n, pcount), float)
    d["fail"] = np.empty((n, pcount), bool)
    d["hit"] = np.empty((n, pcount), bool)
    d["reason"] = np.empty((n, pcount), object)
    for i, key in enumerate(eligible):
        for p in range(pcount):
            r = states[key][p]
            g = float(r["G_end"] if "G_end" in r else r["G"])
            dd, dv = float(r["dD"]), float(r["dV"])
            failed = bool(r["failed"])
            if not np.isfinite([g, dd, dv]).all():
                raise ValueError(f"Unresolved numerical/missing label at {key}, plan {p}")
            d["G"][i, p], d["D"][i, p], d["V"][i, p] = g, dd, dv
            d["S"][i, p] = smooth_return(dd, dv, failed)
            d["fail"][i, p], d["reason"][i, p] = failed, str(r["reason"])
            d["hit"][i, p] = bool(r.get("hit", not failed and abs(dd) <= 5. and abs(dv) <= 25.))
    d["coverage"] = dict(expected_states=len(expected), complete_states=len(states),
                         fitting_states=n, fitting_labels=n*pcount, unreachable_states=unreachable,
                         duplicate_identical_labels=duplicates,
                         scientific_failed_labels=int(d["fail"].sum()),
                         partial_states=[], interpretation="Unavailable prefix states are not deleted; no decision exists there.")
    d["label_digest"] = digest([states[k][p] for k in sorted(states) for p in range(pcount)])
    return d


def advantage(d, target):
    return d[target] - d[target][:, [BASE]]


def grouped_folds(groups, n_folds, rng):
    unique = np.asarray(sorted(set(int(g) for g in groups)), int)
    if n_folds < 2 or len(unique) < n_folds:
        raise ValueError("Folds require at least two disjoint scenario groups per partitioning")
    assignment = {int(g): j % n_folds for j, g in enumerate(rng.permutation(unique))}
    return np.array([assignment[int(g)] for g in groups], int)


def group_bootstrap(d, rows, rng):
    """Whole-case bootstrap, with a disjoint OOB set for checkpoint selection."""
    rows = np.asarray(rows, int)
    unique = np.array(sorted(set(d["groups"][rows].tolist())), int)
    if len(unique) < 2:
        raise ValueError("Neural checkpoint selection needs at least two training scenarios")
    for _ in range(100):
        drawn = rng.choice(unique, len(unique), replace=True)
        oob_groups = np.setdiff1d(unique, np.unique(drawn))
        if len(oob_groups):
            break
    else:
        # Deterministic bounded handling of the rare no-OOB draw; no outer case enters.
        held = int(rng.choice(unique))
        drawn = rng.choice(unique[unique != held], len(unique), replace=True)
        oob_groups = np.setdiff1d(unique, np.unique(drawn))
    boot = np.concatenate([rows[d["groups"][rows] == g] for g in drawn])
    oob = rows[np.isin(d["groups"][rows], oob_groups)]
    assert not set(d["groups"][boot]) & set(d["groups"][oob])
    return boot, oob, drawn


def _normalise(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0)
    sd[sd < 1e-9] = 1.
    return mu, sd


def _fit_fixed(d, rows, target):
    initial = rows[d["t"][rows] == 0.]
    if not len(initial):
        raise ValueError("Whole-flight fixed baseline requires t=0 labels")
    m = advantage(d, target)[initial].mean(0)
    k = int(np.argmax(m))
    return dict(kind="fixed", plan=k, gain=float(m[k]))


def _fit_schedule(d, rows, target):
    A, plans, gains = advantage(d, target), {}, {}
    for t in PLAN_TIMES:
        at_time = rows[d["t"][rows] == t]
        m = A[at_time].mean(0) if len(at_time) else np.zeros(len(PLANS))
        k = int(np.argmax(m))
        plans[str(int(t))], gains[str(int(t))] = k, float(m[k])
    return dict(kind="schedule", plan=plans, gain=gains)


def _fit_ridge(d, rows, target):
    from sklearn.linear_model import Ridge
    inp = inputs()
    mu, sd = _normalise(d["X"][:, inp], rows)
    model = Ridge(alpha=3.).fit((d["X"][rows][:, inp] - mu) / sd, advantage(d, target)[rows])
    return dict(kind="ridge", inputs=inp, mu=mu.tolist(), sd=sd.tolist(),
                coef=model.coef_.T.tolist(), intercept=model.intercept_.tolist(), alpha=3.)


def make_member_jobs(d, rows, target, rng, *, steps=STEPS):
    inp = inputs()
    X, A = d["X"][:, inp], advantage(d, target)
    sizes = [len(inp)] + list(config.load()["training"]["hidden"]) + [len(PLANS)]
    jobs, normalizers, splits = [], [], []
    for member in range(MEMBERS):
        boot, oob, drawn = group_bootstrap(d, rows, rng)
        mu, sd = _normalise(X, boot)
        scale = 1. / max(float(np.delete(A[boot], BASE, axis=1).std()), 1e-9)
        mask, mask_o = np.ones_like(A[boot], bool), np.ones_like(A[oob], bool)
        member_seed = int(rng.integers(1 << 30))
        jobs.append(dict(X=(X[boot]-mu)/sd, A=A[boot]*scale, M=mask,
                         Xo=(X[oob]-mu)/sd, Ao=A[oob]*scale, Mo=mask_o,
                         seed=member_seed, sizes=sizes, Wt=mask.astype(float), Wo=mask_o.astype(float), steps=steps))
        normalizers.append(dict(mu=mu.tolist(), sd=sd.tolist(), scale=scale))
        splits.append(dict(member=member, seed=member_seed, bootstrap_scenarios=drawn.tolist(),
                           training_scenarios=sorted(set(d["groups"][boot].tolist())),
                           early_stop_scenarios=sorted(set(d["groups"][oob].tolist())),
                           training_rows=boot.tolist(), early_stop_rows=oob.tolist()))
    return jobs, dict(kind="mlp", inputs=inp, member_normalizers=normalizers, fit_splits=splits,
                      architecture=sizes, optimizer=dict(name="Adam", lr=LEARNING_RATE, l2=L2, steps=steps))


def _fit_member_task(job):
    return fit_member(**job)


_BLAS_LIMIT = None


def _worker_init():
    global _BLAS_LIMIT
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    from threadpoolctl import threadpool_limits
    _BLAS_LIMIT = threadpool_limits(limits=1)


def fit_all(d, rows, rng, executor=None, *, steps=STEPS):
    """Fit each family/target; steps override exists only for small unit tests."""
    rows = np.asarray(rows, int)
    out, work, metas = {}, [], []
    for target in TARGETS:
        out[("fixed", target)] = _fit_fixed(d, rows, target)
        out[("schedule", target)] = _fit_schedule(d, rows, target)
        out[("ridge", target)] = _fit_ridge(d, rows, target)
        jobs, meta = make_member_jobs(d, rows, target, rng, steps=steps)
        work.extend(jobs)
        metas.append((target, meta))
    result = list(executor.map(_fit_member_task, work)) if executor else [_fit_member_task(j) for j in work]
    for j, (target, meta) in enumerate(metas):
        members = result[j*MEMBERS:(j+1)*MEMBERS]
        out[("mlp", target)] = dict(meta, members=[m[0] for m in members], member_diagnostics=[m[1] for m in members])
    for (family, target), sel in out.items():
        sel.update(target=target, training_scenarios=sorted(set(d["groups"][rows].tolist())),
                   training_rows=rows.tolist(), input_names=[NAMES[i] for i in sel.get("inputs", [])])
    return out


def parameters(selector):
    return selector["parameters"] if selector.get("schema") == SCHEMA else selector


def _margin(sel):
    return math.inf if sel["margin"] == "never" else float(sel["margin"])


def score_features(selector, features, times):
    """Prediction only; no true outcome or future disturbance is accessible here."""
    sel = parameters(selector)
    features, times = np.atleast_2d(np.asarray(features, float)), np.atleast_1d(np.asarray(times, float))
    if len(features) != len(times):
        raise ValueError("Features and times must have equal lengths")
    if features.shape[1] != len(NAMES) or not np.isfinite(features).all():
        raise ValueError("Invalid observable feature vector")
    if sel["kind"] == "base":
        s = np.full((len(features), len(PLANS)), -np.inf)
        s[:, BASE] = 0.
        return s
    if sel["kind"] in ("fixed", "schedule"):
        s = np.full((len(features), len(PLANS)), -np.inf)
        s[:, BASE] = 0.
        for row, t in enumerate(times):
            if sel["kind"] == "fixed":
                k, gain = int(sel["plan"]), float(sel["gain"])
            else:
                key = str(int(t))
                k, gain = int(sel["plan"][key]), float(sel["gain"][key])
            s[row, k] = max(gain, 0.)
        return s
    X = features[:, sel["inputs"]]
    if sel["kind"] == "ridge":
        z = (X-np.asarray(sel["mu"])) / np.asarray(sel["sd"])
        s = z@np.asarray(sel["coef"]) + np.asarray(sel["intercept"])
    elif sel["kind"] == "mlp":
        outputs = [mlp_forward(member, (X-np.asarray(norm["mu"]))/np.asarray(norm["sd"])) / norm["scale"]
                   for member, norm in zip(as_arrays(sel["members"]), sel["member_normalizers"])]
        out = np.asarray(outputs)
        s = out.mean(0)-out.std(0)
    else:
        raise ValueError(f"Unknown selector kind {sel['kind']}")
    return s-s[:, [BASE]]


def scores(selector, d, rows):
    return score_features(selector, d["X"][rows], d["t"][rows])


def choose(score, margin):
    margin = math.inf if margin == "never" else float(margin)
    k = np.argmax(score, axis=1)
    return np.where(score[np.arange(len(score)), k] > margin, k, BASE)


def select(selector, features, t):
    sel = parameters(selector)
    if sel["kind"] == "base":
        return BASE
    return int(choose(score_features(sel, features, [t]), _margin(sel))[0])


def _pick_margin(d, rows, score, family):
    rows, score = np.asarray(rows, int), np.asarray(score)
    if family == "fixed":
        mask = d["t"][rows] == 0.
        rows, score = rows[mask], score[mask]
    A, best = advantage(d, "G"), None
    curve = []
    for margin in MARGINS:
        true_gain = A[rows, choose(score, margin)]
        mean = float(true_gain.mean())
        curve.append(dict(margin=margin, mean_G_gain=mean, states=len(rows)))
        if best is None or mean >= best[0]-1e-12:
            best = mean, margin
    return best[1], curve


def nested_fit(d, rows, rng, executor=None, *, inner=3, steps=STEPS):
    """Only rows enter preprocessing, fitting, OOB stopping, and margin tuning."""
    rows = np.asarray(rows, int)
    folds = grouped_folds(d["groups"][rows], inner, rng)
    oof, split_log = {}, []
    for fold in range(inner):
        tr, va = rows[folds != fold], rows[folds == fold]
        split_log.append(dict(fold=fold, training_scenarios=sorted(set(d["groups"][tr].tolist())),
                              validation_scenarios=sorted(set(d["groups"][va].tolist()))))
        for key, sel in fit_all(d, tr, rng, executor, steps=steps).items():
            oof.setdefault(key, np.zeros((len(rows), len(PLANS))))[folds == fold] = scores(sel, d, va)
    fitted = fit_all(d, rows, rng, executor, steps=steps)
    for (family, _), sel in fitted.items():
        sel["margin"], sel["margin_curve"] = _pick_margin(d, rows, oof[(family, sel["target"])], family)
        sel["inner_folds"] = split_log
    return fitted


def decision_metrics(d, rows, chosen):
    rows, chosen = np.asarray(rows, int), np.asarray(chosen, int)
    if not len(rows):
        return dict(states=0)
    A = advantage(d, "G")[rows]
    a = A[np.arange(len(rows)), chosen]
    best = np.maximum(A.max(1), 0.)
    hit0, hit1 = d["hit"][rows, BASE], d["hit"][rows, chosen]
    switched = chosen != BASE
    nsw = int(switched.sum())
    positive = int((a[switched] > 1e-6).sum())
    negative = int((a[switched] < -1e-6).sum())
    groups = d["groups"][rows]
    unique = sorted(set(groups.tolist()))
    by_scenario = [dict(scenario=int(g), states=int((groups == g).sum()),
                        mean_adv=float(a[groups == g].mean()),
                        oracle_mean_adv=float(best[groups == g].mean()),
                        regret_mean=float((best-a)[groups == g].mean())) for g in unique]
    balanced_adv = float(np.mean([r["mean_adv"] for r in by_scenario]))
    balanced_oracle = float(np.mean([r["oracle_mean_adv"] for r in by_scenario]))
    return dict(states=len(rows), scenarios=len(set(d["groups"][rows])), switches=nsw,
                positive=positive, negative=negative, neutral=nsw-positive-negative,
                positive_selection_fraction=positive/nsw if nsw else 0.,
                negative_selection_fraction=negative/nsw if nsw else 0.,
                mean_adv=float(a.mean()), mean_G=float(d["G"][rows, chosen].mean()),
                hits_base=int(hit0.sum()), hits=int(hit1.sum()),
                hits_gained=int((hit1 & ~hit0).sum()), hits_lost=int((hit0 & ~hit1).sum()),
                fails=int(d["fail"][rows, chosen].sum()), regret_mean=float((best-a).mean()),
                oracle_mean_adv=float(best.mean()), recovery=float(a.sum()/best.sum()) if best.sum() > 0. else None,
                by_scenario=by_scenario, scenario_balanced_mean_adv=balanced_adv,
                scenario_balanced_oracle_mean_adv=balanced_oracle,
                scenario_balanced_regret_mean=float(np.mean([r["regret_mean"] for r in by_scenario])),
                scenario_balanced_recovery=balanced_adv/balanced_oracle if balanced_oracle > 0. else None,
                aggregation="mean_adv equally weights reachable decision states; scenario_balanced_* equally weights scenario means; neither is a full-flight policy return")


def headroom(d):
    """Descriptive measured headroom; time-local gains are never a policy sum."""
    A, result = advantage(d, "G"), {}
    for t in PLAN_TIMES:
        rows = np.flatnonzero(d["t"] == t)
        if not len(rows):
            result[str(int(t))] = dict(states=0)
            continue
        a, g = A[rows], d["G"][rows]
        fixed = int(np.argmax(g.mean(0)))
        brake_pairs, aim_pairs = [], []
        for left in range(len(PLANS)):
            for right in range(left+1, len(PLANS)):
                p, q = PLANS[left], PLANS[right]
                same_aim = p["aim_D_km"] == q["aim_D_km"]
                same_brake = (p["t_brake"], p["v_brake"]) == (q["t_brake"], q["v_brake"])
                if same_aim or same_brake:
                    item = dict(left=left, right=right, mean_delta_G=float((g[:, right]-g[:, left]).mean()),
                                mean_abs_delta_G=float(np.abs(g[:, right]-g[:, left]).mean()),
                                delta_hits=int(d["hit"][rows, right].sum()-d["hit"][rows, left].sum()))
                    (brake_pairs if same_aim else aim_pairs).append(item)
        # Factorial spread is descriptive, not a causal decomposition of whole-flight learning gains.
        cube = g.reshape(len(rows), 4, 4)
        result[str(int(t))] = dict(
            states=len(rows), base_hits=int(d["hit"][rows, BASE].sum()), base_mean_G=float(g[:, BASE].mean()),
            oracle_hits=int(d["hit"][rows, np.argmax(g, axis=1)].sum()), oracle_mean_G=float(g.max(1).mean()),
            oracle_mean_adv=float(a.max(1).mean()),
            hindsight_fixed_plan=fixed, hindsight_fixed_name=plan_name(fixed),
            hindsight_fixed_mean_G=float(g[:, fixed].mean()), hindsight_fixed_hits=int(d["hit"][rows, fixed].sum()),
            states_with_gain_over_0_1=int((a.max(1) > .1).sum()),
            median_plan_std_dD_km=float(np.median(d["D"][rows].std(1))),
            median_plan_std_dV_mps=float(np.median(d["V"][rows].std(1))),
            failed_plan_flights=int(d["fail"][rows].sum()),
            failure_reason_counts={reason: int(np.sum(d["reason"][rows][d["fail"][rows]] == reason))
                                   for reason in sorted(set(d["reason"][rows][d["fail"][rows]].tolist()))},
            per_plan=[dict(plan=p, name=plan_name(p), mean_G=float(g[:, p].mean()),
                           mean_adv=float(a[:, p].mean()), hits=int(d["hit"][rows, p].sum()),
                           positive_fraction=float((a[:, p] > 1e-6).mean())) for p in range(len(PLANS))],
            matched_brake_comparisons=brake_pairs, matched_aim_comparisons=aim_pairs,
            mean_within_aim_brake_range=float(np.ptp(cube, axis=2).mean()),
            mean_within_brake_aim_range=float(np.ptp(cube, axis=1).mean()),
        )
    return dict(by_time=result, warning="Separate decision states, not additive deployed policy gains.")


def policy_fingerprint(selector):
    """Exact inference content, for explicit dedup aliases, never rounded values."""
    p = parameters(selector)
    keys = {"base": ("kind",), "fixed": ("kind", "plan", "gain", "margin"),
            "schedule": ("kind", "plan", "gain", "margin"),
            "ridge": ("kind", "inputs", "mu", "sd", "coef", "intercept", "margin"),
            "mlp": ("kind", "inputs", "members", "member_normalizers", "margin")}[p["kind"]]
    return digest(dict(plans=PLANS, base=BASE, input_order=NAMES, parameters={k: p[k] for k in keys}))


def save_selector(path, selector, identity, label_digest, *, seed=None, role="deployment", fit_protocol=None):
    p = copy.deepcopy(selector)
    p.setdefault("margin", 0.)
    artifact = _jsonable(dict(schema=SCHEMA, identity=identity, label_digest=label_digest,
                             fit_protocol=fit_protocol or protocol(), role=role, seed=seed,
                             full_feature_order=NAMES, plan_definitions=PLANS, plan_times=PLAN_TIMES,
                             base_plan=BASE, parameters=p, policy_fingerprint=policy_fingerprint(p)))
    artifact["selector_sha256"] = digest(artifact)
    path = Path(path)
    if path.exists():
        old = load_selector(path, expected_identity=identity, expected_label_digest=label_digest)
        if old != artifact:
            raise ValueError(f"Refusing to overwrite a different selector: {path}")
    else:
        _write_json(path, artifact)
    return artifact


def load_selector(path, expected_identity=None, expected_label_digest=None):
    artifact = _read_json(path)
    if artifact.get("schema") != SCHEMA:
        raise ValueError("Unknown plan selector artifact schema")
    raw = {k: v for k, v in artifact.items() if k != "selector_sha256"}
    if digest(raw) != artifact.get("selector_sha256"):
        raise ValueError("Selector content hash mismatch")
    if expected_identity is not None and digest(artifact["identity"]) != digest(expected_identity):
        raise ValueError("Selector experiment identity mismatch")
    if expected_label_digest is not None and artifact["label_digest"] != expected_label_digest:
        raise ValueError("Selector label identity mismatch")
    if (artifact["plan_definitions"] != PLANS or artifact["base_plan"] != BASE or
            artifact["full_feature_order"] != list(NAMES) or artifact["plan_times"] != list(PLAN_TIMES)):
        raise ValueError("Selector plan/feature contract mismatch")
    if policy_fingerprint(artifact) != artifact["policy_fingerprint"]:
        raise ValueError("Selector inference fingerprint mismatch")
    return artifact


def _cache_identity(identity, d, p):
    return dict(experiment=identity, label_digest=d["label_digest"], learning_protocol=p)


def _validate_existing(path, identity):
    if Path(path).exists():
        record = _read_json(path)
        if record.get("content_sha256") != digest({k: v for k, v in record.items() if k != "content_sha256"}):
            raise ValueError(f"Existing learning artifact content hash mismatch: {path}")
        if digest(record["identity"]) != digest(identity):
            raise ValueError(f"Existing learning artifact identity mismatch: {path}")
        return record
    return None


def _prediction_records(sel, d, rows, *, seed, fold, family, target):
    score = scores(sel, d, rows)
    ch = choose(score, _margin(sel))
    records = []
    for j, row in enumerate(rows):
        k = int(ch[j])
        records.append(dict(seed=seed, fold=fold, family=family, target=target, case=int(d["groups"][row]),
                            t=float(d["t"][row]), chosen_plan=k,
                            scores=[None if not np.isfinite(v) else float(v) for v in score[j]],
                            margin=sel["margin"], G=float(d["G"][row, k]), base_G=float(d["G"][row, BASE]),
                            true_adv=float(d["G"][row, k]-d["G"][row, BASE]),
                            hit=bool(d["hit"][row, k]), base_hit=bool(d["hit"][row, BASE]),
                            failed=bool(d["fail"][row, k]), reason=str(d["reason"][row, k]),
                            dD=float(d["D"][row, k]), dV=float(d["V"][row, k])))
    return records


def run_learning(d, out_dir, identity, workers=1, seeds=FIT_SEEDS, *, steps=STEPS, log=print):
    """Run/resume grouped nested CV and freeze all final fits, including both targets.

    No closed-loop evaluation labels are accepted by this function.  ``steps``
    is exposed for unit tests; production uses the original 3000 Adam steps.
    Output selectors/index.json maps deployment names to complete JSON files.
    """
    from threadpoolctl import threadpool_limits
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = protocol()
    p["fit_seeds"], p["steps"] = list(seeds), int(steps)
    ident = _cache_identity(identity, d, p)
    existing = _validate_existing(out_dir/"learning_state.json", ident)
    start = time.monotonic()
    elapsed_before = existing.get("total_elapsed_s", 0.) if existing else 0.
    state = dict(identity=ident, status="RUNNING", finished_outer_folds=[], finished_final_seeds=[],
                 total_elapsed_s=elapsed_before)
    _write_json(out_dir/"dataset_coverage.json", dict(identity=ident, **d["coverage"]))
    _write_json(out_dir/"headroom.json", dict(identity=ident, **headroom(d)))
    selectors_dir = out_dir/"selectors"
    base = save_selector(selectors_dir/"base.json", dict(kind="base"), identity, d["label_digest"], fit_protocol=p)
    index = {"start_rule": dict(path="base.json", kind="base", target=None, seed=None,
                                selector_sha256=base["selector_sha256"], policy_fingerprint=base["policy_fingerprint"])}
    all_predictions, reports = [], {}

    def checkpoint():
        state["total_elapsed_s"] = elapsed_before + time.monotonic()-start
        _write_checked(out_dir/"learning_state.json", state)

    executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_worker_init) if workers > 1 else None
    try:
        with threadpool_limits(limits=1):
            for seed in seeds:
                fold_rng = np.random.default_rng(seed)
                outer = grouped_folds(d["groups"], 4, fold_rng)
                choices = {key: np.full(len(d["keys"]), BASE, int) for key in [(f, t) for f in FAMILIES for t in TARGETS]}
                for fold in range(4):
                    rows = np.flatnonzero(outer != fold)
                    test = np.flatnonzero(outer == fold)
                    fdir = out_dir/"outer_cv"/f"seed{seed}"/f"fold{fold}"
                    record_path = fdir/"predictions.json"
                    cached = _validate_existing(record_path, ident)
                    if cached:
                        predictions = cached["predictions"]
                        for entry in cached["selectors"]:
                            load_selector(fdir/entry, identity, d["label_digest"])
                    else:
                        # Separate deterministic substreams make interrupted-stage resume identical.
                        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 101, fold]))
                        fitted = nested_fit(d, rows, rng, executor, steps=steps)
                        predictions, files = [], []
                        for (family, target), sel in fitted.items():
                            filename = f"{family}_{target}.json"
                            save_selector(fdir/filename, sel, identity, d["label_digest"], seed=seed,
                                          role=f"outer_fold_{fold}", fit_protocol=p)
                            files.append(filename)
                            predictions.extend(_prediction_records(sel, d, test, seed=seed, fold=fold,
                                                                   family=family, target=target))
                        _write_checked(record_path, dict(identity=ident, training_scenarios=sorted(set(d["groups"][rows].tolist())),
                                                      test_scenarios=sorted(set(d["groups"][test].tolist())),
                                                      selectors=files, predictions=predictions))
                    lookup = {tuple(k): i for i, k in enumerate(d["keys"])}
                    expected_predictions = {(f, tg, int(d["groups"][i]), float(d["t"][i]))
                                            for f in FAMILIES for tg in TARGETS for i in test}
                    actual_predictions = [(r["family"], r["target"], r["case"], r["t"]) for r in predictions]
                    if len(set(actual_predictions)) != len(actual_predictions) or set(actual_predictions) != expected_predictions:
                        raise ValueError(f"Incomplete or duplicate outer-fold predictions: seed {seed} fold {fold}")
                    for r in predictions:
                        choices[(r["family"], r["target"])][lookup[(r["case"], r["t"])]] = r["chosen_plan"]
                    all_predictions.extend(predictions)
                    state["finished_outer_folds"].append([int(seed), fold])
                    checkpoint()
                    log(f"plan learning seed={seed}: outer fold {fold+1}/4 complete", flush=True)
                report = {}
                for (family, target), chosen in choices.items():
                    report[f"{family}|{target}"] = dict(
                        all=decision_metrics(d, np.arange(len(d["keys"])), chosen),
                        by_time={str(int(t)): decision_metrics(d, np.flatnonzero(d["t"] == t), chosen[d["t"] == t])
                                 for t in PLAN_TIMES})
                reports[str(seed)] = report
                _write_json(out_dir/"offline_report.json", dict(identity=ident, seeds=reports,
                            note="All-state metrics describe separate branch decisions, not full deployed flight gains."))
                finaldir = out_dir/"final_fits"/f"seed{seed}"
                complete = _validate_existing(finaldir/"complete.json", ident)
                if complete:
                    final_files = complete["selectors"]
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 211]))
                    fitted = nested_fit(d, np.arange(len(d["keys"])), rng, executor, inner=4, steps=steps)
                    final_files = {}
                    for (family, target), sel in fitted.items():
                        name = f"{family}_{target}_s{seed}"
                        filename = name + ".json"
                        save_selector(selectors_dir/filename, sel, identity, d["label_digest"], seed=seed, fit_protocol=p)
                        final_files[name] = filename
                    _write_checked(finaldir/"complete.json", dict(identity=ident, selectors=final_files))
                for name, filename in final_files.items():
                    artifact = load_selector(selectors_dir/filename, identity, d["label_digest"])
                    sel = parameters(artifact)
                    index[name] = dict(path=filename, kind=sel["kind"], target=sel["target"], seed=int(seed),
                                       margin=sel["margin"], selector_sha256=artifact["selector_sha256"],
                                       policy_fingerprint=artifact["policy_fingerprint"])
                state["finished_final_seeds"].append(int(seed))
                _write_json(selectors_dir/"index.json", dict(identity=ident, selectors=index))
                checkpoint()
                log(f"plan learning seed={seed}: all final selectors frozen", flush=True)
    except BaseException:
        state["status"] = "INTERRUPTED"
        checkpoint()
        raise
    finally:
        if executor:
            executor.shutdown(wait=True)
    # Per-record predictions remain in outer_cv; this index provides an easy analysis entry.
    _write_json(out_dir/"offline_predictions.json", dict(identity=ident, predictions=all_predictions))
    aliases, primary = {}, {}
    for name, record in index.items():
        key = record["policy_fingerprint"]
        if key in primary:
            aliases[name] = primary[key]
        else:
            primary[key] = name
    _write_json(selectors_dir/"index.json", dict(identity=ident, selectors=index,
                exact_inference_aliases=aliases, unique_inference_policies=len(primary),
                note="Aliases match exact frozen inference content, not just labels or selected names."))
    state["status"] = "COMPLETED"
    checkpoint()
    return dict(report=reports, selectors=index, aliases=aliases, elapsed_s=state["total_elapsed_s"])

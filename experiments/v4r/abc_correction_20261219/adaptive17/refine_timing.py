"""Fit Early17 clocks and durations on the new student's paired training flights.

Only the untreated student's online observations and proposals go into the
predictor. The archived flight audit verifies those proposals against the
student weights before producing the compact tables consumed here.
"""
from math import fsum, isfinite

import center17 as c
from early17.learning import (ACTIONS, COLS, FIT_FIELDS, NAMES, RIDGE, SETTINGS,
                              TIMES, fit_model, predict, require)

FIT = FIT_FIELDS["adaptive17"]
FOLDS = 5
SPEC = dict(
    schema="adaptive17/timing/1", fit=list(FIT), times=TIMES, schedules=ACTIONS,
    settings=SETTINGS, cols=COLS, ridge=RIDGE, regularization=.25,
    projection="endpoint residual and retained proposal, distances in 8 km and 22 m/s",
    folds="seed % 5, refit projection and backward stopping rule within each training fold",
    exclusions="exclude windows with any training failure or violation in that fold",
    ranking="no increase in failures or violations, hits, mean G, fewer lost hits, declaration order",
    reference="best fixed schedule including base on all fit fields",
    fallback="keep base if no out-of-fold selector meets both safety counts",
)


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _coverage(rows):
    return (isinstance(rows, dict) and len(rows) == len(FIT)
            and all(type(seed) is int and seed in FIT for seed in rows))


def _validate_trace(trace, failed, lo, hi):
    require(isinstance(trace, list) and 1 <= len(trace) <= 25
            and (failed or len(trace) == 25), "missing or truncated baseline trace")
    prev = c.pc.U0.tolist()
    for i, item in enumerate(trace):
        require(isinstance(item, (tuple, list)) and len(item) == 3, "trace record")
        t, obs, proposal = item
        require(_finite(t) and t == 48*i and isinstance(obs, list) and len(obs) == 30
                and all(map(_finite, obs)) and abs(obs[3]-t/1200.) < 1e-9
                and obs[17] >= 0 and obs[18] in (0., 1.), "observation or clock")
        require(obs[11:13] == trace[0][1][11:13] and obs[-6:] == prev, "target or plan memory")
        require(isinstance(proposal, list) and len(proposal) == 6
                and all(map(_finite, proposal)), "proposal dimensions or values")
        u = c.np.asarray(proposal)
        require((u >= lo-1e-12).all() and (u <= hi+1e-12).all() and
                (not i or (abs(u-prev) <= c.pc.DELTA+1e-12).all()), "proposal bounds or delta")
        prev = proposal
    return trace[0][1][11:13]


def _validate(data, traces):
    require(isinstance(data, dict) and set(data) == set(NAMES) and _coverage(traces)
            and all(_coverage(rows) for rows in data.values()), "fit coverage")
    lo, hi = c.pc.bounds(c.CFG)
    cases = set()
    for seed in FIT:
        base = data["base"][seed]
        require(isinstance(base, dict), f"missing base row for {seed}")
        case = base.get("case_id", seed)
        require(("case_id" not in base or isinstance(case, str) and case)
                and case not in cases, f"invalid or repeated case for {seed}")
        cases.add(case)
        goal = _validate_trace(traces[seed], base.get("failed"), lo, hi)
        for name in NAMES:
            row = data[name][seed]
            require(isinstance(row, dict) and type(row.get("seed")) is int
                    and row["seed"] == seed and row.get("case_id", seed) == case,
                    f"unpaired field or case for {name} {seed}")
            if "target_range_km" in row or "target_speed_mps" in row:
                xy = [row.get("target_range_km"), row.get("target_speed_mps")]
                require(all(map(_finite, xy)) and [x/1000. for x in xy] == goal,
                        f"trace target mismatch for {name} {seed}")
            require(all(type(row.get(f)) is bool for f in ("hit", "failed", "physical"))
                    and not (row["hit"] and (row["failed"] or row["physical"])),
                    f"terminal flags for {name} {seed}")
            require(_finite(row.get("G")) and all(
                f in row and (_finite(row[f]) or row["failed"] and row[f] is None)
                for f in ("dd", "dv")), f"reward or terminal errors for {name} {seed}")


def _assess(data, choices):
    rows = {seed: data[choices[seed]][seed] for seed in FIT}
    base = data["base"]
    return dict(
        hits=sum(r["hit"] for r in rows.values()),
        G=fsum(r["G"] for r in rows.values()) / len(FIT),
        fail=[k for k, r in rows.items() if r["failed"]],
        violations=[k for k, r in rows.items() if r["physical"]],
        loss=sum(base[k]["hit"] and not r["hit"] for k, r in rows.items()),
        rescued=sum(not base[k]["hit"] and r["hit"] for k, r in rows.items()),
        picked=[choices[k] for k in FIT],
    )


def fit(data, traces):
    """Return the deployment rule and auditable scores in ascending field order.

    If all selectors exceed a baseline safety count, chosen is null, the
    deployed rule is base and all out-of-fold scores remain in the record.
    """
    _validate(data, traces)
    fixed = {name: _assess(data, dict.fromkeys(FIT, name)) for name in NAMES}

    def rank(row):
        safe = all(len(row[f]) <= len(fixed["base"][f]) for f in ("fail", "violations"))
        return safe, row["hits"], row["G"], -row["loss"]

    constant = max(NAMES, key=lambda name: rank(fixed[name]))
    cv = []
    for setting in SETTINGS:
        choices = {}
        for fold in range(FOLDS):
            train = [k for k in FIT if k % FOLDS != fold]
            rule = fit_model(data, traces, train, dict(setting), panel="adaptive17")
            choices.update({k: predict(rule, traces[k]) for k in FIT if k % FOLDS == fold})
        cv.append(dict(setting=dict(setting), **_assess(data, choices)))
    chosen = max(range(len(cv)), key=lambda i: rank(cv[i]))
    selection = dict(fit=list(FIT), cv=cv, constant=constant, fixed=fixed)
    if rank(cv[chosen])[0]:
        final = fit_model(data, traces, FIT, dict(SETTINGS[chosen]), panel="adaptive17")
    else:
        chosen = None
        final = dict(mode="base")
        selection["fallback"] = "NO_SAFE_OOF_SELECTOR"
    selection.update(chosen=chosen, train=_assess(data, {k: predict(final, traces[k]) for k in FIT}))
    return final, selection

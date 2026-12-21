"""Paired task statistics for the fixed-duration energy and Mach-reserve pilot.

Rates are fractions. Differences always mean arm minus base. The nominal
confidence intervals resample disturbance fields, retaining all targets and
both policies within a field. They do not cover variation across fit seeds.
"""
from collections import Counter, defaultdict
from math import isfinite
from random import Random
from statistics import fmean, quantiles

PANELS = ("fit", "low", "edge", "fresh")
COMPLETE = ("COMPLETED_HIT", "COMPLETED_MISS")
VIOLATION = "PHYSICAL_CONSTRAINT_VIOLATION"
REFUSAL = "CERTIFICATION_REJECTED"
OTHER = ("EXECUTION_REJECTED", "AERODYNAMIC_MODEL_DOMAIN_EXIT")
SEED = 20261221
DRAWS = 4096
MIN_FIELDS = 5


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _number(v):
    return type(v) in (int, float) and isfinite(v)


def _validate(r):
    _require(isinstance(r, dict) and r.get("panel") in PANELS, "invalid panel")
    arm = r.get("arm")
    _require(isinstance(arm, str) and arm.strip() and arm == arm.strip(), "invalid arm")
    for key in ("case_id", "scenario_id", "target_id"):
        v = r.get(key)
        _require(type(v) is int or (isinstance(v, str) and v.strip()), "invalid " + key)
    for key in ("G", "dD_km", "dV_mps", "wall_s", "t_end"):
        _require(_number(r.get(key)), "missing or nonfinite " + key)
    for key in ("n_switches", "oracle_attempts", "blocked"):
        v = r.get(key, 0 if key == "blocked" and arm == "base" else None)
        _require(type(v) is int and v >= 0, "invalid " + key)
    _require(arm != "base" or not r.get("blocked"), "base has extra margin blocks")
    _require(0 <= r["t_end"] <= 1200 and r["t_end"] % 3 == 0 and r["wall_s"] >= 0,
             "invalid execution clock")
    category = r.get("failure_category")
    _require(category in (*COMPLETE, VIOLATION, REFUSAL, *OTHER), "invalid scientific outcome")
    _require(r.get("hit") is (category == COMPLETE[0]), "hit/category mismatch")
    if category in COMPLETE:
        inside = abs(r["dD_km"]) <= 5 and abs(r["dV_mps"]) <= 25
        _require(r["t_end"] == 1200 and r["hit"] == inside, "inconsistent terminal outcome")
    _require("truth_min" in r and (r["truth_min"] is None or _number(r["truth_min"])),
             "missing or nonfinite Mach margin")
    if r["truth_min"] is not None and r["truth_min"] < -1e-7:
        _require(category == VIOLATION, "Mach violation missing from outcome")
    for key in ("demand_km", "demand_mps", "target_range_km", "target_speed_mps"):
        _require(key not in r or _number(r[key]), "nonfinite " + key)


def _intervals(pairs):
    """Paired percentile intervals for task means, including all failures."""
    fields = defaultdict(list)
    for x, b in pairs:
        fields[x["scenario_id"]].append((x["hit"] - b["hit"], x["G"] - b["G"]))
    n = len(fields)
    ci = dict(scenarios=n, ci_status="INSUFFICIENT_SCENARIOS", ci_seed=SEED, ci_draws=0,
              delta_hit_rate_ci95_low=None, delta_hit_rate_ci95_high=None,
              mean_delta_G_ci95_low=None, mean_delta_G_ci95_high=None)
    if n < MIN_FIELDS:
        return ci
    # Pre-aggregate scenario totals. Recompute the task denominator on each
    # draw because fields can have different numbers of targets.
    groups = [(len(g), sum(dh for dh, _ in g), sum(dg for _, dg in g)) for g in fields.values()]
    rng = Random(SEED)
    hits, returns = [], []
    for _ in range(DRAWS):
        count = h = 0
        score = 0.
        for size, dh, dg in rng.choices(groups, k=n):
            count += size
            h += dh
            score += dg
        hits.append(h / count)
        returns.append(score / count)
    ci.update(ci_status="PAIRED_SCENARIO_PERCENTILE", ci_draws=DRAWS)
    for key, samples in (("delta_hit_rate", hits), ("mean_delta_G", returns)):
        cuts = quantiles(samples, n=40, method="inclusive")
        ci[key + "_ci95_low"], ci[key + "_ci95_high"] = cuts[0], cuts[-1]
    return ci


def _summarize(panel, arm, group, base):
    _require(group.keys() == base.keys(), "different case sets")
    keys = sorted(base, key=lambda k: (type(k).__name__, k))
    pairs = [(group[k], base[k]) for k in keys]
    for x, b in pairs:
        for k in ("scenario_id", "target_id", "demand_km", "demand_mps",
                  "target_range_km", "target_speed_mps"):
            _require(x.get(k) == b.get(k), "unpaired " + k)
    n = len(pairs)
    counts = Counter(x["failure_category"] for x, _ in pairs)
    gains = sum(x["hit"] and not b["hit"] for x, b in pairs)
    losses = sum(b["hit"] and not x["hit"] for x, b in pairs)
    finished = [x for x, _ in pairs if x["failure_category"] in COMPLETE]
    both = [(x, b) for x, b in pairs if x["failure_category"] in COMPLETE
            and b["failure_category"] in COMPLETE]
    result = dict(
        panel=panel, arm=arm, n=n, hits=counts[COMPLETE[0]], hit_rate=counts[COMPLETE[0]] / n,
        gains=gains, losses=losses, net_hits=gains-losses, delta_hit_rate=(gains-losses) / n,
        mean_G=fmean(x["G"] for x, _ in pairs),
        mean_delta_G=fmean(x["G"]-b["G"] for x, b in pairs),
        completed=len(finished), paired_completed=len(both), completed_misses=counts[COMPLETE[1]],
        violation=counts[VIOLATION], certification_refusal=counts[REFUSAL],
        other_failure=sum(counts[k] for k in OTHER),
        execution_refusal=counts["EXECUTION_REJECTED"], domain_exit=counts["AERODYNAMIC_MODEL_DOMAIN_EXIT"],
        n_switches=sum(x["n_switches"] for x, _ in pairs),
        wall_s=sum(x["wall_s"] for x, _ in pairs),
        oracle_attempts=sum(x["oracle_attempts"] for x, _ in pairs),
        blocked=sum(x.get("blocked", 0) for x, _ in pairs),
        truth_min=min((x["truth_min"] for x, _ in pairs if x["truth_min"] is not None), default=None),
        **_intervals(pairs))
    for key in ("dD_km", "dV_mps"):
        result["mean_abs_" + key] = fmean(abs(x[key]) for x in finished) if finished else None
        result["paired_delta_abs_" + key] = (
            fmean(abs(x[key])-abs(b[key]) for x, b in both) if both else None)
    return result


def compare(rows):
    """Summarize each supplied panel separately, checking every arm against base."""
    _require(isinstance(rows, list) and rows, "empty or invalid input")
    panels = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        _validate(r)
        arm = panels[r["panel"]][r["arm"]]
        _require(r["case_id"] not in arm, "duplicate case")
        arm[r["case_id"]] = r
    result = []
    for panel in PANELS:
        if panel not in panels:
            continue
        arms = panels[panel]
        _require("base" in arms, "no base arm")
        base = arms["base"]
        _require(len({(x["scenario_id"], x["target_id"]) for x in base.values()}) == len(base),
                 "duplicate scenario/target")
        for name in sorted(arms, key=lambda a: (a != "base", a)):
            result.append(_summarize(panel, name, arms[name], base))
    return result

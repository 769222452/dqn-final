"""Validate raw evidence before drawing paired comparisons. No simulator imports."""
from __future__ import annotations
from collections import Counter
from itertools import zip_longest
import math
import statistics
import numpy as np

from .protocol import check

END = {"COMPLETED_HIT", "COMPLETED_MISS"}
FAIL = {"PHYSICAL_CONSTRAINT_VIOLATION", "CERTIFICATION_REJECTED", "EXECUTION_REJECTED",
        "AERODYNAMIC_MODEL_DOMAIN_EXIT"}


def validate_endpoint(row):
    kind = row["failure_category"]
    check(kind in END | FAIL, "unknown failure type")
    check(all(type(row[k]) in (float, int) and math.isfinite(row[k])
              for k in ("G", "t_end", "min_margin", "dD_km", "dV_mps", "wall_s")),
          "bad endpoint field")
    check(0 <= row["t_end"] <= 1200 and row["wall_s"] >= 0, "bad clock")
    hit = kind == "COMPLETED_HIT"
    check(row["hit"] is hit, "contradictory completion")
    check(row.get("exception") is None and not row.get("numerical_failure"), "invalid run")
    if kind in END:
        e1, e2 = abs(row["dD_km"])/5, abs(row["dV_mps"])/25
        check(hit == (max(e1, e2) <= 1) and row["t_end"] == 1200, "hit mismatch")
        expected = 1. if hit else -min(.5*math.log2(max(math.hypot(e1, e2), 1.)), 3.)
    else:
        expected = -4.
    check(math.isclose(row["G"], expected, abs_tol=1e-10), "reward mismatch")


def actual(leg):
    return [(x["t"],x["end"],x["committed"],x["certified_index"],x["certified_cl"],
             x["source"],x["target"],x["switches"]) for x in leg["execution"]]


def first_difference(a,b):
    for x,y in zip_longest(a,b):
        if x != y:
            return (x if x is not None else y)[0]
    return None


def compare(left, right):
    check(all(left[k] == right[k] for k in ("experiment","case","state_id","snapshot","policy")),
          "different paired state")
    a,b = left["row"], right["row"]
    start = left["plans"][0][0]
    check(start == right["plans"][0][0], "clock mismatch")
    t = first_difference(actual(left),actual(right))
    same_state_trace = left["states"] == right["states"]
    same_plan = left["plans"][0][1] == right["plans"][0][1]
    if same_plan:
        check(t is None and same_state_trace and a["G"] == b["G"] and a["hit"] == b["hit"],
              "identical plan has different results")
    dg = b["G"] - a["G"]
    return dict(delta_G=dg, sign="positive" if dg > 0 else "negative" if dg < 0 else "zero",
                rescued=b["hit"] and not a["hit"], lost=a["hit"] and not b["hit"],
                same_plan=same_plan, same_states=same_state_trace, same_execution=t is None,
                diff_s=None if t is None else t-start,
                timing="same" if t is None else "immediate" if t-start < 48 else "later",
                same_request=[x["action"] for x in left["requests"]] ==
                             [x["action"] for x in right["requests"]],
                delta_margin=b["min_margin"]-a["min_margin"],
                both_completed=all(r["failure_category"] in END for r in (a,b)))


def interval(values):
    x = np.array(values,dtype=float)
    if len(x) < 2:
        return None
    draws = np.random.default_rng(17).integers(len(x),size=(10000,len(x)))
    return np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()


def stats(rows, key):
    """Each panel row is a distinct scenario. Never pool multiple visits as cases."""
    check(len(set(r["scenario"] for r in rows)) == len(rows), "scenario not independent")
    valid = [r for r in rows if r["valid"] and key in r]
    base = "student" if key != "teacher_vs_keep" else "keep"
    new = "keep" if key == "keep_vs_student" else "teacher"
    d = [r[key] for r in valid]
    out = dict(expected=len(rows), evaluated=len(d),
               omitted=dict(Counter(r["status"] for r in rows if not r["valid"] or key not in r)))
    if not d:
        return out
    dg = [p["delta_G"] for p in d]
    dh = [int(p["rescued"])-int(p["lost"]) for p in d]
    out.update(mean=statistics.mean(dg), median=statistics.median(dg), ci=interval(dg),
               signs=dict(Counter(p["sign"] for p in d)),
               rescued=sum(p["rescued"] for p in d), lost=sum(p["lost"] for p in d),
               net=sum(dh), hit_delta_ci=interval(dh),
               same_plan=sum(p["same_plan"] for p in d), same_request=sum(p["same_request"] for p in d),
               same_states=sum(p["same_states"] for p in d),
               timing=dict(Counter(p["timing"] for p in d)),
               mean_margin_change=statistics.mean(p["delta_margin"] for p in d))
    both = [r for r in valid if r[key]["both_completed"]]
    out["paired_completions"] = len(both)
    for role in (base,new):
        vals = [r[role] for r in valid]
        out[role] = dict(hit=sum(x["hit"] for x in vals),
                         categories=dict(Counter(x["failure_category"] for x in vals)),
                         G=statistics.mean(x["G"] for x in vals),
                         min_margin=min(x["min_margin"] for x in vals),
                         range_mae=statistics.mean(abs(r[role]["dD_km"]) for r in both) if both else None,
                         speed_mae=statistics.mean(abs(r[role]["dV_mps"]) for r in both) if both else None)
    return out


def summarize(rows):
    result = {}
    for slot in ("initial","correction"):
        panel=[r for r in rows if r["slot"]==slot]
        result[slot]={}
        for group in ("all","history128","outside128","near","far","missing","control_success"):
            if group=="all":
                sample=panel
            elif group in ("history128","outside128"):
                sample=[r for r in panel if r["hard"] == (group=="history128")]
            else:
                sample=[r for r in panel if r["group"]==group]
            keys = ["teacher_vs_student"]
            if slot=="correction":
                keys.extend(["teacher_vs_keep","keep_vs_student"])
            result[slot][group] = {k:stats(sample,k) for k in keys}
    return result

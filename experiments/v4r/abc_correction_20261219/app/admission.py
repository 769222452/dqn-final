"""Compare two pre-audited models on one complete, fresh cohort.

The caller validates the original evidence and model identities. Here the
sampling unit is the scenario, with both outcomes kept together in each draw.
"""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np

_HIT, _MISS = "COMPLETED_HIT", "COMPLETED_MISS"
_FAILURES = (
    "PHYSICAL_CONSTRAINT_VIOLATION",
    "CERTIFICATION_REJECTED",
    "AERODYNAMIC_MODEL_DOMAIN_EXIT",
    "EXECUTION_REJECTED",
    "NUMERICAL_FAILURE",
    "OTHER_FAILURE",
)
_STRATA = {"0": "slot_0", "1": "slot_1"}


def _check_rule(rule):
    if type(rule) is not dict or set(rule) != {
        "min_net_hits",
        "confidence",
        "replicates",
        "bootstrap_seed",
    }:
        raise ValueError("unexpected admission rule")
    for key, floor in [("min_net_hits", 1), ("replicates", 2), ("bootstrap_seed", 0)]:
        if type(rule[key]) is not int or rule[key] < floor:
            raise ValueError(f"invalid {key}")
    if type(rule["confidence"]) is not float or not 0 < rule["confidence"] < 1:
        raise ValueError("invalid confidence")


def _index(records, manifest=None):
    if type(records) is not list or not records:
        raise ValueError("expected a nonempty record list")
    try:
        json.dumps(records, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("nonfinite or invalid evidence") from exc
    result, pairs = {}, {}
    for row in records:
        if type(row) is not dict:
            raise ValueError("invalid record")
        cid, sid = row.get("case_id"), row.get("scenario_id")
        if (
            type(cid) is not str
            or not cid.endswith(("_0", "_1"))
            or not cid[:-2].strip()
            or type(sid) is not str
            or not sid.strip()
            or cid in result
        ):
            raise ValueError("missing, invalid or duplicate identity")
        label = cid[-1]
        if row.get("stratum", label) not in (label, _STRATA[label]):
            raise ValueError(f"wrong stratum for {cid}")
        if manifest is not None:
            if (
                cid not in manifest
                or sid != manifest[cid]["scenario_id"]
                or ("scenario" in row and row["scenario"] != manifest[cid].get("scenario"))
            ):
                raise ValueError(f"case or scenario mismatch for {cid}")
            cat, reward = row.get("failure_category"), row.get("G")
            if type(cat) is not str or cat not in (_HIT, _MISS, *_FAILURES):
                raise ValueError(f"unknown or incomplete outcome for {cid}")
            failed = cat in _FAILURES
            physical = cat == "PHYSICAL_CONSTRAINT_VIOLATION"
            numerical = cat == "NUMERICAL_FAILURE"
            if (
                row.get("hit") is not (cat == _HIT)
                or type(reward) not in (int, float)
                or not math.isfinite(reward)
                or row.get("failed", failed) is not failed
                or row.get("total_failure", failed) is not failed
                or row.get("physical_violation", physical) is not physical
                or row.get("numerical_failure", numerical) is not numerical
                or row.get("feasible", not failed) is not (not failed)
            ):
                raise ValueError(f"inconsistent outcome for {cid}")
        else:
            group = pairs.setdefault(sid, {})
            if label in group or any(
                row.get("scenario") != peer.get("scenario") for peer in group.values()
            ):
                raise ValueError(f"inconsistent scenario pair {sid}")
            group[label] = row
        result[cid] = row
    if manifest is None:
        if any(set(group) != set(_STRATA) for group in pairs.values()):
            raise ValueError("expected one slot 0 and one slot 1 per scenario")
        return [pairs[sid][label] for sid in sorted(pairs) for label in "01"]
    if result.keys() != manifest.keys():
        raise ValueError("incomplete comparison")
    return [result[cid] for cid in manifest]


def _summary(rows):
    counts = Counter(r["failure_category"] for r in rows)
    return dict(
        n=len(rows),
        hits=counts[_HIT],
        hit_rate=counts[_HIT] / len(rows),
        mean_G=math.fsum(r["G"] for r in rows) / len(rows),
        failure_counts={cat: counts[cat] for cat in (_MISS, *_FAILURES)},
    )


def _bootstrap(diffs, rule):
    # Rows alternate slot 0, slot 1 in canonical scenario order. Resample each pair once
    # for both metrics and both models. Chunking bounds the index-array size.
    paired = diffs.reshape(-1, 2, 2).mean(axis=1)
    n = len(paired)
    rng = np.random.default_rng(rule["bootstrap_seed"])
    trials = np.empty((rule["replicates"], 2))
    for i in range(0, len(trials), 256):
        block = trials[i : i + 256]
        block[:] = paired[rng.integers(0, n, (len(block), n))].mean(axis=1)
    tail = (1 - rule["confidence"]) / 2
    return np.quantile(trials, [tail, 1 - tail], axis=0).T.tolist()


def compare(parent: list[dict], candidate: list[dict], cases: list[dict], *, rule: dict) -> dict:
    """Fail on malformed data. On valid data, return all reasons for retention."""
    _check_rule(rule)
    manifest = {r["case_id"]: r for r in _index(cases)}
    # A repeated target is allowed in a crossed *fit* block only. Such rows
    # would violate the independence of the gate's scenario bootstrap.
    if any("target" in r for r in cases):
        points = set()
        for r in cases:
            t = r.get("target") or {}
            xy = (t.get("range_km"), t.get("speed_mps"))
            if (
                any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)
                or xy in points
                or "cross_group_id" in r
            ):
                raise ValueError("missing or repeated target on the admission panel")
            points.add(xy)
    old, new = _index(parent, manifest), _index(candidate, manifest)
    a, b = _summary(old), _summary(new)
    for rows, metrics in ((old, a), (new, b)):
        metrics["by_stratum"] = {s: _summary(rows[i::2]) for i, s in enumerate("01")}
    diffs = np.array(
        [(y["hit"] - x["hit"], y["G"] - x["G"]) for x, y in zip(old, new, strict=True)], dtype=float
    )
    if not np.isfinite(diffs).all():
        raise ValueError("nonfinite paired difference")
    hit_ci, reward_ci = _bootstrap(diffs, rule)
    gains, losses = (int((diffs[:, 0] == v).sum()) for v in (1, -1))
    reasons = []
    if len(manifest) < 4:
        reasons.append("INSUFFICIENT_CLUSTERS")
    if gains - losses < rule["min_net_hits"]:
        reasons.append("INSUFFICIENT_NET_HITS")
    if b["mean_G"] <= a["mean_G"]:
        reasons.append("NO_REWARD_GAIN")
    if hit_ci[0] <= 0:
        reasons.append("HIT_CI_NOT_POSITIVE")
    if reward_ci[0] <= 0:
        reasons.append("REWARD_CI_NOT_POSITIVE")
    for s in "01":
        if b["by_stratum"][s]["hits"] < a["by_stratum"][s]["hits"]:
            reasons.append(f"{s}_HITS_DECREASED")
    for cat in _FAILURES:
        if b["failure_counts"][cat] > a["failure_counts"][cat]:
            reasons.append(f"{cat}_INCREASED")
    decision = dict(
        accepted=not reasons,
        reasons=reasons,
        rule=rule.copy(),
        clusters=len(old) // 2,
        parent=a,
        candidate=b,
        gains=gains,
        losses=losses,
        net_hits=gains - losses,
        delta_hit=(gains - losses) / len(old),
        delta_G=b["mean_G"] - a["mean_G"],
        hit_ci=hit_ci,
        G_ci=reward_ci,
    )
    json.dumps(decision, allow_nan=False)
    return decision

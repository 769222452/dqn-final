"""Small offline checks without simulations or access to real datasets."""

import json
from copy import deepcopy

import pytest

from experiments.v4r.paired_admission_20261216.diagnostics import (
    crossed_panel,
    latency,
    persistence,
    summarize_labels,
)

HIT = "COMPLETED_HIT"
MISS = "COMPLETED_MISS"
REJECT = "CERTIFICATION_REJECTED"
CASES = [dict(case_id=f"case_{i}_{s}", scenario_id=f"scenario_{i}") for i in range(2) for s in "FM"]


def _generation(*categories):
    return [
        dict(case, hit=cat == HIT, failure_category=cat)
        for case, cat in zip(CASES, categories, strict=True)
    ]


def _visits():
    records = _generation(HIT, REJECT, MISS, MISS)
    labels = [
        ["ACCEPTED_IMPROVEMENT", "FEASIBLE_HOLD", "FAILED_HOLD", "ACCEPTED_IMPROVEMENT"],
        ["ACCEPTED_IMPROVEMENT", "NOMINAL_CANDIDATE_ONLY", "CLIPPED_TARGET_REJECTED"],
        ["FEASIBLE_HOLD"],
        [],
    ]
    return [
        dict(row, fold="fit" if i < 2 else "holdout", statuses=labels[i])
        for i, row in enumerate(records)
    ]


def test_corrective_denominator_and_status_breakdown():
    visits = _visits()
    before = deepcopy(visits)
    result = summarize_labels(visits)
    assert visits == before
    assert result["raw_labels"] == 8 and result["eligible_labels"] == 4
    assert result["visits"] == 4 and result["short_visits"] == 2
    assert result["eligible_initial"] == result["eligible_corrections"] == 2
    assert result["raw_corrections"] == 5 and result["correction_coverage"] == 0.4
    assert result["zero_usable_corrections"] == 3
    assert result["by_fold"]["holdout"]["correction_coverage"] is None
    failed = result["by_fold"]["fit"]["by_stratum"]["M"]["by_outcome"][REJECT]
    assert failed["visits"] == 1 and failed["zero_usable_corrections"] == 1
    assert failed["excluded_statuses"] == {"NOMINAL_CANDIDATE_ONLY": 1, "CLIPPED_TARGET_REJECTED": 1}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    "changes",
    [
        dict(case_id="case_0_F"),
        dict(case_id="case_1_X"),
        dict(fold="invalid"),
        dict(fold="holdout"),
        dict(statuses=["UNRECOGNIZED"]),
        dict(statuses="FEASIBLE_HOLD"),
        dict(hit=True),
    ],
)
def test_invalid_collection(changes):
    visits = _visits()
    visits[1].update(changes)
    with pytest.raises(ValueError):
        summarize_labels(visits)


def test_pairing_and_failure_overlap_count_distinct_cases():
    first = _generation(HIT, REJECT, MISS, HIT)
    later = _generation(HIT, MISS, HIT, MISS)
    history = [first, later[::-1], later]
    d = persistence(history, CASES)
    assert d["diagnostic_only"] and d["generations"] == 3 and d["scenarios"] == 2
    assert (d["always"], d["never"], d["mixed"]) == (1, 1, 2)
    assert d["by_stratum"]["M"] == dict(n=2, always=0, never=1, mixed=1)
    assert d["never_case_ids"] == ["case_0_M"]
    assert d["never_failure_overlap"][MISS] == {REJECT: 1, MISS: 1}
    assert d["adjacent"][0] == dict(generation=2, rescued=1, lost=1, kept=1, neither=1, net=0)
    assert d["adjacent"][1]["kept"] == d["adjacent"][1]["neither"] == 2
    assert json.loads(json.dumps(d, allow_nan=False)) == d


@pytest.mark.parametrize(
    "changes",
    [
        dict(case_id="case_0_M"),
        dict(case_id="outside_F"),
        dict(scenario_id="scenario_1"),
        dict(failure_category="INCOMPLETE"),
        dict(hit=False),
        dict(hit=1),
        dict(stratum="M"),
        dict(G=float("nan")),
        dict(scenario={"seed": 43}),
        dict(physical_violation=True),
    ],
)
def test_invalid_generation(changes):
    records = _generation(HIT, REJECT, MISS, HIT)
    records[0].update(changes)
    with pytest.raises(ValueError):
        persistence([records], CASES)


def test_reject_partial_or_duplicate_manifest_and_partial_last_generation():
    records = _generation(HIT, HIT, MISS, MISS)
    for history, cases in [
        ([], CASES),
        ([records, records[:-1]], CASES),
        ([records], CASES + CASES),
        ([records[:-1]], CASES[:-1]),
        ([records + records], CASES),
    ]:
        with pytest.raises(ValueError):
            persistence(history, cases)


def test_descriptive_failures_are_distinct_and_stay_in_denominator():
    rows = _generation("NUMERICAL_FAILURE", "OTHER_FAILURE", "EXECUTION_REJECTED", MISS)
    counts = persistence([rows], CASES)
    assert counts["never"] == 4 and counts["always"] == 0
    assert len(counts["never_failure_overlap"]) == 4
    changed = deepcopy(CASES)
    changed[1]["scenario"] = {"seed": 22}
    with pytest.raises(ValueError):
        persistence([rows], changed)


def test_latency_preserves_all_failures():
    rows = [dict(wall_s=1.0, failure_category=HIT) for _ in range(99)]
    rows.append(dict(wall_s=99.0, failure_category=REJECT))
    summary = latency(rows)
    assert summary["p50"] == summary["p95"] == 1.0
    assert summary["slowest_fraction"] == 0.5 and summary["slowest_outcomes"] == {REJECT: 1}
    for bad in (float("nan"), float("inf"), -1, True):
        with pytest.raises(ValueError):
            latency([dict(wall_s=bad, failure_category=MISS)])


def test_diagnostic_panel_is_blind_full_factorial_and_frozen():
    targets = ["A", "B", "C", "D"]
    disturbances = ["x", "y", "z", "w"]
    rule = dict(n_targets=2, n_disturbances=3, seed=11, excluded_ids=["old", "test"])
    design = crossed_panel(targets, disturbances, **rule)
    assert design["diagnostic_only"] and design["n_pairs"] == 6
    assert design == crossed_panel(targets[::-1], disturbances[::-1], **rule)
    keys = {(row["target_id"], row["disturbance_id"]) for row in design["pairs"]}
    x = {t for t, _ in keys}
    y = {d for _, d in keys}
    assert (len(x), len(y)) == (2, 3)
    assert keys == {(t, d) for t in x for d in y}
    for invalid in [
        targets + ["old"],
        targets + ["test"],
        targets + ["w"],
        targets + ["A"],
        [{"case_id": "B", "hit": False}],
        [],
        ["A"],
    ]:
        with pytest.raises(ValueError):
            crossed_panel(invalid, disturbances, **rule)

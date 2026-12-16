"""Model decisions on synthetic paired statistics only."""

import json

import pytest

from experiments.v4r.paired_admission_20261216.admission import compare

RULE = dict(min_net_hits=1, confidence=0.95, replicates=500, bootstrap_seed=20261210)


def cohort(n=20):
    cases = [dict(case_id=f"c{i}_{s}", scenario_id=str(i)) for i in range(n) for s in "FM"]
    old = [dict(c, hit=False, G=0.0, failure_category="COMPLETED_MISS") for c in cases]
    new = [dict(c, hit=True, G=1.0, failure_category="COMPLETED_HIT") for c in cases]
    return old, new, cases


def test_positive_reproducible_on_unordered_inputs():
    old, new, cases = cohort()
    decision = compare(old, new, cases, rule=RULE)
    assert decision == compare(old[::-1], new, cases[::-1], rule=RULE)
    assert decision["accepted"] and not decision["reasons"]
    assert decision["gains"] == decision["net_hits"] == 40 and decision["losses"] == 0
    assert decision["candidate"]["by_stratum"]["F"]["hits"] == 20
    assert decision["clusters"] == 20 and decision["hit_ci"] == decision["G_ci"] == [1.0, 1.0]
    assert json.loads(json.dumps(decision, allow_nan=False)) == decision


def test_gate_rejects_repeated_coordinates_even_when_ids_differ():
    a, b, cases = cohort()
    for i, c in enumerate(cases):
        c["target"] = {"range_km": i // 2, "speed_mps": 30}
    with pytest.raises(ValueError, match="repeated target"):
        compare(a, b, cases, rule=RULE)


def test_paired_bootstrap_draws_whole_scenarios():
    old, new, cases = cohort()
    # Every cluster has one successful candidate. Independent row sampling
    # would yield a dispersed proportion instead of exactly one half.
    new[::2] = old[::2]
    result = compare(old, new, cases, rule=RULE)
    assert result["hit_ci"] == result["G_ci"] == [0.5, 0.5]
    assert not compare(old, new, cases, rule=dict(RULE, min_net_hits=21))["accepted"]


def test_requires_evidence_for_both_improvements():
    old, new, cases = cohort()
    sparse = new[:2] + old[2:]
    result = compare(old, sparse, cases, rule=RULE)
    assert result["delta_hit"] > 0 and result["delta_G"] > 0
    assert {"HIT_CI_NOT_POSITIVE", "REWARD_CI_NOT_POSITIVE"} <= set(result["reasons"])
    assert not result["accepted"]
    assert "NO_REWARD_GAIN" in compare(old, [dict(r, G=-1.0) for r in new], cases, rule=RULE)["reasons"]
    assert not compare(old, old, cases, rule=RULE)["accepted"]
    assert not compare(*cohort(1), rule=RULE)["accepted"]


def test_overall_gain_cannot_hide_stratum_regression():
    old, new, cases = cohort()
    new[::2], old[0] = old[::2], new[0]
    result = compare(old, new, cases, rule=RULE)
    assert result["gains"] == 20 and result["losses"] == 1
    assert result["reasons"] == ["F_HITS_DECREASED"]
    assert not result["accepted"]


@pytest.mark.parametrize(
    "category",
    [
        "PHYSICAL_CONSTRAINT_VIOLATION",
        "CERTIFICATION_REJECTED",
        "EXECUTION_REJECTED",
        "AERODYNAMIC_MODEL_DOMAIN_EXIT",
        "NUMERICAL_FAILURE",
        "OTHER_FAILURE",
    ],
)
def test_increased_failure_count_vetoes_positive_gain(category):
    old, new, cases = cohort()
    new[0] = dict(old[0], failure_category=category, G=-2.0)
    result = compare(old, new, cases, rule=RULE)
    assert result["reasons"] == [category + "_INCREASED"]
    assert result["candidate"]["failure_counts"][category] == 1
    assert result["candidate"]["n"] == 40 and result["candidate"]["mean_G"] == 37 / 40
    assert not result["accepted"]


@pytest.mark.parametrize(
    "change",
    [
        dict(G=float("inf")),
        dict(G=float("nan")),
        dict(G=True),
        dict(hit=1),
        dict(hit=False),
        dict(failure_category="INCOMPLETE"),
        dict(failed=True),
        dict(total_failure=True),
        dict(physical_violation=True),
        dict(numerical_failure=True),
        dict(scenario={"seed": 33}),
        dict(scenario_id="wrong"),
        dict(stratum="M"),
        dict(case_id="extra_F"),
    ],
)
def test_inconsistent_or_invalid_rows(change):
    old, new, cases = cohort()
    new[0].update(change)
    with pytest.raises(ValueError):
        compare(old, new, cases, rule=RULE)


def test_cohort_exactness():
    old, new, cases = cohort()
    for partial in [
        (old, new[:-1], cases),
        (old[:-2], new[:-2], cases),
        (old + old[:1], new, cases),
        (old, new, cases + cases[:1]),
        (old[1:], new[1:], cases[1:]),
        ([], [], []),
    ]:
        with pytest.raises(ValueError):
            compare(*partial, rule=RULE)
    cases[0]["scenario"] = {"seed": 0}
    with pytest.raises(ValueError):
        compare(old, new, cases, rule=RULE)


@pytest.mark.parametrize(
    "change",
    [
        dict(min_net_hits=0),
        dict(confidence=float("nan")),
        dict(confidence=1),
        dict(replicates=False),
        dict(bootstrap_seed=-1),
        dict(confidenc=0.5),
    ],
)
def test_invalid_rule(change):
    with pytest.raises(ValueError):
        compare(*cohort(), rule=dict(RULE, **change))

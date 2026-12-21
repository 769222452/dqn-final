"""Synthetic paired receipts only. No simulator imports or model fitting."""
import json

import pytest

from energy_compare import compare


def row(arm, i, category="COMPLETED_HIT", **values):
    completed = category.startswith("COMPLETED")
    hit = category == "COMPLETED_HIT"
    item = dict(panel="fit", case_id=str(i), scenario_id=i//2, target_id=i % 2, arm=arm,
                hit=hit, failure_category=category, t_end=1200 if completed else 360,
                G=1. if hit else (-.5 if completed else -4.),
                dD_km=-5 if hit else (6 if completed else 1234), dV_mps=25 if hit else -4.,
                n_switches=3, oracle_attempts=2, wall_s=3., truth_min=.001)
    if arm != "base":
        item["blocked"] = 0
    item.update(values)
    return item


def test_all_failures_in_denominator_terminal_subset_and_pairing():
    rows = [row("base", 0), row("base", 1, "COMPLETED_MISS"),
            row("base", 2, "CERTIFICATION_REJECTED"), row("base", 3),
            row("joint", 0, "CERTIFICATION_REJECTED", blocked=3),
            row("joint", 1), row("joint", 2, "COMPLETED_MISS", dD_km=8),
            row("joint", 3, "PHYSICAL_CONSTRAINT_VIOLATION", truth_min=-.0002)]
    base, joint = compare(rows[::-1])
    assert base["hits"] == 2 and base["net_hits"] == 0
    assert (joint["n"], joint["completed"], joint["paired_completed"]) == (4, 2, 1)
    assert (joint["gains"], joint["losses"], joint["net_hits"]) == (1, 2, -1)
    assert joint["hit_rate"] == .25 and joint["delta_hit_rate"] == -.25
    assert joint["mean_G"] == -1.875 and joint["mean_delta_G"] == -1.25
    assert joint["mean_abs_dD_km"] == 6.5 and joint["mean_abs_dV_mps"] == 14.5
    assert joint["paired_delta_abs_dD_km"] == -1 and joint["paired_delta_abs_dV_mps"] == 21
    assert joint["certification_refusal"] == joint["violation"] == joint["completed_misses"] == 1
    assert joint["blocked"] == 3 and joint["truth_min"] == -.0002
    assert joint["scenarios"] == 2 and joint["ci_status"] == "INSUFFICIENT_SCENARIOS"
    assert joint["delta_hit_rate_ci95_high"] is None and joint["ci_draws"] == 0
    json.dumps(joint, allow_nan=False)


def test_rejection_is_not_a_terminal_error_even_at_end_time():
    rows = [row("base", 0, "EXECUTION_REJECTED", truth_min=None),
            row("margin", 0, "PHYSICAL_CONSTRAINT_VIOLATION", truth_min=.001, t_end=1200)]
    base, margin = compare(rows)
    assert base["other_failure"] == 1 and base["truth_min"] is None
    assert margin["violation"] == 1 and margin["paired_completed"] == 0
    assert margin["mean_abs_dV_mps"] is None and margin["paired_delta_abs_dD_km"] is None


def test_scenario_bootstrap_pairs_whole_fields_and_keeps_panels_separate():
    # Opposite effects on two targets cancel within every field. A bootstrap
    # of individual flights, or independent draws by arm, can break pairing.
    rows = []
    for i in range(10):
        a, b = "COMPLETED_HIT", "COMPLETED_MISS"
        if i % 2:
            a, b = b, a
        rows.extend([row("base", i, a), row("energy", i, b)])
    rows.append(row("base", 1, panel="low"))
    assert compare(rows) == compare(rows[::-1])
    _, stats, small = compare(rows)
    assert stats["scenarios"] == 5 and stats["ci_draws"] > 0
    assert stats["delta_hit_rate_ci95_low"] == stats["delta_hit_rate_ci95_high"] == 0.
    assert stats["mean_delta_G_ci95_low"] == stats["mean_delta_G_ci95_high"] == 0.
    assert small["n"] == 1 and small["ci_draws"] == 0


@pytest.mark.parametrize("change", [
    dict(hit=False), dict(hit=1), dict(failure_category="ENGINEERING_EXCEPTION"),
    dict(failure_category="INCOMPLETE"), dict(t_end=1197), dict(dD_km=5.001),
    dict(dV_mps=-25.001), dict(G=float("nan")), dict(wall_s=float("inf")),
    dict(blocked=-1), dict(oracle_attempts=True), dict(truth_min=-.001),
    dict(truth_min=float("nan")), dict(scenario_id=2), dict(target_id=2),
    dict(demand_km=2050.), dict(case_id="another"), dict(arm=" "),
])
def test_prevent_invalid_or_misaligned_evidence(change):
    with pytest.raises(ValueError):
        compare([row("base", 0), dict(row("brake", 0), **change)])


def test_reject_duplicate_or_missing_pairs():
    x, y = row("base", 0), row("brake", 0)
    missing = dict(y)
    del missing["blocked"]
    for rows in ([], [y], [x, x], [x, y, y], [x, missing], [x, y, row("base", 1)],
                 [x, dict(x, case_id="same-pair")]):
        with pytest.raises(ValueError):
            compare(rows)

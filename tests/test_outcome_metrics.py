"""Synthetic paired labels only."""
import json

import numpy as np
import pytest

from experiments.v4r.paired_outcome_study.metrics import compare_panel


def matrix(*values):
    return np.repeat(np.array(values, dtype=float)[:, None], 6, axis=1)


def test_direction_and_relative_hold_error_share_the_same_change_rows():
    summary, rows = compare_panel(
        ["A"] * 4, ["S"] * 4, {"A": "g"}, matrix(.75, .25, .75, .5),
        matrix(.75, .75, .5, .25), matrix(.75, .25, .75, .5),
    )
    r, = rows
    assert (r["n_rows"], r["n_change"], r["n_hold"], r["n_direction"]) == (4, 3, 1, 2)
    assert (r["baseline_zero_on_change"], r["balanced_zero_on_change"]) == (1, 0)
    assert r["baseline_change_relative_mse"] == pytest.approx(5 / 3)
    assert r["baseline_change_cosine"] == pytest.approx(0)
    assert r["baseline_change_direction_rate"] == 0.5
    assert r["balanced_change_cosine"] == pytest.approx(1)
    assert r["balanced_change_direction_rate"] == 1.
    assert r["baseline_change_amplitude_ratio"] == pytest.approx(np.sqrt(2 / 3))
    assert r["baseline_hold_rms"] == .25 and r["balanced_hold_rms"] == 0.
    assert summary["overall"]["metrics"]["mse"]["ci95"] is None
    json.dumps((summary, rows), allow_nan=False)


def test_no_change_or_no_prediction_is_not_imputed_as_zero_error_or_direction():
    summary, rows = compare_panel(
        ["A", "B"], ["S", "S"], {"A": "same", "B": "different"},
        matrix(.5, .75), matrix(.5, .5), matrix(.5, .75),
    )
    assert rows[0]["baseline_change_relative_mse"] is None
    assert rows[1]["baseline_change_relative_mse"] == 1.
    assert rows[1]["balanced_hold_rms"] is None
    assert rows[1]["balanced_change_cosine"] is None
    assert summary["overall"]["metrics"]["change_cosine"]["n_cases"] == 0
    assert summary["groups"]["same"]["metrics"]["change_mse"]["delta"] is None
    assert summary["groups"]["different"]["metrics"]["change_cosine"]["n_scenarios"] == 0
    json.dumps((summary, rows), allow_nan=False)


def test_cluster_pairing_keeps_both_cases_and_all_visits_together():
    # S1 has opposite case effects with very different visit counts. S2 has
    # one case with zero effect. A row-level bootstrap would not give [0,0].
    cases = ["A"] * 5 + ["B", "C"]
    scenarios = ["S1"] * 6 + ["S2"]
    groups = {"A": "near", "B": "far", "C": "far"}
    y = matrix(*([.5] * 7))
    a = matrix(*([0.] * 5 + [.5, .5]))
    b = matrix(*([.5] * 5 + [0., .5]))
    first = compare_panel(cases, scenarios, groups, y, a, b)
    overall = first[0]["overall"]
    metric = overall["metrics"]["mse"]
    assert metric["n_cases"] == 3 and metric["n_scenarios"] == 2
    assert metric["baseline"] == metric["balanced"] == .0625
    assert metric["ci95"] == [0., 0.]
    assert overall["pooled_label_mse"]["baseline"] == pytest.approx(1.25 / 7)
    assert first[0]["groups"]["far"]["metrics"]["mse"]["delta"] == .125
    assert first == compare_panel(cases[::-1], scenarios[::-1], groups, y[::-1], a[::-1], b[::-1])


@pytest.mark.parametrize("val", [float("nan"), float("inf"), -0.1, 1.1])
def test_reject_nonfinite_and_out_of_bounds(val):
    with pytest.raises(ValueError):
        compare_panel(["A"], ["S"], {"A": "g"}, matrix(val), matrix(.5), matrix(.5))


def test_reject_bad_panel_join_and_missing_group():
    x = matrix(.5, .5)
    for cases, ids, groups in [
        (["A", "A"], ["S1", "S2"], {"A": "g"}),
        (["A", "B"], ["S1"], {"A": "g", "B": "g"}),
        (["A", "B"], ["S1", "S2"], {"A": "g"}),
    ]:
        with pytest.raises(ValueError):
            compare_panel(cases, ids, groups, x, x, x)
    with pytest.raises(ValueError):
        compare_panel(["A", "A"], ["S", "S"], {"A": "g"}, x[:, :5], x, x)

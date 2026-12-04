"""Analysis-only tests; no physical flight or training is run."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.conference_300s_retrain import report as R


@pytest.fixture
def evidence(tmp_path):
    scenarios = {"nominal": {"scenario_id": "nominal", "offset_h_m": 0., "offset_V_mps": 0.},
                 "test": [{"scenario_id": f"new_{k:02d}", "offset_h_m": float(k+1), "offset_V_mps": 1.} for k in range(40)]}
    scenario_path = tmp_path / "scenarios.json"
    R.write_json(scenario_path, scenarios)
    cases = []
    for mode, seed in R.methods():
        for s in [scenarios["nominal"], *scenarios["test"]]:
            # A huge nominal gain must never contaminate the test effect.
            gain = (10000. if s["scenario_id"] == "nominal" else 2.) if seed is not None else 0.
            gain += 3. if mode == "morph" else 0.
            cases.append({"mode": mode, "seed": seed, "method": "constant" if seed is None else "learned",
                          "scenario": s, "range_km": 2000.+gain, "G": 1.+gain/1000., "t_end_s": 300.,
                          "category": "COMPLETE", "completed": True, "stop": "DONE", "terminal_outcome": "SUCCESS",
                          "fixed_geometry_verified": True, "geometry_changes": mode == "morph", "wall_s": 10.})
    R.write_json(tmp_path / "GENERALIZATION.json", {"expected": 656, "recorded": 656, "cases": list(reversed(cases)),
                                                   "selection_used_test_results": False})
    return tmp_path, scenario_path, cases


def matrix(evidence):
    out, scenario_path, _ = evidence
    return R.case_matrix(out, R.scenarios_from(scenario_path))


def replace_cases(evidence, cases):
    R.write_json(evidence[0] / "GENERALIZATION.json", {"expected": 656, "recorded": len(cases), "cases": cases,
                                                      "selection_used_test_results": False})


def test_paired_by_identity_not_order_and_nominal_is_separate(evidence):
    rows = matrix(evidence)
    pairs, differences = R.paired_statistics(rows, n_resamples=100)
    assert len(rows) == 656 and len(pairs) == 22 and len(differences) == 880
    assert all(r["expected_pairs"] == r["recorded_pairs"] == 40 for r in pairs)
    for r in pairs:
        expected = 2. if r["comparison"] == "learned_minus_constant" else 3.
        assert r["range_km_mean_difference"] == r["range_km_ci95_low"] == r["range_km_ci95_high"] == expected
    assert all(r["scenario_id"] != "nominal" for r in differences)
    assert len(R.method_summary(rows)) == 32


def test_failure_is_included_in_range_and_completion(evidence):
    cases = deepcopy(evidence[2])
    target = next(c for c in cases if c["mode"] == "morph" and c["seed"] == 17 and c["scenario"]["scenario_id"] == "new_00")
    target.update(completed=False, category="CERTIFICATION_REFUSED", stop="NEXT_STATE_NOT_CERTIFIED",
                  terminal_outcome="INCOMPLETE", t_end_s=300., range_km=100.)
    replace_cases(evidence, cases)
    rows = matrix(evidence)
    r = next(x for x in R.method_summary(rows) if x["method_id"] == "morph_s17" and x["split"] == "test")
    assert r["completed"] == 39 and r["failed_recorded"] == 1 and r["recorded"] == 40
    assert r["range_mean_km"] == pytest.approx((39*2005.+100.)/40)
    pairs, _ = R.paired_statistics(rows, n_resamples=100)
    p = next(p for p in pairs if p["method_a"] == "morph_s17" and p["comparison"] == "learned_minus_constant")
    assert p["completed_mean_difference"] == pytest.approx(-1/40)
    assert p["range_km_mean_difference"] < 0.


def test_missing_case_kept_and_pair_coverage_explicit(evidence):
    cases = [c for c in evidence[2] if not (c["mode"] == "fixed" and c["seed"] == 23 and c["scenario"]["scenario_id"] == "new_03")]
    replace_cases(evidence, cases)
    rows = matrix(evidence)
    assert len(rows) == 656 and sum(x["record_status"] == "MISSING" for x in rows) == 1
    pairs, _ = R.paired_statistics(rows, n_resamples=100)
    p = next(p for p in pairs if p["method_a"] == "fixed_s23")
    assert p["recorded_pairs"] == 39 and p["coverage_complete"] is False


@pytest.mark.parametrize("mutation, message", [("duplicate", "Duplicate evaluation"), ("identity", "Scenario identity"),
                                                ("completion", "Invalid completion"), ("fixed", "Fixed geometry")])
def test_rejects_corrupt_evidence(evidence, mutation, message):
    cases = deepcopy(evidence[2])
    if mutation == "duplicate": cases.append(deepcopy(cases[0]))
    if mutation == "identity": cases[0]["scenario"]["offset_h_m"] = 999.
    if mutation == "completion": cases[0]["t_end_s"] = 1200.
    if mutation == "fixed": cases[0]["fixed_geometry_verified"] = False
    replace_cases(evidence, cases)
    with pytest.raises(ValueError, match=message):
        matrix(evidence)


def test_partial_scan_keeps_engineering_error(evidence):
    out, _, cases = evidence
    (out / "GENERALIZATION.json").unlink()
    p = out / "evaluation" / "fixed_constant" / "nominal"
    p.mkdir(parents=True)
    R.write_json(p / "summary.json", cases[0])
    err = out / "evaluation" / "morph_s17" / "new_00"
    err.mkdir(parents=True)
    R.write_json(err / "error.json", {"traceback": "test failure"})
    rows = matrix(evidence)
    assert sum(x["record_status"] == "RECORDED" for x in rows) == 1
    assert sum(x["record_status"] == "ENGINEERING_ERROR" for x in rows) == 1
    assert sum(x["record_status"] == "MISSING" for x in rows) == 654


def test_training_history_uses_accepted_state_not_best_rejected_candidate(tmp_path):
    folder = tmp_path / "train" / "fixed_s17"
    folder.mkdir(parents=True)
    state = {"iteration": 2, "G": 1.1, "history": [
        {"iteration": 0, "G_before": 1., "accepted": True, "wall_s": {"total": 10.}},
        {"iteration": 1, "G_before": 1.1, "accepted": False, "wall_s": {"total": 20.}}]}
    R.write_json(folder / "state.json", state)
    R.write_json(folder / "TRAIN_COMPLETE.json", {"state_sha256": R.sha(folder / "state.json"), "reason": "stop", "invocation_wall_s": 22.})
    summary, history = R.training_rows(tmp_path)
    assert len(summary) == 14 and len(history) == 2
    assert [r["G_after"] for r in history] == [1.1, 1.1]
    assert summary[0]["recorded_iteration_wall_s_sum"] == 30.
    assert summary[0]["last_invocation_wall_s"] == 22.
    state["G"] = 9.
    R.write_json(folder / "state.json", state)
    with pytest.raises(ValueError, match="hash mismatch"):
        R.training_rows(tmp_path)


def test_report_artifacts_and_full_seed_matrix(evidence):
    out, scenario_path, _ = evidence
    result = R.generate(out, scenario_path, make_plots=False)
    assert result["status"] == "PARTIAL"  # Evaluation exists but training evidence is missing.
    assert len(result["training"]) == 14 and result["recorded"] == 656
    for name in ("REPORT_ZH.md", "REPORT_SUMMARY.json", "REPORT_INPUTS.json", "cases.csv", "paired_cases.csv",
                 "paired_statistics.csv", "training_summary.csv", "training_history.csv"):
        assert (out / "report" / name).exists()
    text = (out / "report" / "REPORT_ZH.md").read_text(encoding="utf-8")
    assert "名义初态（独立列示）" in text and "morph_s101" in text


def test_plot_outputs(evidence):
    out, _, _ = evidence
    rows = matrix(evidence)
    pairs, _ = R.paired_statistics(rows, n_resamples=100)
    info = R.figures(out, R.method_summary(rows), pairs, [])
    assert info["font"]
    for stem in ("seed_range_difference", "completion_by_seed", "training_curves"):
        for suffix in ("png", "pdf"):
            assert (out / (stem + "." + suffix)).stat().st_size > 1000

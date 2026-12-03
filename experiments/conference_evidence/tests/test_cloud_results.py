"""Synthetic cloud outputs: missing cases, early stops, identity and pairing."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloud_results import _exact_boundary, _pairs, aggregate, write_report
from run_experiment import make_plan


def _steps(end):
    rows = []
    for t in range(0, end, 3):
        start = [40000., 2400., -.01, t * 1000.]
        finish = [40000., 2400., -.01, (t+3) * 1000.]
        c0 = dict(t=float(t), x=start, source=1262, target=1262, fraction=1., rate=0.)
        c1 = dict(t=float(t+3), x=finish, source=1262, target=1262, fraction=1., rate=0.)
        rows.append(dict(t_start_s=float(t), t_end_s=float(t+3), pre_context=c0, post_context=c1,
                         range_m=finish[3], transition_started=False, plant={"alpha": [.05]*6},
                         quantities_start=[[10000., 100., 1., 6., .03, .003, 100., 1000.]]*6,
                         action=1, requested_action=1, channel="FAST_APPROXIMATE"))
    return rows


def test_exact_boundary_uses_post_state_and_rejects_extrapolation():
    steps = _steps(90)
    a = _exact_boundary(steps, {"t_end_s": 90}, 90)
    assert a["status"] == "STATE_RECORDED"
    assert a["state"][3] == 90000
    assert _exact_boundary(steps, {"t_end_s": 90}, 300)["range_km"] is None


def test_historical_stale_post_context_is_not_an_end_state():
    steps = _steps(90)
    for row in steps:
        row["post_context"] = dict(row["pre_context"])
    at_90 = _exact_boundary(steps, {"t_end_s": 90, "range_km": 90}, 90)
    assert at_90["status"] == "RANGE_ONLY" and at_90["state"] is None
    steps[-1]["state_end"] = [40000., 2400., -.01, 90000.]
    at_90 = _exact_boundary(steps, {"t_end_s": 90, "range_km": 90}, 90)
    assert at_90["status"] == "STATE_RECORDED" and at_90["state"][3] == 90000.


def test_missing_cases_remain_in_denominator(tmp_path):
    plan = make_plan("pilot")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    report, tables = aggregate(plan_path, tmp_path / "runs")
    assert report["expected_cases"] == 5 and report["recorded_cases"] == 0
    assert all(r["record_status"] == "NOT_EXECUTED" for r in report["cases"])
    assert all(x["n_valid"] == 0 for x in report["contrast_summary"])
    out = tmp_path / "analysis"
    write_report(report, tables, out)
    assert (out / "CLOUD_EVIDENCE.json").exists()
    assert (out / "case_outcomes.pdf").exists()
    assert len((out / "cases.csv").read_text(encoding="utf-8-sig").splitlines()) == 6


def test_failure_at_300_preserves_prefix_and_null_full_flight(tmp_path):
    plan = make_plan("pilot")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    spec = plan["cases"][0]
    case_dir = tmp_path / "runs" / "pilot" / spec["case_id"]
    case_dir.mkdir(parents=True)
    (case_dir / "summary.json").write_text(json.dumps({"case_id": spec["case_id"],
        "group": spec["group"], "scenario_id": spec["scenario_id"],
        "training_seed": spec["training_seed"], "stop": "CONSTRAINT_VIOLATION",
        "completed": False, "t_end_s": 300., "range_km": 300., "wall_s": 1.,
        "fixed_geometry_verified": True}), encoding="utf-8")
    with (case_dir / "steps.jsonl").open("w", encoding="utf-8") as stream:
        for row in _steps(300):
            stream.write(json.dumps(row) + "\n")
    report, tables = aggregate(plan_path, tmp_path / "runs")
    case = report["cases"][0]
    assert case["record_status"] == "TERMINAL_FAILURE"
    assert case["completion_category"] == "PHYSICAL_VIOLATION"
    assert case["windows"][2]["range_increment_km"] == 300.
    assert case["windows"][2]["end"]["state"][3] == 300000.
    assert case["windows"][3]["range_increment_km"] is None
    assert report["group_summary"][0]["failure_categories"]["PHYSICAL_VIOLATION"] == 1
    write_report(report, tables, tmp_path / "partial_analysis")
    assert (tmp_path / "partial_analysis" / "phases.csv").exists()


def test_success_flag_without_full_step_log_is_invalid(tmp_path):
    plan = make_plan("pilot")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    spec = plan["cases"][0]
    case_dir = tmp_path / "runs" / "pilot" / spec["case_id"]
    case_dir.mkdir(parents=True)
    (case_dir / "summary.json").write_text(json.dumps({"case_id": spec["case_id"],
        "group": spec["group"], "scenario_id": spec["scenario_id"],
        "training_seed": spec["training_seed"], "stop": "SUCCESS", "completed": True,
        "steps": 400, "t_end_s": 1200., "range_km": 2500.}), encoding="utf-8")
    (case_dir / "steps.jsonl").write_text("", encoding="utf-8")
    report, _ = aggregate(plan_path, tmp_path / "runs")
    case = report["cases"][0]
    assert case["record_status"] == "INVALID_OR_UNREADABLE"
    assert case["error_message"] == "SUMMARY_STEP_COUNT_MISMATCH"
    assert report["group_summary"][0]["statuses"]["COMPLETED"] == 0


def test_pairs_keep_incomplete_rows_and_resample_scenarios():
    plan = make_plan("full")
    records = []
    for spec in plan["cases"]:
        windows = [{"start_s": a, "end_s": b, "window_status": "COMPLETE_RECORDED_TIME",
                    "range_increment_km": float(100 + 10 * int(spec["scenario_id"][-2:]) + (1 if spec["group"] == "D" else 0))}
                   for a, b in ((0,90), (90,300), (0,300), (0,1200))]
        records.append(dict(case_id=spec["case_id"], group=spec["group"], scenario_id=spec["scenario_id"],
                            training_seed=spec["training_seed"], identity_status="VERIFIED",
                            fixed_identity_status="VERIFIED" if spec["fixed"] else "NOT_APPLICABLE",
                            record_status="COMPLETED", windows=windows))
    pairs, stats = _pairs(plan, records)
    dc = [r for r in pairs if r["contrast"] == "D-C" and (r["start_s"],r["end_s"]) == (0,90)]
    assert len(dc) == 147 and all(r["range_difference_km"] == 1 for r in dc)
    assert next(s for s in stats if s["contrast"] == "D-C" and s["end_s"] == 90)["scenario_bootstrap_ci95_km"] == [1.,1.]
    records[0]["windows"][0]["range_increment_km"] = None
    pairs, stats = _pairs(plan, records)
    ba = next(s for s in stats if s["contrast"] == "B-A" and s["end_s"] == 90)
    assert ba["n_expected"] == 21 and ba["n_valid"] == 20
    assert ba["scenario_bootstrap_ci95_km"] is None
    assert any(r["status"] == "MISSING_COMPLETE_WINDOW" for r in pairs)

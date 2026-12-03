"""Small synthetic fixture for the operational report renderer; no flight runs."""
from __future__ import annotations

from pathlib import Path

from write_formal_report import CONTRASTS, GROUPS, WINDOWS, render


def pilot_report():
    cases = []
    for idx, group in enumerate(GROUPS):
        cases.append({
            "case_id": f"{group}_s00", "group": group, "scenario_id": "h3_00",
            "training_seed": 17 if group in ("D", "E") else None,
            "source_commit": "e" * 40, "record_status": "COMPLETED",
            "completion_category": "COMPLETED_REPORTED", "stop": "SUCCESS",
            "t_end_s": 1200, "range_km": 2500 + idx,
            "fixed_identity_status": "VERIFIED" if group in "ABE" else "NOT_APPLICABLE",
            "geometry_changes_recorded": 1 if group == "D" else 0,
            "windows": [{"start_s": a, "end_s": b,
                         "window_status": "COMPLETE_RECORDED_TIME",
                         "range_increment_km": (b - a) * (1 + idx / 100),
                         "start": {"status": "STATE_RECORDED"},
                         "end": {"status": "STATE_RECORDED"}}
                        for a, b in WINDOWS],
        })
    pairs, summary = [], []
    for contrast in CONTRASTS:
        left, right = contrast.split("-")
        for a, b in WINDOWS:
            diff = (b - a) * (GROUPS.index(left) - GROUPS.index(right)) / 100
            pairs.append({"contrast": contrast, "scenario_id": "h3_00",
                          "training_seed": 17 if left == "D" else None,
                          "start_s": a, "end_s": b,
                          "range_difference_km": diff,
                          "status": "VALID_PAIRED_OBSERVATION"})
            summary.append({"contrast": contrast, "start_s": a, "end_s": b,
                            "n_expected": 1, "n_valid": 1,
                            "available_pair_mean_km": diff,
                            "scenario_bootstrap_ci95_km": None,
                            "complete_case_coverage": True})
    return {"schema": "conference-cloud-evidence/1", "plan_kind": "pilot",
              "expected_cases": 5, "recorded_cases": 5,
              "all_case_identity_verified": True,
              "phase_windows_s": [list(w) for w in WINDOWS],
              "cases": cases, "pairs": pairs, "contrast_summary": summary,
              "group_summary": [
                  {"group": g, "expected": 1, "statuses": {"COMPLETED": 1},
                   "failure_categories": {}} for g in GROUPS]}


def test_complete_pilot_renders_all_windows(tmp_path: Path):
    report = pilot_report()
    source = tmp_path / "CLOUD_EVIDENCE.json"
    source.write_text("{}", encoding="utf-8")
    text = render(report, source, None)
    assert "5，检测到案例 5" in text
    assert "B−A" in text and "D−E" in text
    assert "0–90 s" in text and "90–300 s" in text
    assert "固定构型" in text
    assert "无。" in text


def test_incomplete_pilot_keeps_failure(tmp_path: Path):
    report = pilot_report()
    case = report["cases"][0]
    case.update(record_status="TERMINAL_FAILURE", completion_category="CERTIFICATION_REJECTION",
                stop="NEXT_STATE_NOT_CERTIFIED", t_end_s=87, range_km=202.1)
    case["windows"] = []
    report["group_summary"][0]["statuses"] = {"COMPLETED": 0, "TERMINAL_FAILURE": 1}
    for contrast, a, b in (("B-A", x, y) for x, y in WINDOWS):
        pair = next(p for p in report["pairs"] if
                    (p["contrast"], p["start_s"], p["end_s"]) == (contrast, a, b))
        pair["status"] = "MISSING_COMPLETE_WINDOW"
        pair["range_difference_km"] = None
        summary = next(s for s in report["contrast_summary"] if
                       (s["contrast"], s["start_s"], s["end_s"]) == (contrast, a, b))
        summary.update(n_valid=0, available_pair_mean_km=None,
                       complete_case_coverage=False)
    source = tmp_path / "CLOUD_EVIDENCE.json"
    source.write_text("{}", encoding="utf-8")
    text = render(report, source, None)
    assert "CERTIFICATION_REJECTION" in text
    assert "NEXT_STATE_NOT_CERTIFIED" in text
    assert "0/1" in text

"""Independent synthetic receipts. Never load the solver or a real policy."""
import csv
from hashlib import sha256
import json

import pytest

from predict_summary import compare, summarize


def flight(i, k, arm, result, panel="blind"):
    cid = f"{panel}_{i}_{k}"
    outcome, reason = {
        "H": ("COMPLETED_HIT", "END"),
        "M": ("COMPLETED_MISS", "END"),
        "R": ("CERTIFICATION_REJECTED", "NOT_CERTIFIED"),
        "V": ("PHYSICAL_CONSTRAINT_VIOLATION", "TRUTH_VIOLATION"),
        "D": ("AERODYNAMIC_MODEL_DOMAIN_EXIT", "OUT_OF_DOMAIN:DomainExit"),
        "E": ("EXECUTION_REJECTED", "EXECUTION_REFUSED:UNKNOWN"),
    }[result]
    d, v, score = {"H": (5, -25, 1.), "M": (-10, 0, -.5)}.get(result, (-120, 88, -4.))
    margin = -.03 if result == "V" else .02
    end = 1200 if result in ("H", "M") else 900
    return dict(case_id=cid, panel=panel, scenario_id=f"L2_{i}", arm=arm,
                target_id=f"{panel}_goal_{k}", goal_km=1900+k, goal_mps=1100+k,
                range_km=1900+k+d, V_end=1100+k+v, dD_km=d, dV_mps=v, hit=result=="H",
                failure_category=outcome, reason=reason, min_margin=margin,
                truth_min=margin, truth_violation=result=="V", G=score,
                t_end=end, n_committed=end//3, wall_s=3., n_switches=2, blocked=0,
                oracle_attempts=2 if arm=="predict" else 1, oracle_accepted=1,
                receipt=sha256((cid+arm).encode()).hexdigest())


def blind(n=1):
    # Each field has one paired gain and one loss against base. Resampling
    # individual records or goals instead of fields would give a nonzero CI.
    return [flight(i, k, a, outcomes[k]) for i in range(n)
            for a, outcomes in (("base", "HMVR"), ("bounded", "MMDE"), ("predict", "MHVR"))
            for k in range(4)]


def test_counts_and_conditional_errors():
    stats = compare(blind())
    assert len(stats) == 15
    s = next(r for r in stats if not r["target_id"] and r["arm"] == "predict"
             and r["reference"] == "bounded")
    assert (s["gains"], s["losses"], s["n"], s["hits"], s["reference_hits"]) == (1, 0, 4, 1, 0)
    assert (s["reference_domain_exit"], s["reference_execution_refusal"]) == (1, 1)
    assert (s["violation"], s["certification_refusal"], s["completed_misses"]) == (1, 1, 1)
    assert (s["paired_completed"], s["paired_abs_dD_km"], s["reference_paired_abs_dD_km"]) == (2, 7.5, 10)
    assert (s["paired_delta_abs_dD_km"], s["paired_delta_abs_dV_mps"]) == (-2.5, 12.5)
    assert s["mean_delta_G"] == .375 and s["mean_G"] == -1.875
    assert (s["oracle_attempts"], s["delta_oracle_attempts"], s["oracle_accepted"]) == (8, 4, 4)
    assert (s["wall_s"], s["reference_wall_s"]) == (12., 12.)
    assert s["ci_draws"] == 0 and s["mean_delta_G_ci95_high"] is None
    for r in stats:
        if r["target_id"] == "blind_goal_3":
            assert r["paired_completed"] == 0 and r["paired_delta_abs_dD_km"] is None
    json.dumps(stats, allow_nan=False)


def test_whole_field_pairing_and_separate_history():
    rows = blind(5) + [flight(9, 0, a, "H", panel) for panel in ("edge",)
                       for a in ("base", "bounded", "predict")]
    table = compare(rows)
    assert table == compare(rows[::-1])
    assert len(table) == 18
    overall, first, second, *_ = [r for r in table if r["arm"] == "predict"
                                  and r["reference"] == "base"]
    assert (overall["scenarios"], overall["n"], overall["gains"], overall["losses"]) == (5, 20, 5, 5)
    assert overall["ci_draws"] == 4096
    for key in ("delta_hit_rate", "mean_delta_G"):
        assert overall[key+"_ci95_low"] == overall[key+"_ci95_high"] == 0
    assert first["delta_hit_rate_ci95_high"] == -1
    assert second["delta_hit_rate_ci95_low"] == 1
    assert table[-1]["panel"] == "edge" and table[-1]["n"] == 1


@pytest.mark.parametrize("corruption", [
    {"hit": 1}, {"hit": False}, {"arm": "backup"}, {"reason": "NOT_CERTIFIED"},
    {"G": float("nan")}, {"G": -4}, {"receipt": "unverified"}, {"oracle_accepted": 5},
    {"min_margin": -.02}, {"truth_min": -.5}, {"t_end": 1197, "n_committed": 399},
    {"dD_km": 5.01, "range_km": 1905.01}, {"goal_mps": 1150, "V_end": 1125},
    {"case_id": "other"}, {"target_id": "foreign"}, {"scenario_id": "L2_others"},
    {"blocked": 1}, {"wall_s": float("inf")}, {"panel": "fresh"}
])
def test_reject_contradictions(corruption):
    rows = blind()
    rows[0].update(corruption)
    with pytest.raises(ValueError):
        compare(rows)


def test_incomplete_blind_design_and_duplicates():
    rows = blind(2)
    for bad in ([], rows[:-1], rows+[rows[0]], rows[1:]+[dict(rows[0],receipt=rows[1]["receipt"])],
                [r for r in rows if r["case_id"] != "blind_0_1"],
                [r for r in rows if r["target_id"] != "blind_goal_1"],
                [dict(r, goal_km=2034., range_km=2034.+r["dD_km"]) if r["case_id"] == "blind_0_0"
                 else r for r in rows],
                rows+[flight(0, 0, a, "H", "low") for a in ("base", "bounded", "predict")]):
        with pytest.raises(ValueError):
            compare(bad)


def test_outputs(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    if not fonts.intersection({"Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei"}):
        pytest.skip("Chinese font required")
    folder = tmp_path/"report"
    with mpl.rc_context():
        table = summarize(blind(), folder)
    assert (folder/"paired_outcomes.png").read_bytes().startswith(b"\x89PNG")
    assert (folder/"paired_outcomes.pdf").read_bytes().startswith(b"%PDF")
    with (folder/"comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == len(table)

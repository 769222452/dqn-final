"""Synthetic paired flights only. No policies, data or solver accesses."""
import csv
from hashlib import sha256
import json

import pytest

from fork_summary import ARMS, compare, summarize


def design():
    labels = dict(base="MHRVDEMH", up12="HMRVDEMH", up48="HHHMVEMH",
                  down48="MVRHDEMH", coast48="MHRVDEMH", joint48="MHRVDEMH")
    rows = []
    for t in (600, 792):
        for i in range(8):
            sid, slot = 43960000+i//2, i % 2
            cid = f"rt17_fork_{sid}_{slot}"
            for arm, names in labels.items():
                reached = t == 600 or i != 7
                mark = names[i] if reached else "R"
                outcome, reason = {
                    "H": ("COMPLETED_HIT", "END"), "M": ("COMPLETED_MISS", "END"),
                    "R": ("CERTIFICATION_REJECTED", "NOT_CERTIFIED"),
                    "V": ("PHYSICAL_CONSTRAINT_VIOLATION", "TRUTH_VIOLATION"),
                    "E": ("EXECUTION_REJECTED", "EXECUTION_REFUSED:UNKNOWN"),
                    "D": ("AERODYNAMIC_MODEL_DOMAIN_EXIT", "OUT_OF_DOMAIN:DomainExit"),
                }[mark]
                d, v, G = {"H": (5, -25, 1.), "M": (-10, 0, -.5)}.get(mark, (-124, 70, -4.))
                end = 1200 if mark in "HM" else 900 if reached else 741
                rows.append(dict(panel="fork", arm=arm, target_id=f"fork_goal_{slot}", t=t,
                    scenario_id=f"L2_{sid}", case_id=cid, goal_km=1900+slot, goal_mps=1100+slot,
                    interrupted=(t==600 and i in (0,2)) if reached else None, reached=reached,
                    range_km=1900+slot+d, V_end=1100+slot+v, dD_km=d, dV_mps=v, G=G, t_end=end,
                    failure_category=outcome, reason=reason, hit=mark=="H", min_margin=-.03 if mark=="V" else .1,
                    oracle_attempts=2, oracle_accepted=1, n_committed=end//3, n_switches=3, wall_s=4.,
                    receipt=sha256(f"{cid}/{t}/{arm}".encode()).hexdigest()))
    return rows


def test_groups_and_differences():
    rows = design()
    table = compare(rows)
    assert len(table)==24 and compare(rows[::-1])==table
    groups = {(s["t"],s["subset"],s["arm"]):s for s in table}
    s = groups[600,"all","up12"]
    assert (s["n"],s["reached"],s["unreached"],s["interrupted"])==(8,8,0,2)
    assert (s["hits"],s["completed_misses"],s["domain_exit"],s["violation"],
            s["certification_refusal"],s["execution_refusal"])==(2,2,1,1,1,1)
    assert (s["gains"],s["losses"],s["net_hits"],s["positive"],s["zero"],s["negative"])==(1,1,0,1,6,1)
    assert s["mean_G"]==s["reference_mean_G"]==-1.875 and s["mean_delta_G"]==0
    assert (s["paired_completed"],s["paired_delta_abs_dD_km"])==(4,0)
    s=groups[600,"interrupted","up12"]
    assert (s["n"],s["scenarios"],s["gains"],s["losses"],s["positive"],s["zero"])==(2,2,1,0,1,1)
    assert s["mean_delta_G"]==.75 and s["paired_completed"]==1
    assert s["paired_delta_abs_dD_km"]==-5 and s["paired_delta_abs_dV_mps"]==25
    assert groups[600,"all","up48"]["positive"]==3
    json.dumps(table,allow_nan=False)


def test_absent_is_not_measured():
    results=compare(design())
    for r in results:
        if r["t"]==792 and r["subset"]=="all":
            assert r["n"]==8 and r["unreached"]==1
            assert r["positive"]+r["negative"]+r["zero"]==7
            assert r["reference_certification_refusal"]==2
        if r["t"]==792 and r["subset"]=="interrupted":
            assert r["n"]==0 and r["hits"]==r["zero"]==0
            assert r["hit_rate"] is None and r["mean_delta_G"] is None


@pytest.mark.parametrize("changes",[
    {"arm":"other"}, {"panel":"fresh"}, {"target_id":"wrong"}, {"scenario_id":"L2_1"},
    {"case_id":"other"}, {"receipt":"fake"}, {"G":float("nan")}, {"G":1}, {"hit":True},
    {"goal_km":1800}, {"t":792}, {"t":600.}, {"reached":False}, {"interrupted":None},
    {"interrupted":False}, {"interrupted":1}, {"t_end":603}, {"reason":"NOT_CERTIFIED"},
    {"min_margin":-.03}, {"oracle_accepted":4}, {"n_committed":1}, {"anchor":"a"*64}])
def test_corrupt_receipt(changes):
    rows=design()
    rows[0].update(changes)
    with pytest.raises(ValueError):
        compare(rows)


def test_ambiguous_or_missing():
    rows=design()
    for corrupt in ([],rows[:-1],rows+[rows[0]],rows[1:]+[dict(rows[0],receipt=rows[1]["receipt"])],
                    [r for r in rows if r["scenario_id"]!="L2_43960000"],
                    [r for r in rows if r["t"]!=792],
                    rows[:-1]+[dict(rows[-1],dD_km=-46,range_km=1855)]):
        with pytest.raises(ValueError):
            compare(corrupt)


def test_figure_and_csv(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib import font_manager
    if not {f.name for f in font_manager.fontManager.ttflist}.intersection(
            {"Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei"}):
        pytest.skip("Chinese font required")
    out=tmp_path/"summary"
    table=summarize(design(),out)
    assert len(table)==24
    assert (out/"fork_outcomes.pdf").read_bytes().startswith(b"%PDF")
    assert (out/"fork_outcomes.png").read_bytes().startswith(b"\x89PNG")
    with (out/"fork_pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs=list(csv.DictReader(f))
    assert len(pairs)==96 and sum(r["delta_G"]=="" for r in pairs)==6
    with (out/"fork_comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        assert len(list(csv.DictReader(f)))==24

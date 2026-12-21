"""Post-run checks never open the experiment data."""
import pytest
from energy_evidence import headroom, provenance
from energy_plot import PANELS, _matrix
from return_study.records import put,encode,digest


def test_energy_uses_same_terminal_floor():
    r=dict(row={"target_speed_mps":1025.},requests=[dict(requested_w=1.) for _ in range(34)],
           margins=[dict(t=0,speed_upper_slack_mps=1000),dict(t=408,speed_upper_slack_mps=500),
                    dict(t=432,speed_upper_slack_mps=-2)])
    a=headroom(r)
    assert a["spent_408"]==pytest.approx((2000**2-1500**2)/(2000**2-1000**2))
    assert a["first_negative_s"]==432 and a["full_brake_first_408"]==34
    for q in r["requests"]:
        q["headroom"]={"speed_upper_slack_mps":1}
    r.pop("margins")
    for j,q in enumerate(r["requests"]):
        q["t"]=12*j
    assert headroom(r)["spent_408"] is None


def test_identity_on_both_panels(tmp_path):
    spec=dict(seconds=8,training=False)
    put(tmp_path/"energy_v1/protocol.json",encode(dict(spec=spec,identity=digest(spec))))
    bad=dict(parent="other",study=spec)
    put(tmp_path/"reserve_v2/protocol.json",encode(dict(spec=bad,identity=digest(bad))))
    with pytest.raises(ValueError,match="unmatched protocols"):
        provenance(tmp_path)


def test_matrix_cannot_silently_exclude_a_field():
    rows=[]
    for p,_,n,w,arms in PANELS:
        for i in range(n):
            for k in range(w):
                for a in arms:
                    rows.append(dict(panel=p,arm=a,case_id=f"test_{i}_{k}",target_id=f"id{k}",
                                scenario_id=f"L2_{i}",G=1.,hit=True,failure_category="COMPLETED_HIT",
                                goal_km=1.,goal_mps=1.,t_end=1200,oracle_attempts=0,blocked=0,
                                truth_min=.1,n_switches=0,dD_km=0.,dV_mps=0.,wall_s=1.))
    assert len(rows)==126 and len(_matrix(rows)[0])==14
    rows=[x for x in rows if not (x["panel"]=="fit" and x["scenario_id"]=="L2_1")]
    with pytest.raises(ValueError):
        _matrix(rows)

from copy import deepcopy

import pytest

from return_study.diagnose import counts,tabulate,LIMITS
from return_study.pipeline import closed,plan
from return_study.runner import ROLES


def tiny():
    case=dict(case_id="c",target_id="t",area="X",b1_band="C",reference_scenes=0,
              target=dict(range_km=1900,speed_mps=1300))
    spec=dict(times=[576,960],cases=dict(fit=[case],holdout=[]))
    main=dict(split="fit",case_id="c",scenario_id="s",record_sha256="aa",reached=[576],
              first_negative=dict(zip(LIMITS,[None,480,None],strict=True)),row=dict(
                  G=-4.,hit=False,dD_km=-14.,dV_mps=4.,failure_category="CERTIFICATION_REJECTED"))
    rows=[dict(t=576,case_id="c",action=i,level_index=i,parent_sha256="aa",
               effects=dict(delta_return=5. if i in (1,2) else 0.),G=1. if i in (1,2) else -4.,
               projected=.03,first_preference=.03,guarded=False,transition_locked=True,
               hit=i in (1,2),failure_category="COMPLETED_HIT" if i in (1,2) else "CERTIFICATION_REJECTED",
               min_margin=.2,dD_km=1.,dV_mps=0.,record_sha256=str(i)) for i in range(5)]
    return spec,dict(parents=[main],rows=rows,unreached=[
        dict(split="fit",case_id="c",t=960,reason="CERTIFICATION_REJECTED")])


def test_multiple_branches_count_one_case():
    tasks,detail=tabulate(*tiny())
    assert len(detail)==5 and sum(x["hit"] for x in detail)==2
    assert counts(tasks)["any_recovery"]==1
    assert tasks[0]["n_missing"]==1 and tasks[0]["first_negative_s"]==480


def test_no_intervention_is_missing_not_zero():
    spec,d=tiny()
    d["parents"][0]["reached"]=[]
    d["rows"]=[]
    d["unreached"].append(dict(d["unreached"][0],t=576))
    tasks,detail=tabulate(spec,d)
    assert not detail
    assert counts(tasks)["measured"]==0 and tasks[0]["rescue_observed"] is None


@pytest.mark.parametrize("kind",["delta","damaged","duplicate","unreached"])
def test_reject_bad_trace(kind):
    spec,d=tiny()
    if kind=="delta":
        d["rows"][2]["effects"]["delta_return"]=-2.
    elif kind=="damaged":
        d["rows"][1]["parent_sha256"]="other"
    elif kind=="duplicate":
        d["rows"].append(deepcopy(d["rows"][2]))
    else:
        d["unreached"].clear()
    with pytest.raises(ValueError):
        tabulate(spec,d)


def test_closed_complete_five_roles_and_pairwise_identity():
    cases=[dict(scenario_id=f"s{i}",case_id=f"c{i}_{j}",area="FM"[j])
           for i in range(2) for j in range(2)]
    receipts=[]
    for role in ROLES:
        for idx,c in enumerate(cases):
            hit=bool(idx==1 or role=="ensemble")
            row=dict(c,G=1 if hit else -.4, hit=hit,n_switches=3,wall_s=2.,
                     failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS",
                     dD_km=0. if hit else 20.,dV_mps=0.)
            receipts.append(dict(row=row,role=role,record_sha256=f"{role}_{idx}",choices=[[48,0]]))
    out=closed(receipts,cases,plan())
    assert out["metrics"]["v12"]["overall"]["hits"]==1
    assert out["ensemble_vs"]["v12"]["net_hits"]==3
    with pytest.raises(ValueError):
        closed(receipts[1:],cases,plan())

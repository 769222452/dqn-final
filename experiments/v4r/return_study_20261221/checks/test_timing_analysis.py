"""Denominators, missing policy windows and matched-interval safety evidence."""
from copy import deepcopy
import pytest

from timing_study.analysis import compare, index, low_report, contrasts, STARTS, ARMS


def ref(cid,win):
    return dict(case_id=cid,target_id="xy",area="M",split="fit",scenario_id=cid,
                demand_km=2010.,demand_mps=1130.,dD_km=2.,dV_mps=-1.,record_sha256=cid,
                t=None,direction=0,length=0,hit=win,G=1. if win else -1.,first_warning={},
                failure_category="COMPLETED_HIT" if win else "COMPLETED_MISS",reached=list(STARTS))


def assemble():
    a,b=ref("a",True),ref("b",False)
    rows=[a,b]
    for x in (a,b):
        for t in STARTS:
            for d,l in ARMS:
                y=deepcopy(x)
                shift=bool(d and t==STARTS[0] and (x is b or l==48))
                if shift:
                    y["hit"]=not x["hit"]
                    y["G"]=1. if y["hit"] else -1.
                    y["failure_category"]="COMPLETED_HIT" if y["hit"] else "COMPLETED_MISS"
                y.update(t=t,direction=d,length=l,attempted=l//12,unsaturated=l//12,
                         parent_sha256=x["record_sha256"],baseline_hit=x["hit"],
                         first_difference_s=3 if shift else None,delta_return=y["G"]-x["G"])
                rows.append(y)
    return dict(cases=[a,b]), rows


def test_contrast_all_rows_once_per_case():
    spec,rows=assemble()
    profile,diag=contrasts(*index(spec,rows,[]))
    assert len(profile)==18 and len(diag)==2
    assert sum(c["any_recovery"] for c in diag)==1
    assert sum(c["any_loss"] for c in diag)==1
    a,b,c=profile[:3]
    assert (a["gains"],a["losses"],a["net_hits"],a["mean_delta_G"])==(1,0,1,1.)
    assert (b["gains"],b["losses"],b["net_hits"],b["mean_delta_G"])==(1,1,0,0.)
    assert c["control_length"]==12 and c["length"]==48 and c["net_hits"]==-1


def test_unreached_stays_in_denominator_without_fake_measurement():
    spec,rows=assemble()
    rows[1].update(reached=[],failure_category="CERTIFICATION_REJECTED",G=-4.)
    rows=[r for r in rows if not (r["case_id"]=="b" and r["t"])]
    gaps=[["b",t,"CERTIFICATION_REJECTED"] for t in STARTS]
    profile,diag=contrasts(*index(spec,rows,gaps))
    assert all(a["n"]==2 and a["measured"]==1 and a["certification_refusal"]==1 for a in profile)
    assert diag[1]["alternatives"]==0


@pytest.mark.parametrize("change",["missing","duplicate","wrong_parent","wrong_advantage","wrong_replay"])
def test_bad_forks(change):
    spec,rows=assemble()
    if change=="missing":
        rows.pop()
    elif change=="duplicate":
        rows.append(rows[-1].copy())
    elif change=="wrong_parent":
        rows[3]["parent_sha256"]="not-a"
    elif change=="wrong_advantage":
        rows[4]["delta_return"]=-100.
    else:
        rows[2]["first_difference_s"]=0
    with pytest.raises(ValueError):
        index(spec,rows,[])


def test_only_paired_near_steps_count():
    rows=[dict(ref("a",False),nominal_min=0.,truth_violation=True),
          dict(ref("b",False),nominal_min=None,truth_violation=None)]
    steps=[dict(truth=-.001,nominal=.0),dict(truth=.010,nominal=.010),dict(truth=.009,nominal=.011)]
    report=low_report(rows,steps,.01)
    assert (report["near_intervals"],report["n_near"],report["n_crossing"])==(2,1,1)
    assert report["worst_step_delta"]==-.001
    with pytest.raises(ValueError):
        compare(rows,rows[::-1])


def test_shift_pairs_use_the_same_direction_and_length():
    from timing_report import compare_timing
    spec,rows=assemble()
    result=compare_timing(*index(spec,rows,[]))
    assert len(result)==8
    assert len({(r["earlier"],r["later"],r["length"],r["direction"]) for r in result})==8
    assert all(r["later"]==576 and r["n"]==2 for r in result)
    assert all(r["net_hits"]==int(r["earlier"]==192 and r["length"]==12) for r in result)


def test_extension_skips_only_nonexistent_contrasts():
    from timing_study.analysis import panel_contrasts
    panel={c:dict(split="low") for c in "abcd"}
    assert panel_contrasts({"schema":"edge/1"},panel,{})==([],[])
    for schema,refs,forks in (("edge/1",panel,{"extra":1}),("timing/1",panel,{}),
                              ("edge/1",{"a":panel["a"]},{}),("other",panel,{})):
        with pytest.raises(ValueError):
            panel_contrasts({"schema":schema},refs,forks)


def test_terminal_gaps_do_not_mix_axes_or_drop_refusals():
    from timing_diagnosis import summary
    r=ref("a",False)
    forks={}
    for i,(kd,ms,cat) in enumerate(((4,30,"COMPLETED_MISS"),(6,20,"COMPLETED_MISS"),
                                    (1,1,"CERTIFICATION_REJECTED"))):
        forks[("a",STARTS[i],1,12)]=dict(r,dD_km=kd,dV_mps=ms,failure_category=cat,
            first_difference_s=0,first_commit_changed=True,unsaturated=1)
    row,=summary({"a":r},forks)
    assert row["n"]==3 and row["incomplete"]==1 and row["joint"]==0
    assert row["range_only"]==row["speed_only"]==1
    assert row["min_abs_range_error_km"]==4 and row["min_abs_speed_error_mps"]==20

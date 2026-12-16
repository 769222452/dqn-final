from copy import deepcopy

import pytest

from experiments.v4r.teacher_pairs32_20261216.analysis import (
    compare, stats, summarize, validate_endpoint)
from experiments.v4r.teacher_pairs32_20261216.support import descriptive
from experiments.v4r.teacher_pairs32_20261216.audit import verify_trace


def row(hit=False):
    return dict(failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS",
                G=1.0 if hit else -0.5, hit=hit, t_end=1200.,
                min_margin=0.1,dD_km=0. if hit else 10.,dV_mps=0.,wall_s=40.,
                n_switches=0, h_end=12.,V_end=2.,reason="END")


def leg(key,hit=False,delay=0):
    request=[0.]*6
    if hit:
        request[0]=1.
    ex=[dict(t=i,end=i+3,committed=True,certified_index=int(hit and i>=delay),
             certified_cl=0.,source=4,target=4,switches=0) for i in range(0,1200,3)]
    return dict(case=key,experiment="test",policy="a",snapshot="b",state_id="c",
                row=row(hit),plans=[[i,request] for i in range(0,1200,48)],
                requests=[dict(t=i,action=1,retained=request) for i in range(0,1200,12)],
                execution=ex,states=[[i+12,12.,2.,0.,float(hit),0,"END"] for i in range(0,1200,12)])


def test_unchanged_vs_delayed_execution():
    base=leg("a")
    assert compare(base,base)["same_execution"]
    delayed=compare(base,leg("a",True,48))
    assert delayed["timing"]=="later" and delayed["diff_s"]==48
    assert delayed["rescued"] and delayed["delta_G"]==1.5
    assert compare(leg("a",True,45),base)["timing"]=="immediate"


def test_any_state_mismatch_rejected():
    base=leg("a")
    for key in ("case","experiment","policy","snapshot","state_id"):
        bad=dict(base,**{key:"altered"})
        with pytest.raises(ValueError):
            compare(base,bad)
    bad=deepcopy(base)
    bad["execution"][0]["certified_index"]=3
    with pytest.raises(ValueError, match="identical plan"):
        compare(base,bad)


def test_hit_and_interruptions():
    for hit in (False,True):
        verify_trace(leg("a",hit),0.)
    with pytest.raises(ValueError):
        validate_endpoint(dict(row(),G=float("nan")))
    with pytest.raises(ValueError):
        validate_endpoint(dict(row(),hit=True))
    with pytest.raises(ValueError):
        validate_endpoint(dict(row(),t_end=1100))
    validate_endpoint(dict(row(),failure_category="CERTIFICATION_REJECTED",t_end=500,G=-4.))
    with pytest.raises(ValueError):
        validate_endpoint(dict(row(),failure_category="NUMERICAL_FAILURE",G=-4.))
    truncated=leg("a")
    truncated["execution"].pop()
    with pytest.raises(ValueError):
        verify_trace(truncated,0.)


def test_missing_zero_and_losses_have_different_denominators():
    a,b=leg("a",True),leg("a")
    case=dict(scenario="s0",slot="initial",hard=True,valid=True,group="near",
              student=a["row"],teacher=b["row"],teacher_vs_student=compare(a,b))
    flat=dict(case,scenario="s1",teacher=a["row"],teacher_vs_student=compare(a,a))
    missing=dict(case,scenario="s2",valid=False,status="BASELINE_DRIFT")
    panel=summarize([case,flat,missing])["initial"]["history128"]["teacher_vs_student"]
    assert panel["expected"]==3 and panel["evaluated"]==2 and panel["lost"]==1
    assert panel["signs"]==dict(negative=1,zero=1)
    assert panel["omitted"]==dict(BASELINE_DRIFT=1)
    with pytest.raises(ValueError):
        stats([case,case],"teacher_vs_student")


def test_initials_are_not_substitutes_for_missing_corrections():
    one=dict(sq=0.,eq=True)
    r=descriptive(["a","b"],{"a":[one],"b":[one]})
    assert r["cases"]==2 and r["first"] is None and r["changes"]==0
    x=descriptive(["a","b"],{"a":[one],"b":[one,dict(sq=.3,energy=.25,proj=.1,
                                                      eq=False,clipped=True)]})
    assert x["with_change"]==1 and x["first"]["same_direction"]==1
    assert x["first"]["closer_than_keep"]==0

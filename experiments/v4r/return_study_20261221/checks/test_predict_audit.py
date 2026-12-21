import pytest
from predict_audit import pressure_options,first_pair


def option(a,cost,settled=False):
    return dict(a=a,cost=cost,valid=cost is not None,settled=settled)


@pytest.mark.parametrize("trials,reason",[
    ([option(1,2),option(0,1)],"braking"),
    ([option(0,1),option(1,.4)],"no_distinct_action"),
    ([option(0,1,True),option(6,.4)],"reference_in_band"),
    ([option(0,None),option(6,None)],"no_complete_alternative"),
    ([option(0,None),option(6,.4)],"reference_incomplete"),
    ([option(0,1),option(6,1)],"equal"),
    ([option(0,1),option(6,1.1)],"worse"),
    ([option(0,1),option(6,.98),option(7,.2)],"positive_small"),
    ([option(0,1),option(6,.9)],"eligible")])
def test_pressure_counts(trials,reason):
    assert pressure_options(trials)[0]==reason


def test_distinguish_execution_from_request():
    case=dict(case_id="x",scenario_id="z",target_id="t")
    row=dict(G=1,hit=True,failure_category="COMPLETED_HIT",evidence_stats=dict(oracle_attempts=0))
    ex=dict(t=0,committed=True,certified_index=1,source=2,target=2)
    b=dict(row=row,execution=[ex],requests=[dict(t=0,action=0)],steps=[[0,3,4,5,6,7]])
    x=dict(b,requests=[dict(t=0,action=1,v2_action=0)])
    r=first_pair("blind",case,b,x)
    assert r["same_states"] and r["same_certified_sequence"] and r["first_changed_request_s"]==0
    assert r["first_changed_execution_s"] is None
    x=dict(b,execution=[dict(ex,certified_index=3)],requests=[dict(t=0,action=0,v2_action=0)])
    assert first_pair("blind",case,b,x)["earlier_execution_drift"]

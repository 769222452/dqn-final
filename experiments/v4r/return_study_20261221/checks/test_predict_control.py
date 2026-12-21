import run
import pytest
from types import SimpleNamespace
import predict_control as pc
from predict_run import schedule

def test_predict_first_twelve_only():
    levels=[0,.2,.4,.6,.8,1.]
    u=[.3,.5,.95,.31,.64,.11]
    for t,dates,expected in [(396,[408,804],[.4,.5,.95,.2,.6,.2]),
                             (408,[420,804],[.4,.5,.95,.2,.6,.2]),
                             (792,[804],[.4,.95,.2,.2]),(1188,[],[.4,.2])]:
        assert pc.continuation(t,[400,800],u,.4,1,levels)==(dates,expected)


def test_timing_no_future_information():
    assert pc.active(0,1800000,1600)
    assert not pc.active(0,1800000,1050)
    assert pc.active(600,1100000,1050) and pc.active(816,600000,1050)
    assert not pc.active(612,550000,1220)


def test_quantized_zero_brake(monkeypatch):
    env=SimpleNamespace(w=dict(w_levels=[0,.2,.4,.6,.8,1],cl_levels=[-.005,-.0025,0,.0025,.005]),
                        t=816,cl_t=.05,morph=True,preferred_chain_cl=lambda x:x)
    monkeypatch.setattr(pc.e,"planned_target",lambda env,u,ph,kind:(.05+(.9-u[2])/10,u[5]))
    q=dict(phase=2,action=12,applied_r=.9,capped=[.9]*3+[0.]*3,density_cap=.9)
    ls=list(pc.candidates(env,q))
    assert ls[0]["a"]==12 and any(x["a"]==18 and x["r"]<.9 for x in ls)
    assert all(x["r"]<=.9 for x in ls) and len(set(x["a"] for x in ls))==len(ls)


def test_prediction_does_not_replace_execution():
    assert pc.score(0,0,.04)<pc.score(0,-30,.04)
    assert pc.score(0,0,.04)<pc.score(0,0,.001)
    assert pc.score(6,0,.04)>pc.score(4,0,.04)
    assert pc.score(-5,0,.04)==pc.score(0,25,.04)


def opt(a,cost,settled=False):
    return dict(a=a,cost=cost,valid=cost is not None,settled=settled)


@pytest.mark.parametrize("cases,index",[
    ([opt(1,None),opt(2,None)],0),([opt(1,2),opt(2,1)],1),([opt(1,2),opt(2,1.98)],0),
    ([opt(1,2),opt(2,2)],0),([opt(1,None),opt(2,1)],1),([opt(1,.7,True),opt(2,0)],0),
    ([opt(1,2),opt(2,None)],0)])
def test_no_partial_or_tie_override(cases,index):
    assert pc.choose_index(cases)==index


def test_duplicate_cannot_enter():
    with pytest.raises(ValueError):
        pc.choose_index([opt(10,0),opt(10,0)])


def test_balanced_jobs():
    cases=[dict(panel=g,case=dict(case_id=str(j),slot=j,scenario_id=str(j))) for j,g in enumerate(["fit","edge","low","blind"])]
    jobs=schedule(dict(tasks=cases))
    assert jobs[0][1]=="edge" and len(jobs)==12
    assert {a for _,_,a in jobs}=={"base","bounded","predict"}

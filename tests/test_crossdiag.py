"""No flight runs or inclusion of reserved evaluation data in tests."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest

from experiments.v4r.crossdiag_20261216 import run
from experiments.v4r.crossdiag_20261216.design import (
    DISTURBANCES, compare_prefix, grid, make_cases, metrics, queue, verify_grid, verify_returns)


def design():
    return grid({k:[(i+1,j) for i in range(4)] for j,k in enumerate("FM")},
                [dict(level="L2",seed=s,x=i) for i,s in enumerate(DISTURBANCES)],dict(F="F",M="M"))


def test_actual_design():
    c = make_cases(run.CFG,[])
    assert len({q["target_id"] for q in c})==len({q["scenario_id"] for q in c})==8
    with pytest.raises(ValueError):
        make_cases(run.CFG,c[:1])


def test_queue():
    c = design()
    todo = queue([dict(case=f"panel{n}") for n in range(32)],c)
    rows = [dict(group=g,key=k,arm=a) for g,k,a in todo]
    verify_returns(rows[::-1],todo)
    assert len(rows)==192
    for invalid in (rows[:-1],rows[1:]+[rows[-1]],rows+[rows[0]]):
        with pytest.raises(ValueError):
            verify_returns(invalid,todo)


@pytest.mark.parametrize("change",["same","scene","target","drop"])
def test_corruption(change):
    cases = deepcopy(design())
    if change=="same":
        cases[-1]=cases[0]
    elif change=="scene":
        cases[0]["scenario"]["x"]=42
    elif change=="target":
        cases[0]["target"]["range_km"]=3
    else:
        cases.pop()
    with pytest.raises(ValueError):
        verify_grid(cases)


def test_independent():
    v=[1.]*6
    z=[0.]*6
    r=metrics(v,z,"CLIPPED_TARGET_REJECTED",z,[2.]*6,1)
    assert r["clipped"] and not r["eligible"] and r["norm_rmse"]==.5
    assert "delta_G" not in r and "same_execution" not in r
    assert metrics(v,v,"FEASIBLE_HOLD",v,v,1)["eligible"]
    with pytest.raises(ValueError):
        metrics(v,z,"FEASIBLE_HOLD",z,z,2)


def test_prefix():
    d=dict(plans=[1,2],steps=list(range(17)),requests=list(range(5)),execution=list(range(17)))
    other=deepcopy(d)
    other["execution"][16]=None
    assert not compare_prefix(d,other)
    other["execution"][15]=None
    assert compare_prefix(d,other)==["execution"]


def test_handoff(monkeypatch):
    """Use disjoint constant actor outputs to check actual data routing."""
    env=SimpleNamespace(t=0,done=False,log=[],execution_log=[])
    def step(action):
        env.log.append(action)
        env.t+=12
        env.done=env.t>=144
    env.step=step
    def actor(w):
        b=SimpleNamespace(u=None,cycles=0,decision_log=[],next_cycle=0,optimization_wall_s=0,
                          inference_wall_s=0)
        def action(e):
            if w==1 and e.t==0:
                b.u=np.ones(6)
                b.cycles=1
            b.decision_log.append(dict(t=e.t))
            return w
        b.action=action
        return b
    s,t=actor(1),actor(2)
    visits=[]
    def visit(e,ref,prev,initial):
        visits.append((e.t,prev is s))
        obs=prev.u.tolist() if prev.u is not None else [0.]*6
        ref.u=np.full(6,2.)
        ref.next_cycle+=48
        ref.cycles+=1
        return [obs,ref.u.tolist()]
    monkeypatch.setattr(run,"runtime",lambda:SimpleNamespace(start=0,cl_actions=[0]))
    monkeypatch.setattr(run,"teacher_model",lambda:dict(sha256="T"))
    monkeypatch.setattr(run,"flight_result",lambda e,dt:{})
    monkeypatch.setattr(run.a,"Flight",lambda *args:env)
    monkeypatch.setattr(run.a,"Student",lambda *args:s)
    monkeypatch.setattr(run.a,"Teacher",lambda *args:t)
    monkeypatch.setattr(run.a,"_visit",visit)
    d=run.switch(dict(case_id="x_F",scenario_id="xx"),dict(sha256="S"))
    assert d["steps"]==[1]*4+[2]*8
    assert visits==[(0,True),(48,True),(96,False)]
    assert d["labels"][1][0]==[1.]*6 and d["labels"][2][0]==[2.]*6
    assert d["row"]["controller"]["schedule"]=="ST"

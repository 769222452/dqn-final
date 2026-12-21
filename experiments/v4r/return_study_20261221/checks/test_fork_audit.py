from copy import deepcopy

import pytest
import run
from fork_audit import compare, first, forecast_pair, replay


def case():
    q = dict(t=600, action=6, prediction=dict(choice=1, wall_s=1., short=None,
             trials=[dict(a=0, valid=True, cost=0.), dict(a=6, valid=True, cost=2.),
                     dict(a=12, valid=True, cost=1.)]))
    e = dict(t=600, committed=True, certified_index=3, certified_cl=.05, source=9, target=13)
    tx = dict(t=600, fraction_start=0., fraction_end=.375, transition_started=True,
              transition_locked=False, executed_CL_mean=.049, mach=dict(truth=.03))
    r = dict(case_id="sample", arm="up12", t=600, reached=True, anchor="key", hit=True,
             failure_category="COMPLETED_HIT", reason="END", G=1., dD_km=1., dV_mps=0.,
             range_km=1901., V_end=1100., t_end=1200., min_margin=.01, edits=1, interrupted=False)
    b = dict(reached=True, row=r, steps=[[600,603,24000,1500,0,99999]], plans=[[576,[]]],
             requests=[dict(t=i*12, action=6) for i in range(50)]+[q], transactions=[tx], execution=[e])
    x = deepcopy(b)
    x["requests"][-1].update(action=12, fork=dict(reference=6, order=[1,1,2,2,3]))
    return r, b, x


def test_replay_ignores_only_wall():
    r, b, x = case()
    b1 = deepcopy(b)
    b1["requests"][-1]["prediction"]["wall_s"] = 12.
    assert not replay("sample", b, b, b1)["drift"]
    b1["plans"][0][-1].append(1)
    assert replay("sample", b, b, b1)["drift"]
    assert replay("sample", b, x, b)["drift"]


def test_committed_is_not_a_request():
    r, b, x = case()
    d = compare(r, x, b)
    assert d["same_applied"] and d["same_states"] and d["lift_edits"] == 1
    assert d["first_request_s"] == 600 and d["first_applied_s"] is None
    x["transactions"][0]["fraction_end"] = .75
    d = compare(r, x, b)
    assert d["first_applied_s"] == d["first_shape_difference_s"] == 600
    assert d["first_cl_difference_s"] is None
    x["execution"][0]["committed"] = False
    d = compare(r, x, b)
    assert d["fewer_steps"] and d["shared_step_change_s"] is None
    assert first([], [(600,1)]) == 600


def test_uses_v3_cost_not_v2():
    r, b, x = case()
    d = forecast_pair(r, x, b)
    assert d["matched"] and d["long_cost_gain"] == 1 and d["truth_mach_gain"] is None
    b["requests"][-1]["prediction"]["trials"][-1]["valid"] = False
    assert forecast_pair(r, x, b)["long_cost_gain"] is None
    x["requests"][-1]["action"] = 18
    assert not forecast_pair(r, x, b)["matched"]
    b["requests"][-1]["prediction"]["choice"] = 0
    with pytest.raises(ValueError):
        forecast_pair(r, x, b)

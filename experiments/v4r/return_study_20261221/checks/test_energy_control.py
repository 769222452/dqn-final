import pytest
from types import SimpleNamespace
import run
from energy_control import governor, screened, margin_gate, BUFFER, FILTER, PASS, UNKNOWN
from certified_flight.certification import Certificate


def test_pressure_and_discrete_bounds():
    g=governor(1200,1831341,1620,2426,.32,5,.44)
    assert g["level"]==2 and g["ratio"]==.44
    assert governor(1200,1831341,1620,2426,.32,0,.44)["level"]==0
    assert governor(1200,1831341,1070,2426,.32,5,.44)["level"]==5
    assert governor(1200,1831341,1620,2426,.32,5,.44)["by_speed"]<.70
    assert governor(1200,2850000,1200,2426,.32,5,.44)["level"]==0
    assert governor(168,220000,1100,1100,.32,4,.44)["level"]==4
    with pytest.raises(ValueError):
        governor(1200,1800000,1070,float("nan"),.32,5,.44)


def cert(a,b):
    audit={"valid":True,**{k:dict(margins={"mach_lower":v}) for k,v in zip(("actual","dense"),(a,b))}}
    return Certificate("k",1,PASS,{},None,{"precommit_audit":audit},None,"p",0.)


@pytest.mark.parametrize("a,b",[(0.,.001),(.001,0.),(0.,0.)])
def test_preserve_original_pass_but_exclude_unsafe(a,b):
    old=cert(a,b)
    tr=[]
    new=screened(old,.01,tr,30.)
    assert old.status==PASS and new.status==UNKNOWN and new.failure["reason"]==FILTER
    assert tr[0]["original_status"]==PASS and tr[0]["required"]==BUFFER
    assert screened(new,.01,tr,30.) is new
    assert len(tr)==1


def test_guard_start_and_boundary():
    for start,margin in ((.0002,.0002),(.01,BUFFER)):
        c=cert(margin,margin)
        assert screened(c,start,[],0.) is c
    assert screened(cert(.00019,.0002),.0002,[],0.).status==UNKNOWN


def test_hook_cache_restore_on_exception():
    cb=lambda i:cert(.001,.001)
    c=SimpleNamespace(certify=cb,cache={1:"stale"},tag={"x":"old"})
    with pytest.raises(RuntimeError):
        with margin_gate(c,True,[]):
            assert not c.cache and c.certify is not cb
            c.cache[2]="filtered"
            raise RuntimeError("interrupt")
    assert not c.cache and c.certify is cb and c.tag=={"x":"old"}

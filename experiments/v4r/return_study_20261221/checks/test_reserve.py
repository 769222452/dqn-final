import pytest
import run
from reserve_control import limit, gate, HEIGHT_FILTER, e


def test_moderate_energy_override():
    c=limit(0,1831341,1620,2426,.32,5,.95)
    assert c["level"]==2 and c["ratio"]==pytest.approx(.345)
    assert limit(0,1831341,1072,2426,.32,5,.95)["level"]==5
    assert limit(780,480000,1072,1250,.4,4,.95)["level"]==2
    assert limit(780,480000,1072,1286,.4,4,.95)["level"]==3
    assert limit(780,400000,1072,1250,.4,4,.95)["level"]==4
    assert limit(1056,180000,1072,1110,.4,4,.95)["level"]==4
    with pytest.raises(ValueError):
        limit(1200,100,1072,1072,.4,4,.95)


@pytest.mark.parametrize("dh,dm,reason",[(10,.1,HEIGHT_FILTER),(100,.0004,e.FILTER),(12,.0005,None)])
def test_dual_grid_screen(dh,dm,reason):
    from certified_flight.certification import Certificate
    au={k:dict(margins=dict(mach_lower=dm,altitude_lower=dh/10000)) for k in ("actual","dense")}
    raw=Certificate("k",0,e.PASS,{},None,dict(precommit_audit=dict(valid=True,**au)),None,"p",1.)
    trace=[]
    p=gate(raw,20050,3.6,90,trace)
    assert raw.status==e.PASS
    if reason:
        assert p.status==e.UNKNOWN and p.failure["reason"]==reason and trace[0]["index"]==0
    else:
        assert p is raw and not trace
    assert gate(raw,20008.,3.5003,90,[]) is raw

from experiments.v4r.v8_pairs96_20261216.audit import aggregate,analyze_pair
from experiments.v4r.v8_pairs96_20261216.history import category,summary,HIT,MISS
import pytest


def pair(hc,ch,valid=True):
    slots={}
    for s,h in zip(["HH","CC","HC","CH"],[False,True,hc,ch]):
        slots["P01_"+s]=dict(hit=h,failure_category=HIT if h else MISS,G=1 if h else -.4,
                            t_end=1200,dD_km=0 if h else 6,dV_mps=0,min_margin=.02,n_switches=3,
                            dv_offset=-1 if s[-1]=="H" else 1,replay_matched=valid)
    return analyze_pair(dict(pair="P01"),slots)


def test_direction_and_denominator():
    cases=[pair(True,False),pair(True,True),pair(False,True),pair(False,False),pair(True,False,False)]
    g=aggregate(cases)
    assert g["n"]==5 and g["comparable"]==4
    assert set(g["patterns"])=={"target_pattern","scene_pattern","both_crosses_hit",
                               "both_crosses_missed","replay_drift"}
    assert g["HC"]["hits"]==3 and g["CH"]["hits"]==2
    assert g["offset_pairs"]==4 and g["offset_counts"]=={"True":2,"False":6}


@pytest.mark.parametrize("dx,dv,expected",[(6,25,"RANGE"),(-5,-26,"SPEED"),(-5.001,25.001,"BOTH")])
def test_cause(dx,dv,expected):
    assert category([None,MISS,None,dx,dv])==expected
    assert category([None,"CERTIFICATION_REJECTED",None,dx,dv])=="CERTIFICATION_REJECTED"


def test_early_end_has_no_terminal_error():
    r=pair(False,False)
    r["HC_failure_category"]="CERTIFICATION_REJECTED"
    r["HC_G"]=-4.
    r["HC_t_end"]=528
    a=aggregate([r])
    assert a["HC"]["abs_dD"] is None and a["HC"]["abs_dV"] is None
    assert a["HC"]["mean_G"]==-4.0 and a["n"]==1


def test_missing_reference_blocks_attribution():
    result=aggregate([pair(True,False,False)])
    assert result["comparable"]==0 and result["HC"]["hits"]==1
    assert result["difficult_delta"]["mean"] is None

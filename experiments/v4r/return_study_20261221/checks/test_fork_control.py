from copy import deepcopy
import pytest
import run
from fork_control import ARMS,TIMES,proposal
from fork_run import schedule,validate_rows


@pytest.mark.parametrize("indices,di,zero,out",[
    ([4,4,4,4,6],1,False,27),([4,4,4,4,6],1,True,24),([4,4,4,4,6],-1,False,3),
    ([0,1,2,3,4],1,False,21),([0,1,2,3,4],-1,True,6),
    ([0,1,2,3,4],0,True,12),([0,1,2,3,4],0,False,15)])
def test_first_available(indices,di,zero,out):
    assert proposal(15,indices,di,zero)==out


def test_bounded_actions():
    for a in range(30):
        for d,n,z in ARMS.values():
            b=proposal(a,[1,1,1,1,1],d,z)
            assert 0<=b<30 and b%6==(0 if z else a%6)
            assert (b//6-a//6)*d>=0
    assert ARMS["up12"][1]==1 and ARMS["up48"][1]==4
    with pytest.raises(ValueError):
        proposal(-2,[1,2,3,4,5],1,True)


def test_all_arms_and_anchors():
    cases=[dict(case_id=str(k)) for k in range(8)]
    spec={"cases":cases}
    rows=[dict(case_id=c["case_id"],t=t,arm=a,receipt=str((c,t,a)),anchor=key+str(t),
               reached=True,interrupted=False) for c in cases for c,t,a,key in schedule(c,"a")]
    assert len(rows)==96 and TIMES==[600,792]
    validate_rows(spec,rows,cases)
    for k,v in (("arm","other"),("anchor","wrong"),("interrupted",True),
                ("receipt",rows[1]["receipt"])):
        x=deepcopy(rows)
        x[0][k]=v
        with pytest.raises(ValueError):
            validate_rows(spec,x,cases)
    with pytest.raises(ValueError):
        validate_rows(spec,rows[:-1],cases)

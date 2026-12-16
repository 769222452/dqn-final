from copy import deepcopy
from collections import Counter
import pytest

from experiments.v4r.v8_pairs96_20261216.design import classify,locked,schedule,verify_ledger
from experiments.v4r.paired_admission_20261216.contract import CFG
from target_rl.v4r.paired_design import design,TRAIN
from target_rl.plan_identity import content_hash
from experiments.v4r.teacher_pairs32_20261216.protocol import TRAIN as COHORT

@pytest.fixture(scope="module")
def source():
    cases,_=design(CFG,TRAIN[17],"collect")
    assert content_hash(cases)==COHORT
    return {x["case_id"]:x for x in cases}

def test_matched(source):
    pairs,plan=locked()
    data=schedule(pairs,plan,source,[])
    assert len(data)==96 and len({r["case"]["case_id"] for r in data.values()})==96
    assert Counter(x["inputs"]["role"] for x in data.values())=={"cross":48,"replay":48}
    for q in data.values():
        r=q["inputs"]
        c=q["case"]
        assert c["target"]==source[r["target_case"]]["target"]
        assert c["scenario"]==source[r["scenario_case"]]["scenario"]
        if r["role"]=="replay":
            assert c==source[r["target_case"]]

@pytest.mark.parametrize("error",["disorder","missing","repeat","holdout","actor","changed_case"])
def test_bad_pair(error,source):
    pairs,plan=locked()
    hold=[]
    k=pairs[0]["case"]
    if error=="disorder":plan[0],plan[1]=plan[1],plan[0]
    if error=="missing":plan.pop()
    if error=="repeat":pairs[1]=pairs[0]
    if error=="holdout":hold=[k[:-2]]
    if error=="actor":plan[0]["policy"]="V9"
    if error=="changed_case":
        source=deepcopy(source)
        source[k]["scenario"]["seed"]+=1
    with pytest.raises(ValueError):
        schedule(pairs,plan,source,hold)


def test_invalid_return(source):
    data=schedule(*locked(),source,[])
    rows=[dict(v,key=k) for k,v in data.items()]
    verify_ledger(rows[::-1],data)
    with pytest.raises(ValueError):
        verify_ledger(rows[:-1]+[rows[0]],data)
    rows[0]["case_sha"]=rows[1]["case_sha"]
    with pytest.raises(ValueError):
        verify_ledger(rows,data)


def test_meaning():
    assert classify(True,False,True)=="scene_pattern"
    assert classify(False,True,True)=="target_pattern"
    assert classify(True,True,True)=="both_crosses_hit"
    assert classify(False,False,True)=="both_crosses_missed"
    assert classify(False,False,False)=="replay_drift"
    with pytest.raises(ValueError):
        classify(None,False,True)

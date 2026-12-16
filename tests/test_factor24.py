from copy import deepcopy
import pytest
from experiments.v4r.factor24_v8_20261216.design import FACTORS,exchange,field_hash,v8,plan,verify
from experiments.v4r.paired_admission_20261216.contract import CFG
from target_rl.v4r.paired_design import design,TRAIN


@pytest.fixture(scope="module")
def inputs():
    data,_=design(CFG,TRAIN[17],"collect")
    pairs,_=v8.locked()
    ids={p[k] for p in pairs for k in ("case","reference")}
    ctrl=[p["reference"] for p in pairs]
    extra=[x["case_id"] for x in data if x["case_id"] not in ids]
    a={k:("COMPLETED_HIT" if (k in ctrl or k in extra[:30]) else "COMPLETED_MISS") for k in ids|set(extra)}
    b=dict(a)
    for k in ctrl[:6]+extra[:30]:b[k]="COMPLETED_MISS"
    for k in extra[30:37]:b[k]="COMPLETED_HIT"
    return data,{8:a,9:b}


@pytest.mark.parametrize("f",FACTORS)
def test_isolation(f,inputs):
    data,_=inputs
    l,r=data[0],data[2]
    new=exchange(l,r,f,CFG)
    assert new["target"]==l["target"] and new["target_id"]==l["target_id"]
    assert new["scenario_id"]!=l["scenario_id"]
    assert [k for k in l["scenario"] if new["scenario"][k]!=l["scenario"][k]]==[FACTORS[f]]
    assert field_hash(new["scenario"],CFG)==field_hash((r if f=="density" else l)["scenario"],CFG)


def test_no_change_invalid(inputs):
    with pytest.raises(ValueError):
        exchange(inputs[0][0],inputs[0][0],"density",CFG)


def test_complete(inputs):
    tasks=plan(*inputs,[],CFG)
    assert len(tasks)==368
    assert sum(t["kind"]=="exchange" for t in tasks.values())==240
    assert all(t["original"] in tasks and t["version"]==8 for t in tasks.values() if t["kind"]=="exchange")
    rows=[dict(key=k,**t) for k,t in tasks.items()]
    verify(rows[::-1],tasks)
    with pytest.raises(ValueError): verify(rows[:-1]+rows[:1],tasks)
    rows[0]["field"]="bad"
    with pytest.raises(ValueError): verify(rows,tasks)


def test_holdout_or_changed_manifest(inputs):
    pair=v8.locked()[0][0]
    with pytest.raises(ValueError):
        plan(*inputs,[pair["case"][:-2]],CFG)
    data,status=deepcopy(inputs)
    data[0]["scenario"]["dv"]+=1
    with pytest.raises(ValueError):plan(data,status,[],CFG)

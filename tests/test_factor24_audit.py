import pytest
from experiments.v4r.factor24_v8_20261216.stats import streak_before,describe
from experiments.v4r.factor24_v8_20261216.design import FACTORS


def example(stable=True):
    rows=[]
    for i in range(24):
        for arm in ("H","C"):
            for f in FACTORS:
                b=arm=="C"
                h=(not b) if f=="lift" else b
                rows.append(dict(pair=f"p{i:02d}",arm=arm,factor=f,base_ok=stable,base_hit=b,hit=h,
                                 layer="FM"[i//12],distance_group="near" if i%12<6 else "far",
                                 whole_hit=not b,original_case=f"{i}{arm}",G=1 if h else -4,
                                 base_G=1 if b else -4,trajectory_different=h!=b,execution_different=h!=b,
                                 failure_category="COMPLETED_HIT" if h else "CERTIFICATION_REJECTED"))
    return rows


def test_streak():
    assert streak_before([True,False,True,True])==2
    assert streak_before([])==0
    assert streak_before([False,False])==0
    assert streak_before([True,True,True])==3


def test_matched_flips_and_interval():
    factors,coverage,d=describe(example())
    assert len(coverage)==48
    assert factors["lift"]["H"]["gains"]==factors["lift"]["C"]["losses"]==24
    assert factors["lift"]["paired_changes"]==24
    assert factors["lift"]["H"]["delta_interval"]==[5,5]
    assert factors["speed"]["H"]["complete"]==0
    assert factors["speed"]["H"]["gains"]==0
    assert d["H"]["any_flip"]==24 and d["H"]["multiple"]==0


def test_keep_null_for_unstable_baseline():
    factors,coverage,d=describe(example(stable=False))
    assert "flip_interval" not in factors["drag"]["C"]
    assert not any(x["matched"] for x in coverage)


def test_duplicate_rows():
    rows=example()
    with pytest.raises(ValueError):
        describe(rows[:-1]+rows[:1])


def test_whole_and_single_not_added():
    rows=example()
    for r in rows:
        if r["pair"]=="p01":r.update(hit=r["base_hit"])
    _,_,result=describe(rows)
    assert result["H"]["only_whole"]==1
    assert result["H"]["any_flip"]==23

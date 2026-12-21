"""Crossed design, finite receipts, stop rules, failure clocks and delayed effects."""
from copy import deepcopy
import gzip
from pathlib import Path

import pytest
from return_study import identity as I
from return_study import records as R
from return_study import runner as C
from return_study import pipeline as P
from return_study.trajectory import same_baseline


def test_cross():
    manifest=I.design("cross")
    assert R.digest(manifest)=="37159a3560d1892d2f5b85385386ff8f3ba4357a2c68867ff148ee39b68cfc12"
    known_s,known_t=set(),set()
    for s,cases in manifest.items():
        scenes={c["scenario_id"] for c in cases}
        xy=lambda c:(c["target"]["range_km"],c["target"]["speed_mps"])
        points={xy(c) for c in cases}
        assert not known_s.intersection(scenes) and not known_t.intersection(points)
        known_s.update(scenes)
        known_t.update(points)
        assert len({c["case_id"] for c in cases})==len(cases)
        if s in C.SPLITS:
            assert len(scenes)==2 and len(points)==4
            assert len(cases)==8 and {c["area"] for c in cases}=={"F","M","X"}
            for k in scenes:
                assert {xy(c) for c in cases if c["scenario_id"]==k}==points


def inventory(n=257):
    p=dict(split="fit",case_id="c0",scenario_id="s",record_sha256="sig",
           reached=[768] if n>256 else [],row=dict(t_end=768.,failure_category="CERTIFICATION_REJECTED",
                                                   evidence_stats=dict(attempted_steps=n)))
    spec=dict(times=[768,960],cases=dict(fit=[dict(case_id="c0",scenario_id="s")],holdout=[]))
    rows=[dict(action=i,t=768,parent_sha256="sig",split="fit",case_id="c0",scenario_id="s")
          for i in range(5)] if n>256 else []
    return spec,[p],rows


@pytest.mark.parametrize("n,ticks",[(256,[768,960]),(257,[960])])
def test_at_boundary(n,ticks):
    assert [item["t"] for item in C.check_inventory(*inventory(n))]==ticks


@pytest.mark.parametrize("field",["parent","all","one","duplicate","identity","scene","tick"])
def test_missing_evidence_stops(field):
    spec,parents,rows=inventory()
    if field=="parent":
        parents.clear()
    elif field=="all":
        rows.clear()
    elif field=="one":
        rows.pop()
    elif field=="duplicate":
        rows[1]=rows[2]
    elif field=="identity":
        rows[2]["parent_sha256"]="another"
    elif field=="scene":
        rows[0]["scenario_id"]="foreign"
    else:
        parents[0]["reached"]=[]
    with pytest.raises(ValueError):
        C.check_inventory(spec,parents,rows)


@pytest.mark.parametrize("name",["pair.json","pair.json.gz"])
def test_write_once_and_verify(tmp_path,name):
    path=tmp_path/name
    record={"rows":[1.,2,3]}
    sig=R.store(path,"id","key",record)
    assert R.load(path,"id","key")== (record,sig)
    assert R.store(path,"id","key",record)==sig
    with pytest.raises(ValueError):
        R.store(path,"id","key",{})
    with pytest.raises(ValueError):
        R.load(path,"else","key")
    with pytest.raises(ValueError):
        R.load(path,"id","wrong")
    buf=path.read_bytes()
    if name.endswith(".gz"):
        buf=gzip.decompress(buf)
    bad=buf.replace(b"1.0",b"0.0")
    path.write_bytes(gzip.compress(bad) if name.endswith(".gz") else bad)
    with pytest.raises(ValueError):
        R.load(path,"id","key")


@pytest.mark.parametrize("buf",[b'{"v":1,"v":1}',b'[NaN]',b'[Infinity]'])
def test_bad_json(buf):
    with pytest.raises(ValueError):
        R.unpack(buf)


def test_delayed_difference():
    a={"execution":[dict(committed=True,certified_cl=.04,source=5,target=5,cl_target=.04)
                    for j in range(5)],
       "transactions":[dict(executed_CL_mean=.04) for j in range(5)],"row":dict(G=1.)}
    b=deepcopy(a)
    b["execution"][0]["cl_target"]+=.0025
    b["execution"][4]["target"]=7
    b["row"]["G"]=-4.
    d=C.effects(a,b,0)
    assert d["target_changed"] and not d["first_interval_changed"]
    assert d["first_difference_s"]==12 and d["delta_return"]==-5
    assert C.effects(a,a,0)["first_difference_s"] is None


def test_baseline_replay_detects_drift():
    a={k:[] for k in ("requests","steps","plans","execution","transactions","windows","margins")}
    b=deepcopy(a)
    b["transactions"]=[None]
    with pytest.raises(ValueError,match="transactions"):
        same_baseline(a,b)


@pytest.mark.parametrize("profile",["probe","cross","smoke"])
def test_research_never_promotes(profile):
    assert P.eligible(profile,[],{})=="ENGINEERING_ONLY"


def test_offline_stop_and_incumbent_protection():
    assert P.eligible("full",["ONE_SIDED_TRAINING"],None)=="HOLDOUT_STOP"
    gate={"ensemble_vs":{k:dict(accepted=True,delta_G=.1,net_hits=4) for k in C.ROLES[:-1]}}
    assert P.eligible("full",[],gate)=="ELIGIBLE_FOR_REVIEW"
    gate["ensemble_vs"]["v12"]["accepted"]=False
    assert P.eligible("full",[],gate)=="RETAIN_INCUMBENT"


def test_stale_worker_environment(tmp_path,monkeypatch):
    from target_rl.plan_identity import runtime_versions
    spec=dict(runtime=runtime_versions(),source={})
    R.put(tmp_path/"study.json",R.encode(dict(identity=R.digest(spec),spec=spec)))
    monkeypatch.setenv("TARGET_RL_LIBRARY","wrong")
    with pytest.raises(ValueError,match="live environment"):
        I.open_study(tmp_path,R.digest(spec))


def test_holdout_reasons():
    trial=dict(net_hits=2,avg_advantage=.12,ci95={"avg_advantage":[.02,.21]},
               selected_counts={},baseline_counts={})
    report=dict(methods=dict(ensemble=trial),pairwise={"ensemble_minus_"+k:dict(
                net_hits=0,avg_advantage=.03) for k in ("ridge","mean")})
    model=dict(signs=dict(positive=1,negative=1))
    assert not P.evidence(model,report)
    trial["selected_counts"]["CERTIFICATION_REJECTED"]=1
    assert "CERTIFICATION_REJECTED_INCREASED" in P.evidence(model,report)
    report["pairwise"]["ensemble_minus_ridge"]["avg_advantage"]=0
    assert "NO_EDGE_OVER_RIDGE" in P.evidence(model,report)

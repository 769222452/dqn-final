"""Tests of the independent curriculum. Mocked flights never enter pilot folders."""
from pathlib import Path
import sys
import copy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train_area
from app import area_design as d, area_run as run, batches as b, fitting, contract as c
from target_rl.v4r import policy_control as pc

def pool():
    return c.read(run.cohorts.I/'area_targets.json')

def dummy(x,hit):
    return dict(case_id=x["case_id"],target_speed_mps=x["target"]["speed_mps"],
                target_range_km=x["target"]["range_km"],scenario_id=x["scenario_id"],
                seed=x["scenario"]["seed"],dD_km=0. if hit else -10.,dV_mps=0.,
                failure_category='COMPLETED_HIT' if hit else 'COMPLETED_MISS',hit=hit,
                G=1. if hit else 0.,n_switches=1,wall_s=0.01)

def test_distinct_targets_and_probe_dependence():
    p=pool()
    d.validate_pool(p);xs=p['train']
    for route in d.ROUTES:
        base,_=d.select(route,xs,[])
        probes=d.make_panel(base,'probe1')
        a,_=d.select(route,xs,[base],[dummy(z,j<20) for j,z in enumerate(probes)])
        b1,_=d.select(route,xs,[base],[dummy(z,j>=100) for j,z in enumerate(probes)])
        assert (a==b1)==(route=='wide')
        assert len(set(map(d.key_xy,base))&set(map(d.key_xy,a)))==12
    with pytest.raises(ValueError,match='no successful training anchor'):
        d.select('grow',xs,[base],[dummy(z,False) for z in probes])
    p['hold'][0].update(D=xs[0]['D'],V=xs[0]['V'])
    with pytest.raises(ValueError):d.validate_pool(p)

def test_acceptance_requires_both_zones():
    p=pool();gate=d.make_panel(p['gates'][0],'gate2')
    old=[dummy(x,False) for x in gate];new=[dummy(x,True) for x in gate]
    assert run.score(old,new,gate,p)['accepted']
    zones=d.neighborhoods(p['train'],p['gates'][0])
    near=[dummy(x,zones[run.xy(y)]=='near') for x,y in zip(gate,old)]
    z=run.score(old,near,gate,p)
    assert not z['accepted'] and 'NO_FAR_GAIN' in z['reasons']

def test_three_stage_model_replay(tmp_path,monkeypatch):
    meta,co=run.spec(96)
    monkeypatch.setitem(pc.TRAIN,"steps",1)
    monkeypatch.setitem(pc.TRAIN,"eval_every",1)
    def payload(path,case,method,binding,actor,morph):
        plan=pc.U0.tolist()
        obs=[case['slot']]+[0.]*(pc.OBS_DIM-7)+plan
        label=[obs,plan,plan,'FEASIBLE_HOLD']
        return dict(row=dummy(case,True),labels=[label,label]),c.content_hash(case)
    def run_jobs(root,stage,panels,verify=False):
        out={}
        for (r,name),(m,kind,cases,actor) in panels.items():
            folder=root/r/'morph'
            items=b.prepare(folder,m,name,kind,cases,actor)
            if name=='round_02':assert actor==c.read(folder/'policy_v01.json')
            rows=[dict(dummy(z,True),record_sha256=c.content_hash(z)) for z in cases]
            b.save(folder/name/'index.json',dict(binding=items[0][4],records=rows))
            out[r,name]=rows
        return out
    monkeypatch.setattr(fitting,'payload',payload)
    monkeypatch.setattr(run.area_queue,'run',run_jobs)
    for verify in (False,True):
        result,dev=run.compute(tmp_path,meta,co,verify)
        train_area.publish(tmp_path,result,dev)
        assert result['retained']==dict(grow=1,wide=1)
        assert sum(result['flights'].values())==2960
        assert all(g['grow']['fit']['counts']['holdout_flights']==40 for g in result['generations'])
    damaged=tmp_path/'grow'/'morph'/'probe_tasks_01.json'
    damaged.write_bytes(b'{}')
    with pytest.raises(ValueError,match='differs'):run.compute(tmp_path,meta,co,True)

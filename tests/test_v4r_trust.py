"""Behavioral and leakage checks for the new time-local experiment."""
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r import trust_learning as T, learning as L, day, runner
from target_rl.v4r.contracts import validate, split_manifest, expected_work
from target_rl.v4r.profiles import assignments, coverage, training_modes
from target_rl.v4r.observation import NAMES_UNITS, Observation
from target_rl.v4r.rollout import legacy_parent, parent_from_manifest


@pytest.fixture
def cfg():
    return deepcopy(config.load(config.ROOT/'configs/v4r_trust_no_lookahead.yaml'))


def constant_stage(cfg, parent, time=1152., action=24):
    n=len(NAMES_UNITS); a=len(parent.manifest['action_manifest'])
    bias=np.zeros(a); bias[action]=1.
    member=dict(normalizer=dict(mean=[0.]*n,scale=[1.]*n),
                layers=[dict(weight=np.zeros((n,a)).tolist(),bias=bias.tolist())])
    guard=dict(schema='v4r-time-support/1', active_time_s=time, remaining_time_s=1200-time,
               lower=[-1e10]*n,upper=[1e10]*n,fitting_groups=['fit'])
    stage=dict(schema=L.SCHEMA,parent_policy_hash=parent.identity,
               experiment_id=parent.manifest['experiment_id'],
               action_manifest_hash=content_hash(parent.manifest['action_manifest']),
               observation_names_units=[list(x) for x in NAMES_UNITS],
               macro=deepcopy(cfg['macro']),start_rule=deepcopy(cfg['start_rule']),
               reward=deepcopy(cfg['reward']),label_continuation=cfg['v4r']['label_continuation'],
               label_hash='synthetic-behavior',fit_seed=17,margin=.01,beta=1.,
               members=[deepcopy(member) for _ in range(5)],trust_guard=guard,
               validation=dict(groups=['outer'],tuning_groups=['inner'],fitting_groups=['fit'],
                               candidates=[],passed=True))
    stage['sha256']=content_hash(stage)
    return stage


def labels_for(cfg, parent):
    rng=np.random.default_rng(9); rows=[]
    for i in range(64):
        x=rng.uniform(-.5,.5,len(NAMES_UNITS)); x[3]=48.
        for target in ('F','M'):
            case=f's{i:03}_{target}'
            for a in range(31):
                advantage=0. if a==30 else .1*(1.+x[0]) if a==24 else -.1
                rows.append(dict(schema='v4r-advantage-label/1',experiment_id=parent.manifest['experiment_id'],
                    parent_policy_hash=parent.identity,action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                    scenario_id=f's{i:03}',target_id=target,case_id=case,snapshot_hash=case,
                    action_id=a,baseline_action_id=30,observation=dict(zip([n for n,_ in NAMES_UNITS],x)),
                    advantage=advantage,baseline=dict(G=0.),candidate=dict(G=advantage)))
    return rows


def test_frozen_profile_and_complete_clock_schedule(cfg):
    validate(cfg)
    old=deepcopy(config.load(config.ROOT/'configs/v4r_morph_no_lookahead.yaml'))
    assert {k:v for k,v in cfg.items() if k not in ('v4r','experiment')} == {
        k:v for k,v in old.items() if k not in ('v4r','experiment')}
    assert training_modes(cfg)==(True,)
    assert expected_work(cfg)['maximum_alternative_suffixes']==30720
    splits=split_manifest(cfg)['splits']
    for i,t in enumerate(cfg['v4r']['trust']['decision_times_s']):
        rows=assignments(splits['train'],i,cfg)
        assert len(rows)==128 and coverage(rows)['independent_scenarios']==64
        assert {x for r in rows for x in r['times']}=={t}
        assert {r['case_id'][-1] for r in rows}=={'F','M'}
    assert set(r['scenario_id'] for r in splits['acceptance']).isdisjoint(
        r['scenario_id'] for r in splits['train'])
    assert cfg['v4r']['splits']['test']==[28000,28063]


@pytest.mark.parametrize('key,value',[('hidden',[64,64]),('acceptance_min_gain',0.),('ensemble_members',1)])
def test_unregistered_training_changes_rejected(cfg,key,value):
    cfg['v4r'][key]=value
    with pytest.raises(ValueError): validate(cfg)


def test_stage_changes_one_clock_preserves_parent_and_frozen_reload(cfg):
    parent=legacy_parent(cfg,True,'trust-fixture')
    later=L.staged_parent(parent,constant_stage(cfg,parent),cfg)
    candidate=L.staged_parent(later,constant_stage(cfg,later,time=1104,action=12),cfg)
    restored=parent_from_manifest(cfg,json.loads(json.dumps(candidate.manifest)))
    choices=[]; base=[]
    for t in range(0,1200,48):
        obs=Observation(tuple(1200-t if j==3 else 0. for j in range(len(NAMES_UNITS))))
        choices.append(candidate.choose(obs)); base.append(later.choose(obs))
        assert restored.choose(obs)==choices[-1]
    assert sum(a!=b for a,b in zip(choices,base))==1
    assert choices[-1]==24 and choices[-2]==12
    bad=constant_stage(cfg,parent);bad['trust_guard']['upper'][0]=-1.
    bad['sha256']=content_hash({k:v for k,v in bad.items() if k!='sha256'})
    guarded=L.staged_parent(parent,bad,cfg)
    obs=Observation(tuple(48. if j==3 else 0. for j in range(len(NAMES_UNITS))))
    assert guarded.choose(obs)==parent.choose(obs)==30
    bad['trust_guard']['remaining_time_s']=47
    bad['sha256']=content_hash({k:v for k,v in bad.items() if k!='sha256'})
    with pytest.raises(ValueError): L.staged_parent(parent,bad,cfg)


def test_outer_labels_cannot_change_model_support_or_chosen_margin(cfg):
    parent=legacy_parent(cfg,True,'trust-fit'); labels=labels_for(cfg,parent)
    stage=T.fit_stage(labels,parent,cfg,1700,1152,steps=100)
    v=stage['validation']; fit=set(v['fitting_groups']); tune=set(v['tuning_groups']); outer=set(v['groups'])
    assert not fit&tune and not fit&outer and not tune&outer and len(fit|tune|outer)==64
    assert len(stage['members'])==5
    for member in stage['members']:
        assert set(member['bootstrap_groups'])|set(member['oob_groups']) <= fit
    mutated=deepcopy(labels)
    for r in mutated:
        if r['scenario_id'] in outer and r['action_id']!=30:
            r['advantage']=-1000-r['action_id']
            r['candidate']['G']=r['advantage']
    again=T.fit_stage(mutated,parent,cfg,1700,1152,steps=100)
    assert stage['members']==again['members'] and stage['margin']==again['margin']
    assert stage['trust_guard']==again['trust_guard']
    assert stage['validation']['candidates']==again['validation']['candidates']
    assert again['validation']['passed'] is False
    assert stage['label_hash']!=again['label_hash']
    labels[0]['observation']['remaining_time']=96.
    with pytest.raises(ValueError): T.fit_stage(labels,parent,cfg,1700,1152,steps=100)


def test_eight_rounds_and_verified_freeze_without_fixed_rl(cfg,tmp_path,monkeypatch):
    manifest={'id':'trust-test'};calls=[];frozen=[]
    def train(out,man,cfg,splits,seed,morph,n,workers,budget):
        assert morph
        calls.append(n)
        for i in range(n):
            p=runner._round_path(out,seed,morph,i);p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.write_text('{}')
        return legacy_parent(cfg,morph,man['id']),[dict(accepted=False,reason='GROUPED_DECISION_GATE')]*n
    monkeypatch.setattr(runner,'train_rounds',train)
    monkeypatch.setattr(runner,'freeze_policy',lambda *args:frozen.append(args[-1]))
    monkeypatch.setattr(runner,'load_frozen_policy',lambda *args:frozen[0])
    budget=SimpleNamespace(admission=lambda *a:dict(start_round=True))
    result=day.train_day(tmp_path,manifest,cfg,{},2,budget,
                         {'mode_rounds':{'morph':{'total_s':10}},'final_test_estimate_s':10})
    assert calls==list(range(1,9))+[8]
    assert result['result']['morph']['rounds']==8
    day.verify_training(tmp_path,manifest,cfg,{},2,budget,result)


def test_rejected_clock_labels_stay_separate_on_next_round_and_resume(cfg,tmp_path,monkeypatch):
    splits=split_manifest(cfg); seen=[]
    class Store:
        def __init__(self,*args):pass
        def labels_for_parent(self,parent,compact,allowed_states):
            assert len(allowed_states)==1
            case,t=allowed_states[0];seen.append((case,t))
            return [dict(case_id=case,t=t,snapshot_hash=content_hash([case,t]),
                         scenario_id=case[:-2],target_id=case[-1],action_id=a,
                         scientific_label_sha256=content_hash([case,t,a])) for a in range(31)]
    def batch(out,manifest,cfg,parent,cases,times,*args):
        case=cases[0];t=times[case['case_id']][0]
        return dict(reached=[dict(case_id=case['case_id'],t=t,scenario_id=case['scenario_id'])],
                    unreachable=[],reachable_states=1,unreachable_states=127)
    monkeypatch.setattr(runner,'V4RStore',Store)
    monkeypatch.setattr(runner,'_label_batch',batch)
    args=(tmp_path,{'id':'trust-resume'},cfg,splits,17,True,2,1,SimpleNamespace(stop=lambda:False))
    _,rows=runner.train_rounds(*args)
    assert [r['labels_current_parent'] for r in rows]==[31,31]
    assert [t for _,t in seen]==[1152.,1104.]
    monkeypatch.setattr(runner,'_label_batch',lambda *a:pytest.fail('resume relaunched physics'))
    assert runner.train_rounds(*args)[1]==rows


@pytest.mark.parametrize('gain,extra_failure,lower,status',[
    (.02,False,.001,'SUCCESS'),(.001,False,.0001,'NEEDS_REVISION'),
    (.02,True,.001,'NEEDS_REVISION'),(.02,False,-.01,'NEEDS_REVISION')])
def test_final_success_requires_original_gates_and_positive_cluster_interval(
        cfg,tmp_path,monkeypatch,gain,extra_failure,lower,status):
    from target_rl.v4r import stage_integrity, day_report
    base={'case':dict(G=0.,hit=False,physical_violation=False,total_failure=False)}
    candidate={'case':dict(G=gain,hit=True,physical_violation=False,total_failure=extra_failure)}
    monkeypatch.setattr(stage_integrity,'verify_evaluation',lambda *a:dict(
        legacy_morph=base,strong_pc_morph=base,rl_morph_s17=candidate))
    monkeypatch.setattr(day_report,'paired',lambda *a:dict(G_95pct_two_sided=[lower,.03]))
    assert T.final_decision(tmp_path,{'id':'trust-final'},cfg,[],{})['status']==status

"""Authorized safety-profile change, complete method set and no fixed-RL dispatch."""
from copy import deepcopy
import json

import pytest

from target_rl import config
from target_rl.v4r import day, runner
from target_rl.v4r.contracts import validate, expected_work
from target_rl.v4r.profiles import method_specs, training_modes, profile_files


@pytest.fixture
def cfg():
    return deepcopy(config.load(config.ROOT/'configs/v4r_morph_no_lookahead.yaml'))


def test_nola_runtime_changes_only_guard_switch(cfg):
    validate(cfg)
    old = json.loads((config.ROOT/'configs/runtime_v4r_full.json').read_text())
    new = json.loads((config.ROOT/cfg['chain']['runtime']).read_text())
    assert old['safety_options']['lookahead_enabled'] is True
    assert new['safety_options']['lookahead_enabled'] is False
    new['safety_options']['lookahead_enabled'] = True
    assert new == old
    assert cfg['chain']['true_ocp_fallback'] is True
    assert training_modes(cfg) == (True,)
    assert set(x[0] for x in method_specs(cfg)) == {
        'legacy_fixed','strong_pc_fixed','legacy_morph','strong_pc_morph','rl_morph_s17'}
    assert expected_work(cfg)['maximum_alternative_suffixes'] == 5760
    assert expected_work(cfg)['final_test_flights'] == 640
    assert all((config.ROOT/p).is_file() for p in profile_files(cfg))


@pytest.mark.parametrize('section,key,value', [
    ('chain','runtime','configs/runtime_v4r_full.json'),
    ('chain','true_ocp_fallback',False), ('mission','inner_dt_s',1.),
    ('v4r','ensemble_members',1), ('v4r','max_api_rounds',12),
    ('reward','violation',-1.)])
def test_nola_rejects_unapproved_changes(cfg,section,key,value):
    cfg[section][key]=value
    with pytest.raises(ValueError): validate(cfg)


def test_forecast_excludes_fixed_training_but_reserves_fixed_controls(cfg):
    from target_rl.v4r.day_benchmark import forecast
    m=dict(full_worker_s=100., pc_worker_s=200., suffix_worker_s_per_sim_s=.1,efficiency=.8)
    bench=dict(modes={'morph':dict(m), 'fixed':dict(m)})
    a=forecast(cfg,bench,48)
    assert set(a['mode_rounds']) == {'morph'}
    assert a['final_test_flights'] == 640
    assert a['final_test_estimate_s'] == pytest.approx(1.25*128*700/(48*.8))
    bench['modes']['fixed']['pc_worker_s'] += 100
    assert forecast(cfg,bench,48)['final_test_estimate_s'] > a['final_test_estimate_s']


def test_train_and_freeze_never_dispatch_fixed_rl(cfg,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from target_rl.v4r.rollout import legacy_parent
    from target_rl.plan_identity import content_hash
    manifest={'id':content_hash({'test':'nola'})}
    calls=[]; frozen=[]
    def train(out,man,cfg,splits,seed,morph,n,workers,budget):
        assert morph is True
        calls.append(n)
        for i in range(n):
            p=runner._round_path(out,seed,morph,i)
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists(): p.write_text('{}')
        return legacy_parent(cfg,morph,man['id']), [dict(accepted=False,reason='REJECTED')]*n
    def freeze(out,man,cfg,seed,morph,parent):
        assert morph is True
        frozen.append(parent)
    monkeypatch.setattr(runner,'train_rounds',train)
    monkeypatch.setattr(runner,'freeze_policy',freeze)
    monkeypatch.setattr(runner,'load_frozen_policy',lambda *a:frozen[0])
    budget=SimpleNamespace(admission=lambda *a:dict(start_round=True))
    estimate={'mode_rounds':{'morph':{'total_s':10}},'final_test_estimate_s':10}
    result=day.train_day(tmp_path,manifest,cfg,{},2,budget,estimate)
    assert calls == [1,2,3,3] and len(frozen)==1
    assert set(result['result'])=={'morph'}
    assert result['result']['morph']['rounds']==3 and result['status']=='NO_ACCEPTED_IMPROVEMENT'
    day.verify_training(tmp_path,manifest,cfg,{},2,budget,result)
    result['result']['fixed']=result['result']['morph']
    from target_rl.plan_identity import IdentityMismatch
    with pytest.raises(IdentityMismatch):
        day.verify_training(tmp_path,manifest,cfg,{},2,budget,result)


def test_nola_report_plots_do_not_require_or_invent_fixed_rl(cfg,tmp_path):
    from target_rl.v4r.report import _plots
    summary={name:dict(hit_rate=.5,mean_G=.1) for name,*_ in method_specs(cfg)}
    pairs=[dict(mean_hit_difference=.1,bonferroni_97_5pct_two_sided=[0.,.2])]*2
    figures=_plots(tmp_path,summary,pairs,[17],morph_only=True)
    assert len(figures)==2 and all((tmp_path/name).stat().st_size>1000 for name in figures)

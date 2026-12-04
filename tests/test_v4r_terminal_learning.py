import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest

from target_rl.v4r import terminal_learning as T
from target_rl.v4r.terminal_guard import expected_config
from target_rl.v4r.observation import NAMES_UNITS, names_units, pc_values, Observation
from target_rl.v4r.rollout import initial_parent
from target_rl.v4r.trust_checks import _constant_stage
from target_rl.v4r.learning import staged_parent
from target_rl.v4r.trust_learning import guarded_choose


def test_terminal_gradient_includes_absolute_error_and_differential_heads():
    from target_rl.v4r.action_learning import loss_grad,descriptors
    rng=np.random.default_rng(91)
    p=[(rng.normal(size=(10,4))*.1,rng.normal(size=4)*.1),(rng.normal(size=(4,4))*.1,np.zeros(4))]
    x=rng.normal(size=(5,3));y=rng.normal(size=(5,4,32));a=np.array([0,1,31,1,0])
    af=descriptors();sw=np.array([1.,3.,1.,3.,1.])
    loss,grads=loss_grad(p,x,y,a,af,.001,sw)
    for layer,j,k in [(0,1,2),(1,2,0),(1,1,2),(1,0,3)]:
        left=copy.deepcopy(p);right=copy.deepcopy(p);eps=1e-6
        left[layer][0][j,k]+=eps;right[layer][0][j,k]-=eps
        num=(loss_grad(left,x,y,a,af,.001,sw)[0]-loss_grad(right,x,y,a,af,.001,sw)[0])/(2*eps)
        assert num==pytest.approx(grads[layer][0][j,k],abs=1e-8)


def test_terminal_profile_preserves_physics_and_reward():
    from target_rl.v4r.hitguard import expected_config as old
    a,b=expected_config(),old()
    for key in a:
        if key not in ('v4r','experiment'): assert a[key]==b[key]
    assert a['v4r']['splits']['test']==[34000,34063]
    assert a['v4r']['splits']['acceptance']==[35000,35127]
    assert len(names_units(a))==38 and len(names_units(b))==30


def test_pc_features_only_read_current_controller_state():
    state={'joint':{'u':[.3,.6,.95,0.,.2,1.], 'next_cycle':600.}}
    original=copy.deepcopy(state)
    assert pc_values(state,576.)==(.3,.6,.95,0.,.2,1.,1.,24.)
    assert state==original
    assert pc_values(None,0.)[-2:]==(0.,0.)
    obs=Observation(tuple(range(38)),names_units(expected_config()))
    assert len(obs.as_dict())==38 and 'pc_plan_r0' in obs.as_dict()


def test_terminal_schedule_all_scenarios_both_targets_no_missing_options():
    from target_rl.v4r.profiles import assignments,workload
    cfg=expected_config()
    cases=[dict(case_id=f'{g}_{s}',scenario_id=f'L2_{g}',target_id=f't_{g}_{s}',stratum=s)
           for g in range(128) for s in ('F','M')]
    for i,t in enumerate(cfg['v4r']['trust']['decision_times_s']):
        rows=assignments(cases,i,cfg)
        assert len(rows)==256 and len({r['scenario_id'] for r in rows})==128
        assert {tuple(r['times']) for r in rows}=={(float(t),)}
    assert workload(cfg)['maximum_alternative_suffixes']==256*31*8


def test_forecast_counts_full_state_batch_and_reserves_shared_fit_time():
    from target_rl.v4r.day_benchmark import forecast
    from target_rl.v4r.hitguard import expected_config as old
    m=dict(efficiency=.8,full_worker_s=40.,pc_worker_s=45.,suffix_worker_s_per_sim_s=.05)
    benchmark={'modes':{'morph':m,'fixed':m}}
    a=forecast(expected_config(),benchmark,48)
    b=forecast(old(),benchmark,48)
    assert a['mode_rounds']['morph']['labels_s']==pytest.approx(2*b['mode_rounds']['morph']['labels_s'])
    assert a['mode_rounds']['morph']['fit_misc_s']==300.
    assert b['mode_rounds']['morph']['fit_misc_s']==60.
    assert a['final_test_estimate_s']==b['final_test_estimate_s']


def test_terminal_fixture_reloads_and_rejects_legacy_schema():
    cfg=expected_config();p=initial_parent(cfg,True,'engineering-id')
    s=_constant_stage(cfg,p,1152.,24)
    child=staged_parent(p,s,cfg)
    x=np.zeros(38);x[3]=48.
    o=Observation(tuple(x),names_units(cfg))
    assert child.choose(o)==24
    reload=staged_parent(p,json.loads(json.dumps(s)),cfg)
    assert reload.identity==child.identity and reload.choose(o)==24
    x[3]=144.;assert child.choose(Observation(tuple(x),names_units(cfg)))==31
    bad=copy.deepcopy(s);bad['terminal_guard']['endpoint_spread_beta']=2
    from target_rl.plan_identity import content_hash
    bad['sha256']=content_hash({k:v for k,v in bad.items() if k!='sha256'})
    with pytest.raises(ValueError,match='terminal supervision'):
        staged_parent(p,bad,cfg)


def test_predicted_successful_parent_is_not_overridden(monkeypatch):
    cfg=expected_config();p=initial_parent(cfg,True,'engineering-id')
    s=_constant_stage(cfg,p,1152.,24)
    x=np.zeros((1,38));x[:,3]=48.
    original=T._predict
    def parent_inside(m,x,a0):
        result=original(m,x,a0);result[:,2:,31]=.1
        return result
    monkeypatch.setattr(T,'_predict',parent_inside)
    assert guarded_choose(s,x,np.array([31])).tolist()==[31]


def test_terminal_member_save_load_and_parent_zero():
    rng=np.random.default_rng(3);x=rng.normal(size=(12,3));y=rng.normal(size=(12,4,32))
    a=np.full(12,31);y[:,:2,31]=0
    groups=np.repeat(np.arange(6),2)
    m=T.fit_member(x,y,a,groups,17,hidden=(4,4),steps=4,checkpoint_every=2,parent_hit=np.tile([False,True],6))
    q=T._predict(m,x,a);loaded=T._predict(json.loads(json.dumps(m)),x,a)
    assert np.array_equal(q,loaded)
    assert np.all(q[:,:2,31]==0)
    assert set(m['oob_groups']).isdisjoint(m['bootstrap_groups'])
    assert m['heads']==['G','H','asinh_dD','asinh_dV']

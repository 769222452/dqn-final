from copy import deepcopy
import json
import numpy as np
import pytest

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r import action_learning as A, decision_learning as D, learning as L
from target_rl.v4r.decision_profile import expected_config
from target_rl.v4r.observation import names_units, Observation
from target_rl.v4r.rollout import initial_parent, parent_from_manifest
from target_rl.v4r.trust_learning import guarded_choose
from target_rl.v4r.trust_checks import _constant_stage


def data(n=80):
    rng=np.random.default_rng(23)
    x=rng.normal(size=(n,38)); x[:,3]=48.
    target=rng.normal(size=(n,4,32))*.1
    target[:,1]=0.; target[:,:2,31]=0.
    target[:,0,4]=.3+.05*x[:,0]; target[:,1,4]=1.
    return dict(X=x,Y=target,A=target[:,0],H=target[:,1],a0=np.full(n,31),
                groups=np.repeat([f'group{i}' for i in range(n//2)],2),
                baseline_hit=np.zeros(n,bool),label_hash=content_hash(target.tolist()))


def test_frozen_revision_preserves_all_physics_reward_and_splits():
    from target_rl.v4r.terminal_guard import expected_config as previous
    from target_rl.v4r.contracts import validate
    from target_rl.v4r.profiles import assignments,workload,profile_files
    cfg,old=expected_config(),previous();validate(cfg)
    assert config.load(config.ROOT/'configs/v4r_decision_no_lookahead.yaml')==cfg
    for key in old:
        if key not in ('v4r','experiment'):assert cfg[key]==old[key]
    assert cfg['v4r']['splits']==old['v4r']['splits']
    assert cfg['v4r']['terminal_guard']['require_endpoint_risk_improvement'] is False
    assert cfg['v4r']['ensemble_members']==5 and workload(cfg)['states_per_batch_max']==256
    assert 'PROTOCOL_DECISION.md' in profile_files(cfg)[0]
    changed=deepcopy(cfg);changed['v4r']['decision_learning']['ranking_weight']=9.
    with pytest.raises(ValueError,match='frozen'):validate(changed)


def test_action_weighting_keeps_all_labels_and_separates_rescues_losses():
    y=np.zeros((2,4,32));y[0,0,0]=1.;y[0,1,0]=1.
    y[0,0,1]=-1.;y[0,1,1]=-1.;y[0,0,2]=.1;y[0,0,3]=-.1
    w=D.action_weights(y)
    assert np.all(w>0) and np.allclose(w.sum(1),1)
    assert w[0,0]>w[0,4] and w[0,0]==w[0,1]
    assert np.allclose(w[1],1/32)


def test_balanced_pairwise_loss_gradient_and_parent_differencing():
    rng=np.random.default_rng(10);x=rng.normal(size=(4,3));y=rng.normal(size=(4,4,32))
    y[:,1]=rng.choice([-1.,0.,1.],size=(4,32));a0=np.array([31,30,4,0])
    p=[(rng.normal(size=(10,5))*.1,np.zeros(5)),(rng.normal(size=(5,4))*.1,np.zeros(4))]
    args=(x,y,a0,A.descriptors(),.001,np.array([1.,2.,1.,3.]),.25)
    _,gradient=D.loss_grad(p,*args)
    for layer,j,k in [(0,0,1),(0,8,2),(1,1,0),(1,2,1),(1,3,2),(1,4,3)]:
        left,right=deepcopy(p),deepcopy(p);eps=1e-6
        left[layer][0][j,k]+=eps;right[layer][0][j,k]-=eps
        numeric=(D.loss_grad(left,*args)[0]-D.loss_grad(right,*args)[0])/(2*eps)
        assert numeric==pytest.approx(gradient[layer][0][j,k],abs=1e-8)


def test_checkpoint_prioritizes_actual_nonharmful_gain_over_global_error():
    neutral=dict(scenario_mean_advantage=0.,net_hit_change=0)
    gain=dict(scenario_mean_advantage=.05,net_hit_change=1)
    harmful=dict(scenario_mean_advantage=.1,net_hit_change=-1)
    assert D.checkpoint_key(gain,.9,300)>D.checkpoint_key(neutral,.1,100)
    assert D.checkpoint_key(gain,.9,300)>D.checkpoint_key(harmful,.1,200)
    assert D.checkpoint_key(neutral,.1,100)>D.checkpoint_key(neutral,.2,200)


def test_terminal_head_predictions_cannot_veto_revised_action(monkeypatch):
    cfg=expected_config();parent=initial_parent(cfg,True,'test')
    stage=_constant_stage(cfg,parent,1152.,24)
    x=np.zeros((1,38));x[:,3]=48.
    original=A.predict
    def misleading_endpoints(member,x,a0):
        values=original(member,x,a0)
        values[:,2:]=1000.;values[:,2:,31]=0.
        values[:,1]=-100.;values[:,1,31]=0.
        return values
    monkeypatch.setattr(A,'predict',misleading_endpoints)
    assert guarded_choose(stage,x,np.array([31])).tolist()==[24]
    stage['abstain']=True
    assert guarded_choose(stage,x,np.array([31])).tolist()==[31]


def test_group_support_excludes_whole_scenarios_and_checks_time():
    cfg=expected_config();d=data();guard=D.make_support(d['X'],d['groups'],1152.,cfg)
    D.validate_support(guard,cfg)
    ref=np.array(guard['references']);groups=np.array(guard['reference_groups'])
    for i in range(len(ref)):
        distances=np.sqrt(np.mean((ref[groups!=groups[i]]-ref[i])**2,axis=1))
        assert guard['fit_group_excluded_nearest'][i]==pytest.approx(distances.min())
    assert D.support_mask(guard,d['X']).all()
    bad=d['X'][:3].copy();bad[0,0]=1e9;bad[1,0]=np.nan;bad[2,3]=96.
    assert not D.support_mask(guard,bad).any()


def test_outer_data_cannot_tune_weights_support_or_thresholds():
    cfg=expected_config();d=data();p=initial_parent(cfg,True,'independent-replay')
    stage=D.fit_stage_data(d,p,cfg,1700,1152.,steps=8)
    held=np.isin(d['groups'],stage['validation']['groups']);mutated=deepcopy(d)
    mutated['Y'][held]*=-50;mutated['X'][held,0]+=1000
    mutated['label_hash']=content_hash(mutated['Y'].tolist())
    other=D.fit_stage_data(mutated,p,cfg,1700,1152.,steps=8)
    for key in ['members','trust_guard','beta','margin','abstain']:
        assert stage[key]==other[key]
    assert stage['validation']['candidates']==other['validation']['candidates']
    fit=set(stage['validation']['fitting_groups']);outer=set(stage['validation']['groups'])
    tune=set(stage['validation']['tuning_groups'])
    assert not fit&outer and not tune&outer and not fit&tune
    for member in stage['members']:
        assert set(member['bootstrap_groups'])|set(member['oob_groups'])<=fit
        assert not set(member['bootstrap_groups'])&set(member['oob_groups'])


def test_revised_stage_reload_and_training_identity_are_frozen():
    cfg=expected_config();p=initial_parent(cfg,True,'identity')
    stage=_constant_stage(cfg,p,1152.,24)
    child=L.staged_parent(p,stage,cfg)
    restored=parent_from_manifest(cfg,json.loads(json.dumps(child.manifest)))
    x=np.zeros(38);x[3]=48.;obs=Observation(tuple(x),names_units(cfg))
    assert restored.identity==child.identity and restored.choose(obs)==24
    x[3]=144.;assert restored.choose(Observation(tuple(x),names_units(cfg)))==31
    bad=deepcopy(stage);bad['members'][0]['decision_training']['ranking_weight']=7.
    bad['sha256']=content_hash({k:v for k,v in bad.items() if k!='sha256'})
    with pytest.raises(ValueError,match='training identity'):L.staged_parent(p,bad,cfg)


def test_member_serialization_and_complete_budget():
    cfg=expected_config();d=data(12)
    member=D.fit_member(d['X'],d['Y'],d['a0'],d['groups'],17,
                        cfg['v4r']['decision_learning'],steps=4,parent_hit=d['baseline_hit'])
    reloaded=json.loads(json.dumps(member))
    assert member['trained_steps']==4 and len(member['checkpoint_history'])==1
    assert np.array_equal(A.predict(member,d['X'],d['a0']),A.predict(reloaded,d['X'],d['a0']))
    assert np.all(A.predict(member,d['X'],d['a0'])[:,:2,31]==0)


def test_no_actual_tuning_gain_yields_explicit_parent_fallback():
    cfg=expected_config();d=data();d['Y'][:,:2]=0.
    d['A']=d['Y'][:,0];d['H']=d['Y'][:,1]
    stage=D.fit_stage_data(d,initial_parent(cfg,True,'no-gain'),cfg,1700,1152.,steps=3)
    assert stage['abstain'] and not stage['validation']['passed']
    assert np.array_equal(guarded_choose(stage,d['X'],d['a0']),d['a0'])


def test_replay_os_lock_blocks_duplicates_and_releases_after_exception(tmp_path):
    from target_rl.v4r.decision_replay import _round_lock
    path=tmp_path/'round.lock'
    with pytest.raises(RuntimeError,match='interrupted'):
        with _round_lock(path):
            if __import__('os').name=='nt':
                with pytest.raises(OSError):
                    with _round_lock(path):pass
            raise RuntimeError('interrupted')
    with _round_lock(path):pass

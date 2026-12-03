"""New-profile isolation, complete PC state, and actual learned action coverage."""
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r import pcinit as P
from target_rl.v4r.contracts import validate, expected_work, split_manifest
from target_rl.v4r.actions import action_manifest, low_level_action
from target_rl.v4r.rollout import initial_parent, legacy_parent, parent_from_manifest
from target_rl.v4r.observation import Observation, NAMES_UNITS
from target_rl.v4r.learning import staged_parent, dataset
from target_rl.v4r.trust_checks import _constant_stage


def test_new_profile_changes_initializer_not_inherited_physics():
    cfg=P.expected_config(); validate(cfg)
    assert config.load(config.ROOT/'configs/v4r_pcinit_no_lookahead.yaml')==cfg
    old=config.load(config.ROOT/'configs/v4r_trust_no_lookahead.yaml')
    for key in set(cfg)-{'experiment','v4r'}:
        assert cfg[key]==old[key]
    assert len(action_manifest(cfg,True))==32
    assert action_manifest(cfg,True)[:31]==action_manifest(old,True)
    assert len(action_manifest(cfg,False))==6
    assert expected_work(cfg)['maximum_alternative_suffixes']==128*31*8
    assert expected_work(cfg)['final_test_flights']==640
    splits=split_manifest(cfg)['splits']
    assert {r['scenario']['seed'] for r in splits['test']}==set(range(30000,30064))
    assert {r['scenario']['seed'] for r in splits['acceptance']}==set(range(29000,29128))
    changed=deepcopy(cfg);changed['v4r']['acceptance_min_gain']=0.
    with pytest.raises(ValueError):validate(changed)


def test_legacy_baseline_and_new_pc_initializer_reload_separately():
    cfg=P.expected_config()
    legacy=legacy_parent(cfg,True,'new'); pc=initial_parent(cfg,True,'new')
    observation=Observation(tuple(48. if i==3 else 0. for i in range(len(NAMES_UNITS))))
    assert legacy.choose(observation)==30 and pc.choose(observation)==31
    assert legacy.identity!=pc.identity
    assert 'initializer' not in legacy.manifest
    for root in (legacy,pc):
        restored=parent_from_manifest(cfg,json.loads(json.dumps(root.manifest)))
        assert restored.identity==root.identity and restored.choose(observation)==root.choose(observation)
    learned=staged_parent(pc,_constant_stage(cfg,pc,1152.,24),cfg)
    restored=parent_from_manifest(cfg,json.loads(json.dumps(learned.manifest)))
    assert restored.choose(observation)==24
    earlier=Observation(tuple(96. if i==3 else 0. for i in range(len(NAMES_UNITS))))
    assert restored.choose(earlier)==31
    old=config.load(config.ROOT/'configs/v4r_trust_no_lookahead.yaml')
    with pytest.raises(ValueError):parent_from_manifest(old,pc.manifest)


def test_complete_controller_json_state_and_rebound_predictor():
    env=SimpleNamespace(cl_t=.04)
    controller=P.restore_controller(env)
    controller.u=np.array([.3,.45,.8,0.,.4,.2]);controller.legacy.u=controller.u.copy()
    controller.next_cycle=624.;controller.cycles=13
    controller.n_predictions=21;controller.legacy.n_predictions=21
    saved=P.dump_controller(controller)
    restored=P.restore_controller(env,json.loads(json.dumps(saved)))
    assert P.dump_controller(restored)==saved
    assert restored.legacy._predict.__self__ is restored
    controller.u[0]=.7
    assert restored.u[0]==.3
    modified=deepcopy(saved);modified['joint']['next_cycle']=0.
    with pytest.raises(ValueError):P.restore_controller(env,modified)
    del modified['joint']['next_cycle'];modified['sha256']=content_hash({k:v for k,v in modified.items() if k!='sha256'})
    with pytest.raises(ValueError):P.restore_controller(env,modified)
    controller.unreviewed_state=1
    with pytest.raises(ValueError):P.dump_controller(controller)


def test_pc_macro_persists_warm_start_in_flight_snapshot_attributes(monkeypatch):
    env=SimpleNamespace(cl_t=.04,morph=True,t=0.)
    def action(self,env):
        self.u[0]+=.01;self.legacy.u=self.u.copy();self.next_cycle=env.t+48
        return round(self.u[0]*100)
    monkeypatch.setattr(P.JointController,'action',action)
    cfg=P.expected_config(); pc=action_manifest(cfg,True)[31]
    assert low_level_action(env,pc,cfg)==81
    restored=SimpleNamespace(**json.loads(json.dumps(vars(env))))
    assert low_level_action(restored,pc,cfg)==82
    assert low_level_action(env,pc,cfg)==82
    assert restored._v4r_pc_state==env._v4r_pc_state


def test_new_pc_action_requires_its_own_label_for_every_state():
    cfg=P.expected_config();parent=initial_parent(cfg,True,'coverage')
    rows=[]
    for a in range(32):
        rows.append(dict(schema='v4r-advantage-label/1',experiment_id='coverage',
            parent_policy_hash=parent.identity,action_manifest_hash=content_hash(parent.manifest['action_manifest']),
            scenario_id='s0',target_id='F',case_id='s0_F',snapshot_hash='snap',
            action_id=a,baseline_action_id=31,observation={n:0. for n,_ in NAMES_UNITS},
            advantage=0. if a==31 else -.1,baseline=dict(G=0.),candidate=dict(G=0. if a==31 else -.1)))
    assert dataset(rows,parent,cfg)['A'].shape[1]==32
    with pytest.raises(ValueError):dataset(rows[:-1],parent,cfg)


def test_training_only_diagnostic_keeps_both_targets_and_every_action():
    from target_rl.v4r.pcinit_probe import select_cases, summarize
    cfg=P.expected_config(); parent=initial_parent(cfg,True,'probe')
    cases=[dict(case_id=f'train_{i}_{target}',scenario_id=f's{i}',target=target)
           for i in range(128) for target in ('F','M')]
    selected=select_cases(cases,cfg['v4r']['pcinit'])
    assert selected==select_cases(cases[::-1],cfg['v4r']['pcinit'])
    assert len(selected)==32 and len({r['scenario_id'] for r in selected})==16
    base=dict(G=0.,hit=False,failure_category='COMPLETED_MISS')
    labels=[dict(case_id='train_0_F',scenario_id='s0',t=576.,action_id=a,
                 baseline_action_id=31,baseline=base,
                 candidate=dict(G=(.5 if a==24 else 0. if a==31 else -.2),hit=a==24,
                                failure_category='COMPLETED_HIT' if a==24 else 'COMPLETED_MISS'),
                 advantage=.5 if a==24 else 0. if a==31 else -.2) for a in range(32)]
    result=summarize(labels,[576.,960.,1152.],parent)
    assert result['by_time']['576.0']['states_with_hit_available']==1
    assert result['by_time']['960.0']['reached_states']==0
    assert result['states'][0]['best_action']==24
    assert result['states'][0]['negative']==30
    assert result['label_count']==32
    with pytest.raises(RuntimeError):summarize(labels[:-1],[576.],parent)
    labels[31]['advantage']=.01
    with pytest.raises(RuntimeError):summarize(labels,[576.],parent)

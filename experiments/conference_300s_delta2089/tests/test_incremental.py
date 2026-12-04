from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from certified_flight import CL_ACTIONS
from certified_flight.aero import AeroDatabase
from experiments.conference_300s_delta2089 import common,ensemble,incremental_policy as P
from experiments.conference_300s_delta2089.policy_stage import validate_coverage
from experiments.conference_300s_delta2089.surrogate_stage import physical_config,Teacher2091

def env(t=0):
    return SimpleNamespace(x=np.array([40000.,2400.,-.01,0.]),alpha=.05,t=float(t))

def network(action):
    b=np.zeros(5);b[action]=2.
    mem=[(np.zeros((6,5)).tolist(),b.tolist())]
    return [dict(kind='model',members=[deepcopy(mem) for _ in range(5)],margin=.25,times=[0.],window=300.)]

def test_all_increment_targets_stay_in_original_19_levels():
    assert len(CL_ACTIONS)==19
    for previous in range(19):
        for action,delta in enumerate(P.INCREMENTS):
            assert P.target_index(previous,action)==max(0,min(18,previous+delta))

@pytest.mark.parametrize('bad',[-1,5,99])
def test_invalid_increment_rejected(bad):
    with pytest.raises(ValueError):P.target_index(5,bad)

def test_index_increment_preserves_nonuniform_physical_CL_steps():
    assert CL_ACTIONS[P.target_index(CL_ACTIONS.index(.06),3)]==.07
    assert CL_ACTIONS[P.target_index(CL_ACTIONS.index(.025),3)]==.03

def test_only_accumulates_every_12_seconds():
    e=env();p=P.IncrementalPolicy(network(3),e)
    assert p.decide()==6
    for t in (0.,3.,6.,9.):
        e.t=t;assert p.decide()==6
    e.t=12.;assert p.decide()==7
    assert len(p.decisions)==2

def test_hold_preserves_accumulated_command_after_intervention():
    e=env();p=P.IncrementalPolicy([],e,override=(0.,4))
    assert p.decide()==7
    e.t=12.;assert p.decide()==7
    e.t=24.;assert p.decide()==7

def test_boundary_saturation_no_hidden_windup():
    e=env();p=P.IncrementalPolicy(network(4),e)
    for k in range(20):e.t=k*12.;p.decide()
    assert p.command_index==18
    p.chain=network(1);e.t+=12.
    assert p.decide()==17

def test_memory_resume_preserves_exact_subperiod_and_future_actions():
    e=env();p=P.IncrementalPolicy(network(3),e);p.decide();e.t=9.
    restored=P.IncrementalPolicy(json.loads(json.dumps(p.chain)),e,memory=json.loads(json.dumps(p.memory())))
    for t in (9.,12.,15.,24.,36.):
        e.t=t;assert restored.decide()==p.decide()
        assert restored.memory()==p.memory()

def test_fork_override_never_mutates_parent_accumulator():
    e=env();parent=P.IncrementalPolicy([],e);parent.decide();e.t=12.
    memory=parent.memory();branch=P.IncrementalPolicy([],e,memory=memory,override=(12.,4))
    assert branch.decide()==7
    assert parent.memory()==memory
    assert parent.decide()==5

def test_command_state_is_visible_to_network():
    f0=P.features(env(),5);f1=P.features(env(),7)
    assert np.array_equal(f0[:5],f1[:5]) and f0[5]!=f1[5]
    assert len(f0)==6

def test_parent_redecides_after_override_on_changed_state():
    # Positive altitude chooses +1; a changed negative altitude chooses -1.
    W=np.zeros((6,5));W[0,3]=10;W[0,1]=-10
    mem=[(W.tolist(),np.zeros(5).tolist())]
    chain=[dict(kind='model',members=[mem]*5,margin=.25,times=[0.],window=300.)]
    e=env();e.x[0]=41000
    p=P.IncrementalPolicy(chain,e,override=(0.,2));assert p.decide()==5
    e.t=12.;e.x[0]=39000
    assert p.decide()==4

def test_coverage_rejects_missing_or_different_states():
    rows=[dict(t=0.,action=a,snapshot_sha256='same',base_action=2,baseline={'G':.4}) for a in range(5)]
    validate_coverage(rows,[0.])
    with pytest.raises(ValueError,match='Incomplete'):validate_coverage(rows[:-1],[0.])
    rows[0]['snapshot_sha256']='different'
    with pytest.raises(ValueError,match='different exact'):validate_coverage(rows,[0.])

def test_coverage_rejects_nondeterministic_baselines():
    rows=[dict(t=0.,action=a,snapshot_sha256='same',base_action=2,baseline={'G':.4}) for a in range(5)]
    rows[1]['baseline']['G']=.41
    with pytest.raises(ValueError,match='baselines disagree'):validate_coverage(rows,[0.])

def test_failed_physical_branch_retains_negative_training_target():
    labels=[dict(features=[0.]*6,action=a,advantage=-.3 if a==4 else 0.) for a in range(5)]
    X,A,M,W=ensemble.label_matrix(labels)
    assert X.shape==(1,6) and M.all() and A.shape==(1,5)
    assert A[0,4]==-ensemble.CLIP

def test_five_network_freeze_reload_same_choice():
    chain=network(1);loaded=json.loads(json.dumps(chain))
    f=P.features(env(),5)
    assert P.select_increment(chain,f)==P.select_increment(loaded,f)==1

def test_allowed_candidates_match_previous_diagnosis():
    ids=common.allowed_ids()
    assert len(ids)==len(set(ids))==2089
    assert not set(ids)&set(common.EXCLUDED)
    assert 'ladder_00081' in ids and common.START=='F8D_01412'
    db=AeroDatabase(common.ROOT/common.SNAPSHOT,allowed_ids=ids)
    for m,cl in ((7.6,.025),(8.,.015),(8.,.06)):
        assert db.generate(m,cl)['geometry_id'] in ids
    assert physical_config()['allowed_geometry_ids']==ids

def test_protocol_has_only_requested_morph_arm():
    p=json.loads(Path(__file__).parents[1].joinpath('protocol.json').read_text())
    assert p['modes']==['morph'] and not p['evaluation']['include_constant_baseline']
    assert p['training']['continuation']=='closed-loop'
    assert p['training']['increment_indices']==[-2,-1,0,1,2]
    assert p['mission_s']==300

def test_branch_oracle_callbacks_keep_independent_evidence(tmp_path):
    from types import SimpleNamespace
    from copy import deepcopy
    from experiments.conference_300s_delta2089.flight_jobs import fork_with_evidence
    class Parent:
        def __init__(self):
            self.env=SimpleNamespace(event_sink=lambda e:None,artifact_sink=lambda *a:None)
        def fork(self,folder):return deepcopy(self)
    parent=Parent()
    b=fork_with_evidence(parent,tmp_path/'baseline')
    a=fork_with_evidence(parent,tmp_path/'alternative')
    b.env.event_sink(dict(attempt=1,case='baseline'))
    a.env.event_sink(dict(attempt=1,case='alternative'))
    for name,branch in [('baseline',b),('alternative',a)]:
        event=tmp_path/name/'oracle/a000001/event.json'
        assert json.loads(event.read_text())['case']==name
        plan=SimpleNamespace(alpha=np.zeros(2),times=np.arange(2),x=np.zeros((2,4)),dual={})
        branch.env.artifact_sink(dict(attempt=1),'pre',plan,{})
        assert (event.parent/'pre/solver_plan.npz').exists()
    assert not (tmp_path/'oracle').exists()

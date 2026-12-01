"""Scenario pairing, failure accounting and honest incomplete report tests."""
import gzip
import json

import numpy as np
import pytest

from target_rl import plan_report as R
from target_rl import plan_identity as I


def row(case, g=1., hit=True, category='COMPLETED_HIT', physical=False, failed=False):
    return {'case':case,'policy':'base','G':g,'G_end':g,'hit':hit,'failure_category':category,
            'physical_violation':physical,'total_failure':failed,'failed':failed,'feasible':not failed,
            'dD_km':float(case),'dV_mps':10.,'n_switches':2,'wall_s':100.,'t_end':1200.,
            'reason':'END' if not failed else 'NOT_CERTIFIED','range_km':2000.,'V_end':1400.}


def identity(n=2):
    v={'schema':I.SCHEMA,'source':{'commit':'testcommit'},'plans':list(range(16)),
       'training_cases':[{'seed':1100+i} for i in range(n)],
       'acceptance_cases':[{'seed':1400+i} for i in range(n)],'protocol':{'seeds':list(range(5))}}
    return {**v,'id':I.content_hash(v)}


def entry(name,kind='base',canonical=None,fingerprint=None,target=None,seed=None):
    return {'name':name,'kind':kind,'canonical_name':canonical or name,
            'policy_fingerprint':fingerprint or name,'dependency_identity':'dep-'+name,
            'target':target,'seed':seed}


def test_failure_categories_do_not_confuse_refusal_and_actual_violation():
    rows=[row(0),row(1,g=-.5,hit=False,category='COMPLETED_MISS'),
          row(2,g=-4,hit=False,category='CERTIFICATION_REJECTED',failed=True),
          row(3,g=-4,hit=False,category='PHYSICAL_CONSTRAINT_VIOLATION',physical=True,failed=True)]
    stats=R.flight_metrics(rows)
    assert stats['hits']==1 and stats['completed_misses']==1
    assert stats['total_failures']==2 and stats['physical_violations']==1 and stats['other_failures']==1
    assert stats['mean_G']==pytest.approx(-1.875)
    assert stats['mean_abs_dD_km']==1.5  # includes failures, never survivor-only


def test_pairing_uses_case_identity_and_rejects_missing_or_duplicate_cases():
    a=[row(i,g=2.) for i in range(5)]
    b=[row(i,g=1.,hit=False,category='COMPLETED_MISS') for i in reversed(range(5))]
    stats=R.paired_statistics(a,b,resamples=200)
    assert stats['metrics']['G']['mean']==1.
    assert stats['metrics']['G']['ci95']==[1.,1.]
    assert stats['hits_gained']==5 and stats['hits_lost']==0
    with pytest.raises(ValueError,match='same complete'):
        R.paired_statistics(a,b[:-1])
    with pytest.raises(ValueError,match='Duplicate'):
        R.paired_statistics(a,b+[b[0]])


def test_seed_aggregation_resamples_scenarios_not_seed_duplicates():
    entries=[entry('base')]+[entry(f'mlp_G_s{s}','mlp',target='G',seed=s) for s in range(5)]
    data={'base':[row(0,0),row(1,0)]}
    for s in range(5):
        data[f'mlp_G_s{s}']=[row(0,g=s),row(1,g=-s)]
    groups=R._group_averages(entries,data,2)
    assert len(groups[('mlp','G')]['cases'])==2
    stats=R._group_pair(groups[('mlp','G')],groups[('base',None)],resamples=1000)
    assert stats['G']['mean']==0
    assert stats['G']['ci95']==[-2.,2.]


def test_aliases_read_canonical_results_without_counting_new_flights(tmp_path):
    s=I.PlanStore(tmp_path/'store',identity())
    entries=[entry('base'),entry('same','fixed',canonical='base',fingerprint='base',target='G',seed=0)]
    for c in range(2):
        s.write_result('deployment',{'policy':'base','case':c},row(c),'dep-base')
    data,missing,invalid=R.read_deployments(s,entries,2)
    assert not missing and not invalid and data['same']==data['base']
    entries[1]['policy_fingerprint']='different'
    with pytest.raises(ValueError,match='identical inference'):
        R.read_deployments(s,entries,2)


def test_incomplete_report_does_not_claim_completion_or_omit_missing_labels(tmp_path):
    root=tmp_path/'plan';root.mkdir()
    ident=identity()
    (root/'identity.json').write_text(json.dumps(ident))
    store=I.PlanStore(root/'store',ident)
    store.register_state(0,0,I.snapshot_hash({'x':[1,2,3,4]}))
    store.write_plan(0,0,1,dict(row(0),plan=1,t=0,features=[1.]))
    (root/'deployment_index.json').write_text(json.dumps({'selectors':[entry('base')]}))
    store.write_result('deployment',{'policy':'base','case':0},row(0),'dep-base')
    report=R.report(root=root,resamples=100,draw_figures=False)
    assert report['status']=='INCOMPLETE'
    assert report['expected_states']==8 and report['expected_labels']==128
    assert report['recorded_labels']==1 and report['fitting_states']==0
    assert report['completed_actual_evaluations']==1
    assert report['missing_evaluations']==[{'policy':'base','canonical_name':'base','case':1}]
    assert not report['selector_contract_complete']
    text=(root/'report/PLAN_EXPERIMENT_REPORT_ZH.md').read_text(encoding='utf-8')
    assert '尚未完成' in text and '不能据此进入正式策略迭代' in text
    assert (root/'report/SHA256SUMS').is_file()


def test_raw_evidence_summary_and_hash_are_checked(tmp_path):
    r=row(0)
    path=tmp_path/'flight.jsonl.gz'
    with gzip.open(path,'wt',encoding='utf-8') as fh:
        fh.write(json.dumps({'kind':'header','metadata':{'identity':'experiment'}})+'\n')
        fh.write(json.dumps({'kind':'outcome',**r})+'\n')
    r.update(evidence_path=str(path),evidence_sha256=I.file_sha256(path))
    assert len(R.verify_flight_evidence([r],'experiment'))==1
    with pytest.raises(ValueError,match='experiment identity'):
        R.verify_flight_evidence([r],'other-experiment')
    r['G']=999.
    with pytest.raises(ValueError,match='Summary differs'):
        R.verify_flight_evidence([r],'experiment')


def test_offline_summary_averages_within_scenario_not_pooling_all_states():
    records=[dict(family='mlp',target='G',case=0,true_adv=1.) for _ in range(4)]
    records+=[dict(family='mlp',target='G',case=1,true_adv=-1.)]
    summary=R._offline_groups(records,1000)['mlp|G']
    assert summary['scenarios']==2 and summary['mean_adv']==0.


def test_prefix_work_is_not_double_counted_as_new_branch_work(tmp_path):
    ident=identity(1);s=I.PlanStore(tmp_path/'store',ident)
    prefix=dict(row(0),evidence_stats={'attempted_steps':100,'oracle_attempts':8,
                                     'oracle_solver_calls':{'pre':8,'post':7}})
    s.write_result('prefix',{'case':0},prefix)
    snap={'evidence_stats':{'attempted_steps':50,'oracle_attempts':4,'oracle_solver_calls':{'pre':4,'post':3}}}
    s.register_state(0,600,I.snapshot_hash(snap),checkpoint=snap)
    label=dict(row(0),t=600,record_status='completed',evidence_stats={
        'attempted_steps':90,'oracle_attempts':10,'oracle_solver_calls':{'pre':10,'post':8}})
    counts=R._execution_counts(s,[label],[],1)
    assert counts['prefix']['attempted_steps']==100
    assert counts['branches']['attempted_steps']==40
    assert counts['branches']['oracle_attempts']==6
    assert counts['branches']['oracle_pre_calls']==6 and counts['branches']['oracle_post_calls']==5

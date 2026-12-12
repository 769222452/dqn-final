"""Day workload, exact rejection, resource ceilings and deadline boundaries."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest

from target_rl import config
from target_rl.plan_identity import content_hash, SCHEMA, IdentityMismatch
from target_rl.v4r import runner, resources
from target_rl.v4r.contracts import validate, expected_work
from target_rl.v4r.profiles import assignments, coverage
from target_rl.v4r.day import DayBudget
from target_rl.v4r.early_gate import integer_rejection, candidate_gate
from target_rl.v4r.rollout import legacy_parent
from target_rl.v4r.store import V4RStore


@pytest.fixture
def cfg():
    return deepcopy(config.load(config.ROOT/'configs/v4r_24h_full_physics.yaml'))


def cases():
    return [dict(case_id=f'train_{22000+i}_{s}', scenario_id=f'L2_{22000+i}',
                 target_id=f't_{i}_{s}', stratum='sampled_fixed_hull_'+('inside' if s=='F' else 'outside'))
            for i in range(128) for s in ('F','M')]


def terminal(hit=False, fail=False):
    return dict(G=1. if hit else -4. if fail else -.5, t_end=12. if fail else 1200.,
                range_km=1200., V_end=1300., dD_km=0. if hit else 10., dV_mps=0.,
                reason='NOT_CERTIFIED' if fail else 'END', hit=hit,
                failure_category='CERTIFICATION_REJECTED' if fail else 'COMPLETED_HIT' if hit else 'COMPLETED_MISS',
                exception=None, total_failure=fail, physical_violation=False,
                n_switches=0, wall_s=1., evidence_stats={})


def test_day_contract_retains_old_full_and_rejects_physics_changes(cfg):
    validate(cfg)
    assert expected_work(cfg)['maximum_alternative_suffixes']==6720
    assert expected_work(cfg)['final_test_flights']==768
    full=deepcopy(config.load(config.ROOT/'configs/v4r_full.yaml'))
    validate(full)
    assert expected_work(full)['maximum_alternative_suffixes']==336000
    full['v4r']['training_seeds']=[17]
    with pytest.raises(ValueError,match='five distinct'): validate(full)
    for keys,value in [(('mission','duration_s'),600), (('reward','hit_bonus'),2),
                       (('chain','true_ocp_fallback'),False), (('v4r','score_beta'),2)]:
        altered=deepcopy(cfg);altered[keys[0]][keys[1]]=value
        with pytest.raises(ValueError): validate(altered)


def test_assignments_have_no_cartesian_product_and_rotate(cfg):
    rounds=[assignments(cases(),i,cfg) for i in range(3)]
    assert rounds==[assignments(list(reversed(cases())),i,cfg) for i in range(3)]
    for rows in rounds:
        c=coverage(rows)
        assert c['states']==c['independent_scenarios']==64
        assert c['strata']=={'F':32,'M':32}
        assert len(c['times'])==25
        assert max(c['times'].values())<=4
    assert coverage(rounds[0])['mean_remaining_s']==624
    assert not {x['scenario_id'] for x in rounds[0]} & {x['scenario_id'] for x in rounds[1]}
    a={x['scenario_id']:x for x in rounds[0]};b={x['scenario_id']:x for x in rounds[2]}
    assert a.keys()==b.keys()
    assert all(a[k]['case_id']!=b[k]['case_id'] and a[k]['times']!=b[k]['times'] for k in a)


def test_integer_rejection_cannot_accept_a_partial_set_or_reject_an_acceptable_completion():
    physical=terminal(fail=True) | dict(physical_violation=True,
                                       failure_category='PHYSICAL_CONSTRAINT_VIOLATION', reason='PHYSICAL_CONSTRAINT')
    options=[terminal(),terminal(hit=True),terminal(fail=True),physical]
    # Exhaust all completions of three-case outcomes, including early failures.
    for before in product(options,repeat=3):
        base=dict(enumerate(before))
        for after in product(options,repeat=3):
            full=dict(enumerate(after))
            accepted=runner._paired_gate(base,full,0.)['accepted']
            for k in range(4):
                proof=integer_rejection(base,dict(list(full.items())[:k]))
                assert not (proof['reasons'] and accepted)
    assert integer_rejection({0:terminal(hit=True),1:terminal(hit=True)}, {0:terminal()})['reasons']


def test_certain_rejection_resume_reads_evidence_never_reruns(cfg,tmp_path,monkeypatch):
    manifest=dict(schema=SCHEMA,study='early-test');manifest['id']=content_hash(manifest)
    parent=legacy_parent(cfg,False,manifest['id'])
    # Store accepts the frozen candidate identity independently of network fitting.
    candidate=SimpleNamespace(identity='candidate-hash',manifest=dict(morph=False))
    cs=cases()[:6];base={c['case_id']:terminal() for c in cs}
    store=V4RStore(tmp_path,manifest,cfg,False)
    def save(c,r):
        key=dict(case=c['case_id'],method='policy',policy_hash=candidate.identity,evidence=False,morph=False)
        store.store.write_result('flights',key,dict(schema='v4r-full-flight/1',key=key,outcome={'result':r}),content_hash(key))
    calls=[]
    def dispatch(out,man,cfg,par,morph,jobs,workers,budget,on_result=None,reject=None):
        calls.append(1)
        jobs=list(jobs)
        first=jobs[0]['case'];r=terminal(fail=True);save(first,r)
        on_result(dict(case=first['case_id'],outcome=r))
        assert reject()
        # One already-running flight drains after the proof.
        second=jobs[1]['case'];r=terminal();save(second,r)
        on_result(dict(case=second['case_id'],outcome=r))
        return dict(completed=2,cancelled=jobs[2:3],drained=jobs[1:2])
    monkeypatch.setattr(runner,'_dispatch',dispatch)
    args=(tmp_path,manifest,cfg,parent,candidate,cs,base,0.,2,None)
    first=candidate_gate(*args)
    assert first['status']=='EARLY_REJECTED_CERTAIN'
    assert first['completed_cases']==2 and first['not_run_cases']==4
    assert candidate_gate(*args)==first and len(calls)==1
    evidence=next((tmp_path/'fixed/store/results/flights').glob('*.json'))
    evidence.unlink()
    with pytest.raises(IdentityMismatch): candidate_gate(*args)


def test_day_budget_reserves_final_evaluation_before_admitting_round(cfg,tmp_path,monkeypatch):
    now=[0.]
    monkeypatch.setattr(runner.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(runner.signal,'signal',lambda *_:None)
    b=DayBudget(tmp_path,cfg)
    assert b.admission(3600,7200)['start_round']
    now[0]=17.5*3600
    assert not b.admission(3600,7200)['start_round']
    b.phase='training';now[0]=18*3600
    assert b.stop()
    b.phase='evaluation'
    assert not b.stop()
    now[0]=23.5*3600
    assert b.stop()
    with pytest.raises(ValueError): DayBudget(tmp_path,cfg,wall_hours=25)


def test_cgroup_nested_quota_and_slurm_memory(monkeypatch):
    files={'/proc/self/cgroup':'0::/slurm/job42/step0',
           '/proc/self/mountinfo':'29 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw',
           '/sys/fs/cgroup/cpu.max':'max 100000',
           '/sys/fs/cgroup/slurm/job42/cpu.max':'4800000 100000',
           '/sys/fs/cgroup/slurm/job42/step0/cpu.max':'1600000 100000',
           '/proc/meminfo':'MemAvailable: 350000000 kB',
           '/sys/fs/cgroup/slurm/job42/memory.max':str(128*2**30),
           '/sys/fs/cgroup/slurm/job42/memory.current':str(20*2**30)}
    monkeypatch.setattr(resources,'_read',lambda p:files.get(str(p)))
    monkeypatch.setattr(resources.sys,'platform','linux')
    monkeypatch.setenv('SLURM_MEM_PER_NODE',str(128*1024))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','48')
    assert resources._cpu_quota()==16
    assert resources._memory_available()==108*2**30


def test_label_batch_uses_per_case_frozen_time(cfg,tmp_path,monkeypatch):
    cs=cases()[:4];ts={c['case_id']:[i*48.] for i,c in enumerate(cs)}
    parent=legacy_parent(cfg,False,'e');batches=[]
    monkeypatch.setattr(runner,'V4RStore',lambda *_:None)
    def dispatch(out,man,cfg,p,morph,jobs,w,b,on_result=None):
        jobs=list(jobs);batches.append(jobs)
        if on_result:
            for j in jobs:on_result(dict(case=j['case']['case_id'],reached=j['times']))
        return dict(completed=len(jobs))
    monkeypatch.setattr(runner,'_dispatch',dispatch)
    result=runner._label_batch(tmp_path,{'id':'e'},cfg,parent,cs,ts,2,None)
    assert result['reachable_states']==4 and result['action_labels']==24
    assert len(batches[0])==len(batches[1])==4 and len(batches[2])==24


def test_dispatch_cancels_queued_jobs_drains_running_and_keeps_engineering_errors(monkeypatch):
    from concurrent.futures import Future
    from target_rl.v4r import scheduler
    monkeypatch.setattr(scheduler,'V4RStore',lambda *_:None)
    futures=[];submitted=[];received=[]
    class Executor:
        def __init__(self,**kwargs): pass
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def submit(self,fn,item):
            f=Future();f.item=item;futures.append(f);submitted.append(item)
            if len(futures)<=2:f.set_running_or_notify_cancel()
            return f
    def wait(pending,**kwargs):
        # Task zero finishes first; task one is already running; others queued.
        running=[f for f in futures if f in pending and f.running() and not f.done()]
        if running:running[0].set_result(running[0].item)
        return {f for f in pending if f.done()}, set()
    monkeypatch.setattr(scheduler,'ProcessPoolExecutor',Executor)
    monkeypatch.setattr(scheduler,'wait',wait)
    result=scheduler.dispatch(None,None,None,None,False,iter(range(20)),2,
                              on_result=received.append,reject=lambda:bool(received))
    assert submitted==[0,1,2,3] and received==[0,1]
    assert result['cancelled']==[2,3] and result['drained']==[1]
    assert result['completed']==2 and result['early_rejected']


@pytest.mark.parametrize('engineering_error',[False,True])
def test_rejection_proof_survives_interruption_but_does_not_mask_worker_error(cfg,tmp_path,monkeypatch,engineering_error):
    manifest=dict(schema=SCHEMA,study='drain-test');manifest['id']=content_hash(manifest)
    parent=legacy_parent(cfg,False,manifest['id'])
    candidate=SimpleNamespace(identity='candidate',manifest=dict(morph=False))
    cs=cases()[:6];base={c['case_id']:terminal() for c in cs};calls=[]
    store=V4RStore(tmp_path,manifest,cfg,False)
    def dispatch(*args,**kwargs):
        receive=args[-1];reject=kwargs['reject'];calls.append(1)
        r=terminal(fail=True);key=dict(case=cs[0]['case_id'],method='policy',
                                      policy_hash=candidate.identity,evidence=False,morph=False)
        store.store.write_result('flights',key,dict(schema='v4r-full-flight/1',key=key,
                                                   outcome={'result':r}),content_hash(key))
        receive(dict(case=cs[0]['case_id'],outcome=r));assert reject()
        raise RuntimeError('draining worker failed') if engineering_error else InterruptedError('budget drained')
    monkeypatch.setattr(runner,'_dispatch',dispatch)
    args=(tmp_path,manifest,cfg,parent,candidate,cs,base,0.,2,None)
    with pytest.raises(RuntimeError if engineering_error else InterruptedError): candidate_gate(*args)
    if engineering_error:
        with pytest.raises(RuntimeError,match='recorded engineering failure'):candidate_gate(*args)
    else:
        result=candidate_gate(*args)
        assert result['not_run_cases']==5 and result['status']=='EARLY_REJECTED_CERTAIN'
    assert len(calls)==1


def test_accepted_candidate_flights_become_parent_cache_without_new_physics(cfg,tmp_path,monkeypatch):
    from target_rl.v4r import flights
    from target_rl.v4r.learning import staged_parent
    from test_v4r_frozen_parent_behavior import _frozen_parent
    manifest=dict(schema=SCHEMA,study='parent-cache');manifest['id']=content_hash(manifest)
    base=legacy_parent(cfg,False,manifest['id'])
    _,stage,_=_frozen_parent(cfg)
    stage['parent_policy_hash']=base.identity
    stage['experiment_id']=manifest['id']
    stage['sha256']=content_hash({k:v for k,v in stage.items() if k!='sha256'})
    parent=staged_parent(base,stage,cfg)
    assert len(parent.manifest['stages'])==1 and len(stage['members'])==5
    store=V4RStore(tmp_path,manifest,cfg,False);case=cases()[0];called=[]
    monkeypatch.setattr(flights,'full_policy_flight',lambda *args: called.append(1) or {'result':terminal(hit=True)})
    as_candidate=store.flight(case,'policy',parent,evidence=False)
    from target_rl.v4r.rollout import parent_from_manifest
    as_parent=parent_from_manifest(cfg,parent.manifest)
    cached=store.flight(case,'policy',as_parent,evidence=False)
    assert called==[1] and cached==as_candidate
    monkeypatch.setattr(runner,'_dispatch',lambda *a,**k:pytest.fail('Completed parent cache must be readable directly'))
    assert runner._read_flight_pairs(store,[case],as_parent)=={case['case_id']:terminal(hit=True)}
    assert runner._flight_pairs(tmp_path,manifest,cfg,as_parent,[case],2,None)=={case['case_id']:terminal(hit=True)}


@pytest.mark.parametrize('preparation_h',[17.5,19.])
def test_virtual_soft_deadline_freezes_last_parent_and_runs_full_test_and_report(cfg,tmp_path,monkeypatch,preparation_h):
    from target_rl.v4r import day
    from certified_flight import codegen, integrity
    now=[0.];events=[]
    monkeypatch.setattr(runner.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(runner.signal,'signal',lambda *_:None)
    monkeypatch.setattr(day,'sys',SimpleNamespace(platform='linux'))
    monkeypatch.setattr(codegen,'enabled',lambda:True)
    monkeypatch.setattr(codegen,'compiler',lambda:'gcc')
    monkeypatch.setattr(codegen,'toolchain_identity',lambda *_:{'test':'virtual'})
    monkeypatch.setattr(integrity,'verify',lambda *_:346)
    monkeypatch.setattr(day,'thread_report',lambda:[])
    monkeypatch.setattr(day,'limits',lambda *_:dict(effective_cpu_limit=2,logical_cpus=2,
        affinity_cpus=2,cgroup_quota_cpus=2,slurm_cpus=2))
    split={'splits':{'train':cases(),'acceptance':[],'dev':[],'test':[]}}
    monkeypatch.setattr(day,'split_manifest',lambda _:split)
    virtual_manifest=dict(schema=SCHEMA,study='virtual-day')
    virtual_manifest['id']=content_hash(virtual_manifest)
    monkeypatch.setattr(runner,'make_identity',lambda *_:virtual_manifest)
    def engineering(*_):
        now[0]+=preparation_h*3600;events.append('engineering');return {'status':'PASS'}
    monkeypatch.setattr(runner,'run_engineering',engineering)
    monkeypatch.setattr(day,'calibrate',lambda *a,**k:{'measured_worker_peak_bytes':1000})
    monkeypatch.setattr(day,'forecast',lambda *a:{'mode_rounds':{'fixed':{'total_s':300},
                                                              'morph':{'total_s':300}},'final_test_estimate_s':3600})
    def train(out,manifest,cfg,splits,seed,morph,stop_round,workers,budget):
        rows=[]
        for i in range(stop_round):
            path=runner._round_path(out,seed,morph,i)
            if not path.exists():
                events.append(('round',morph,i));now[0]+=1000
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
            rows.append(dict(accepted=False,reason='GROUPED_DECISION_GATE'))
        return legacy_parent(cfg,morph,manifest['id']),rows
    monkeypatch.setattr(runner,'train_rounds',train)
    def evaluate(*args):
        budget=args[-1]
        assert budget.phase=='evaluation' and not budget.stop()
        events.append('evaluate');return {'complete':True}
    monkeypatch.setattr(runner,'run_evaluate',evaluate)
    from target_rl.v4r import day_report
    def report(*args):
        assert args[-2]['status']=='NO_ACCEPTED_IMPROVEMENT'
        events.append('report');(tmp_path/'V4R_DAY_REPORT_ZH.md').write_text('virtual only')
        return {'sha256':'virtual'}
    monkeypatch.setattr(day_report,'build_day_report',report)
    result=day.run_day(tmp_path,cfg,cpu_budget=2,workers=2,through='report')
    if preparation_h==19.:
        assert result['status']=='BUDGET_INFEASIBLE' and events==['engineering']
        assert not (tmp_path/'V4R_DAY_REPORT_ZH.md').exists()
        assert all(x['completed']==0 and x['not_completed']==128 for x in result['methods'].values())
        return
    assert result['stage']=='report'
    assert events==['engineering',('round',True,0),('round',False,0),'evaluate','report']
    training=runner._stage(tmp_path,'train',virtual_manifest['id'])
    assert training['status']=='NO_ACCEPTED_IMPROVEMENT'
    assert all(x['rounds']==1 for x in training['result'].values())


def test_day_budget_counts_serial_setup_and_parallel_work_once(cfg,tmp_path,monkeypatch):
    now=[0.]
    monkeypatch.setattr(runner.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(runner.signal,'signal',lambda *_:None)
    b=DayBudget(tmp_path,cfg)
    now[0]=10.;b.begin(4,'parallel')
    now[0]=15.;b.add(5.,4)
    assert b.estimated_core_seconds==30.
    now[0]=17.;b.checkpoint()
    assert b.estimated_core_seconds==32.
    b.checkpoint();assert b.estimated_core_seconds==32.


def test_day_forecast_includes_pc_cost_and_never_assumes_early_rejection(cfg):
    from target_rl.v4r.day_benchmark import forecast
    mode=dict(full_worker_s=100.,pc_worker_s=200.,suffix_worker_s_per_sim_s=.1,efficiency=.8)
    bench=dict(modes={k:dict(mode) for k in ('fixed','morph')})
    a=forecast(cfg,bench,48)
    bench['modes']['morph']['pc_worker_s']=400.
    b=forecast(cfg,bench,48)
    assert b['final_test_estimate_s']-a['final_test_estimate_s']==pytest.approx(1.25*128*200/(48*.8))
    assert a['mode_rounds']['morph']['labels_s'] > a['mode_rounds']['fixed']['labels_s']
    assert a['assumptions']['parent_cache_discount']==a['assumptions']['early_rejection_discount']==0


def test_day_report_preserves_128_denominator_and_paired_scene_groups(cfg,tmp_path,monkeypatch):
    import json
    from target_rl.v4r import day_report
    cs=cases()[:128]
    names=['legacy_fixed','legacy_morph','strong_pc_fixed','strong_pc_morph','rl_fixed_s17','rl_morph_s17']
    methods={name:{c['case_id']:terminal(hit=(i%4==0)) for i,c in enumerate(cs)} for name in names}
    monkeypatch.setattr(day_report,'verify_evaluation',lambda *a:methods)
    (tmp_path/'budget_state.json').write_text(json.dumps(dict(wall_seconds=100,core_seconds=200)))
    training=dict(status='NO_ACCEPTED_IMPROVEMENT',result={
        m:dict(rounds=0,accepted=0,reasons=[],parent_policy_hash='parent') for m in ('fixed','morph')})
    cfg['experiment']['bootstrap']=50  # Short synthetic report test, never a run config.
    args=(tmp_path,{'id':'synthetic','source':{'commit':'test'}},cfg,cs,{},training,{})
    report=day_report.build_day_report(*args)
    assert report['test_cases']==128 and report['test_scenarios']==64
    assert all(x['cases']==128 and x['hits']==32 for x in report['method_summaries'].values())
    assert all(x['scenario_clusters']==64 and x['mean_hit_difference']==0 for x in report['comparisons'])
    assert day_report.build_day_report(*args)==report
    (tmp_path/'V4R_METHOD_SUMMARY.png').unlink()
    with pytest.raises(FileNotFoundError):day_report.build_day_report(*args)


def test_learning_diagnostics_are_read_only_and_grouped(cfg):
    from test_v4r_frozen_parent_behavior import _frozen_parent
    from target_rl.v4r.observation import NAMES_UNITS
    from target_rl.v4r.day_diagnostics import learning_diagnostics
    parent,stage,_=_frozen_parent(cfg)
    labels=[]
    for i,group in enumerate(('fixture-group','other-group')):
        for action in range(6):
            labels.append(dict(schema='v4r-advantage-label/1',experiment_id=parent.manifest['experiment_id'],
                parent_policy_hash=parent.identity,action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                scenario_id=group,target_id=f'target{i}',case_id=f'train_{i}_F',snapshot_hash=f'snapshot{i}',
                t=float(i*960),action_id=action,baseline_action_id=5,
                observation={k:0. for k,_ in NAMES_UNITS},baseline={'G':0.},
                advantage=.1 if action==0 else 0.))
    before=content_hash([labels,stage,cfg])
    result=learning_diagnostics(labels,parent,cfg,stage)
    assert result['selected_metrics']['mean_advantage']==.1
    assert result['decision_change_fraction']==1.
    assert result['held_coverage']['states']==result['held_coverage']['independent_scenarios']==1
    assert result['held_action_advantages']=={'positive':1,'negative':0,'zero':5}
    assert content_hash([labels,stage,cfg])==before

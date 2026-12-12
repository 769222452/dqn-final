"""Offline record tests. No calls to any flight, worker or held-out cohort."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r.paired_evidence import audit_rows

HERE = Path(__file__).resolve().parents[1]/'experiments/v4r/full_dagger_convergence_20261210'
spec = importlib.util.spec_from_file_location('record_driver', HERE/'driver.py')
d = importlib.util.module_from_spec(spec)
initial_config = os.environ.get('TARGET_RL_CONFIG')
try:
    spec.loader.exec_module(d)
finally:
    if initial_config is None:
        os.environ.pop('TARGET_RL_CONFIG', None)
paired = d.paired


def protocol():
    p = d.protocol()
    p.update(training_seed_ranges={'17': [11, 11]}, development_scenario_range=[12, 12],
             train_scenarios_per_seed=1, bootstrap_replicates=20)
    return p


def identity(p):
    obj = dict(schema='v4r-full-flight-dagger-identity/2', protocol_sha256=content_hash(p),
               source_commit='abc', source_tree='def', source_files_sha256=content_hash({}),
               physical_dependencies={}, runtime={})
    obj['id'] = content_hash(obj)
    return obj


def records():
    cases = [dict(case_id='ld_12_'+s, scenario_id='L2_12', scenario={'level':'L2','seed':12},
                  target=dict(name=s, range_km=100., speed_mps=1250.)) for s in 'FM']
    rows = [dict(method='strong_pc_morph', case_id=c['case_id'], scenario_id=c['scenario_id'],
                 stratum=c['target']['name'], G=1., hit=True, feasible=True, reason='END',
                 t_end=1200., range_km=100., V_end=1250., h_end=20000., dD_km=0., dV_mps=0.,
                 n_switches=0, min_margin=.2, channels={}, wall_s=20.,
                 controller=dict(kind='legacy_pc'), failure_category='COMPLETED_HIT',
                 physical_violation=False, total_failure=False, evidence_stats=dict(
                 actual_truth_violation_steps=0, nominal_audit_rejections=0, oracle_attempts=0))
            for c in cases]
    return cases, rows


def test_new_protocol_preserves_frozen_file():
    p = d.protocol()
    old = d.read_json(HERE/'protocol.json')
    assert p['schema'].endswith('/2') and old['schema'].endswith('/1')
    assert p['collection_schema'].endswith('/4')
    assert p['convergence']['rule'] == 'development_guard_v2'
    assert p['bootstrap_seed'] == 20261210 and p['bootstrap_replicates'] == 10000
    assert all(p[k] == v for k,v in old.items() if k not in ('schema','convergence'))


def test_collection_recovers_only_matching_receipts(tmp_path):
    cid = 'ld_11_F'
    path = tmp_path/(cid+'.npz')
    temp = path.with_suffix('.npz.part')
    temp.write_bytes(b'staged file')
    row = dict(case=cid,sha256=file_sha256(temp))
    paired._commit_sample(path, temp, row, 'opening')
    with pytest.raises(ValueError, match='receipt'):
        paired._recover_samples(tmp_path, 'other', {cid}, [])
    # Crash between recording the receipt and the final rename.
    path.rename(temp)
    assert paired._recover_samples(tmp_path, 'opening', {cid}, []) == [row]
    assert paired._recover_samples(tmp_path, 'opening', {cid}, [row]) == [row]
    assert len((tmp_path/'progress.jsonl').read_text().splitlines()) == 1
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        paired.verify_sample_files(tmp_path, dict(flights=[row]))


def test_orphan_payload_does_not_get_overwritten(tmp_path):
    orphan = tmp_path/'ld_11_F.npz'
    orphan.write_bytes(b'unpublished')
    with pytest.raises(ValueError, match='unregistered'):
        paired._recover_samples(tmp_path,'a',{'ld_11_F'},[])
    assert orphan.read_bytes() == b'unpublished'


def test_cached_probe_bound_to_original_data(tmp_path, monkeypatch):
    folder = tmp_path/'r0'
    folder.mkdir()
    sample = folder/'ld_11_M.npz'
    np.savez(sample, obs=np.ones((2,30)))
    idx = dict(flights=[dict(case='ld_11_M',n_plans=2,sha256=file_sha256(sample))])
    d.write_json(folder/'index.json', idx)
    monkeypatch.setattr(d, 'verify_collection_index', lambda *args: None)
    with d.probe_data(folder,tmp_path) as z:
        assert z['first'].shape == (1,30)
    np.savez(tmp_path/'fixed_training_probe.npz',first=np.zeros((1,30)))
    with pytest.raises(ValueError, match='probe'):
        d.probe_data(folder,tmp_path)


def test_bad_completion_does_not_select_impossible_winner(tmp_path):
    p = d.protocol()
    for seed in p['training_seed_ranges']:
        home = tmp_path/f'seed_{seed}'
        home.mkdir()
        d.write_json(home/'completed.json', dict(seed=int(seed),generations=1,stop='UNSTABLE'))
        d.write_json(home/'generation_01.json',dict(generation=1,seed=int(seed),round='R0',
                     development_cases=800,development_hits=801,development_hit_rate=801/800))
    for fn in [d.next_generation,d.freeze_selection]:
        with pytest.raises(ValueError, match='count or rate'):
            fn(tmp_path,p)
    assert not (tmp_path/'model_selection.json').exists()


def test_early_marker_even_with_finite_rates_fails(tmp_path):
    p = protocol()
    home = tmp_path/'seed_17'
    home.mkdir()
    d.write_json(home/'completed.json',dict(seed=17,generations=1,stop='EMPIRICALLY_STABLE'))
    d.write_json(home/'generation_01.json',dict(seed=17,generation=1,round='R0',development_cases=2,
        development_hits=1,development_hit_rate=.5,normalized_policy_difference=.01,
        internal_validation_error=.1))
    with pytest.raises(ValueError,match='stop condition'):
        d.next_generation(tmp_path,p)


def test_interrupted_stop_is_rebuilt_and_best_is_not_last(tmp_path, monkeypatch):
    p = protocol()
    home = tmp_path/'seed_17'
    home.mkdir()
    d.write_json(tmp_path/'identity.json',identity(p))
    rows = [dict(seed=17,generation=i,round=f'R{i-1}',development_cases=2,
            development_hits=1,development_hit_rate=.5,development_mean_G=.1 if i==2 else 0.,
            normalized_policy_difference=.01,internal_validation_error=.1,
            model_file_sha256=str(i),model_content_sha256='hash'+str(i)) for i in range(1,9)]
    for row in rows:
        d.write_json(home/f"generation_{row['generation']:02d}.json",row)
    monkeypatch.setattr(d, '_teacher', lambda *a: {})
    from contextlib import nullcontext
    monkeypatch.setattr(d, 'probe_data', lambda *a:nullcontext({}))
    monkeypatch.setattr(d,'_generation_metadata',lambda *a: {})
    monkeypatch.setattr(d.checks,'check_model',lambda *a: ({},{}))
    monkeypatch.setattr(d,'_generation_record',lambda home,p,s,i,*a:rows[i-1])
    assert d.next_generation(tmp_path,p) is None
    assert d.read_json(home/'completed.json')['stop']=='EMPIRICALLY_STABLE'
    assert d.freeze_selection(tmp_path,p)['selected_generation']==2
    d.write_json(home/'generation_04.json',dict(rows[3],development_mean_G=1.))
    with pytest.raises(ValueError,match='completion'):
        d.freeze_selection(tmp_path,p)


@pytest.mark.parametrize('change',['summary','validation','row','cohort','opening','remove'])
def test_recompute_before_accepting_cached_result(tmp_path,change):
    cases, rows=records()
    methods = ['strong_pc_morph']
    cfg = d.config.load(d.ROOT/'configs/v4r_decision_restart_s23.yaml')
    controllers = {methods[0]:{'kind':'legacy_pc'}}
    m = dict(cases=cases,methods=methods,models={},controllers=controllers,resolved_config=cfg)
    opening = dict(cases=2,methods=methods,models={},evidence=False,seeds=[12,12],
                   manifest_sha256=content_hash(m),bootstrap={'seed':20261210,'replicates':20})
    valid = audit_rows(rows,methods,cases,controllers,cfg=cfg)
    result = paired._build_result(rows,opening,m)
    for name, obj in [('manifest',m),('opened',opening),('validation',valid),('result',result)]:
        d.write_json(tmp_path/(name+'.json'),obj)
    path = tmp_path/'flights.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    assert paired.verify_evaluation(tmp_path,m,opening)==result
    if change=='summary':
        result['summary']['methods'][methods[0]]['hits']=1
        d.write_json(tmp_path/'result.json',result)
    elif change=='validation':
        d.write_json(tmp_path/'validation.json',dict(valid,status='INVALID'))
    elif change=='row':
        path.write_text(json.dumps(rows[0])+'\n',encoding='utf8')
    elif change=='remove':
        path.unlink()
    elif change=='opening':
        d.write_json(tmp_path/'opened.json',dict(opening,workers=99))
    elif change=='cohort':
        d.write_json(tmp_path/'manifest.json',dict(m,cases=[]))
    with pytest.raises((ValueError,FileNotFoundError)):
        paired.verify_evaluation(tmp_path,m,opening)


def test_done_marker_never_dispatches_a_missing_job(tmp_path,monkeypatch):
    d.write_json(tmp_path/'done.json',{'status':'COMPLETE'})
    monkeypatch.setattr(d,'run',lambda *a:pytest.fail('unexpected execution'))
    with pytest.raises((FileNotFoundError,ValueError)):
        d._verify_done(tmp_path,protocol())


def test_opened_test_cannot_reopen_training_or_recreate_selection(tmp_path):
    (tmp_path/'final_test').mkdir()
    with pytest.raises(ValueError, match='missing model selection'):
        d.next_generation(tmp_path, protocol())
    d.write_json(tmp_path/'model_selection.json', {})
    assert d.next_generation(tmp_path, protocol()) is None
    with pytest.raises(ValueError, match='incomplete training'):
        d.freeze_selection(tmp_path, protocol())


def test_plot_coverage_uses_case_suffix_with_descriptive_stratum():
    from plots import coverage_points
    cases, _ = records()
    cases[0]['stratum'] = 'sampled_fixed_hull_inside'
    cases[1]['stratum'] = 'sampled_fixed_hull_outside'
    cases[1]['target']['speed_mps'] = 1111.
    assert coverage_points(cases) == {'F': [(100., 1250.)], 'M': [(100., 1111.)]}
    with pytest.raises(ValueError):
        coverage_points(cases[:1])


def test_evaluation_cli_round_trip_and_resume(tmp_path, monkeypatch):
    """Two synthetic rows through the real writer, reader and stage verifier."""
    p = protocol()
    cases, rows = records()
    cfg = d.config.load(d.ROOT/p['config'])
    identity_row = dict(identity(p), resolved_config_sha256=content_hash(cfg),
                        development_cohort_sha256=content_hash(cases))
    model = dict(schema='v4r-mbrl-policy/4', sha256='a'*64,
                 certifier_q_margin=.05, fit_cases=['ld_11_M'])
    path = tmp_path/'synthetic_model.json'
    d.write_json(path, model)
    method = 'mbrl_policy'
    for r in rows:
        r.update(method=method, controller=dict(kind=method, policy_sha256=model['sha256'],
                                                certifier_q_margin=.05))
    def manifest(root, config, cohort, methods, controllers, models, workers):
        return dict(schema='learned-drag-evaluation-manifest/1', source=dict(
            commit='abc', tree='def', source_clean=True, files={}, sha256=content_hash({})),
            config_sha256=content_hash(cfg), configured_workers=workers, cases=cohort,
            dependencies={}, runtime={}, resolved_config=cfg, controllers=controllers,
            methods=list(methods), models=models, **d.checks.evaluation_metadata(root, cfg, methods))

    def deliver(_job, jobs, _workers, stream):
        assert len(jobs) == len(rows)
        for r in rows:
            stream.write(json.dumps(r)+'\n')
        return rows

    monkeypatch.setattr(paired, 'cases_for', lambda *args: cases)
    monkeypatch.setattr(paired, '_source', lambda: dict(commit='abc', tracked_changes=False))
    monkeypatch.setattr(paired, '_load_model', lambda *a: model)
    monkeypatch.setattr(paired, 'evaluation_manifest', manifest)
    monkeypatch.setattr(paired, '_pool', deliver)
    args = SimpleNamespace(batch_limit=0, model=[f'{method}={path}'], methods=method,
                           seeds=[12, 12], development_reuse=False, out=tmp_path/'dev',
                           workers=p['workers'], resume=True, evidence=False, certifier_q_margin=None,
                           selection=None, bootstrap_seed=p['bootstrap_seed'], bootstrap_replicates=20)
    paired.evaluate(args)
    monkeypatch.setattr(paired, '_pool', lambda *a: pytest.fail('unexpected duplicate execution'))
    paired.evaluate(args)
    models = {method:(path, model)}
    result = d.checks.evaluation(args.out, p, identity_row, models)
    assert result['summary']['methods'][method]['hits'] == 2
    with pytest.raises(ValueError, match='bootstrap'):
        d.checks.evaluation(args.out, dict(p, bootstrap_seed=1), identity_row, models)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='model files'):
        d.checks.evaluation(args.out, p, identity_row, models)

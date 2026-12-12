"""Cache, collection and development-split regressions. Only synthetic records are generated."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from target_rl import aero, config, flight
from target_rl.plan_identity import content_hash
from target_rl.v4r import paired_identity as identity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import v4r_learned_drag as driver


def test_switch_config_and_world_in_one_process(tmp_path, monkeypatch):
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    monkeypatch.setattr(flight, '_W', {})
    monkeypatch.setattr(aero, 'Drag', lambda *args: object())
    for name, duration in [('a', 1100), ('b', 1200), ('b', 10000)]:
        path = tmp_path/(name+'.yaml')
        cfg['mission']['duration_s'] = duration
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        monkeypatch.setenv('TARGET_RL_CONFIG', str(path))
        assert config.load()['mission']['duration_s'] == duration
        world = flight.world()
        assert world['T'] == duration and flight.world() is world


def test_table_cache_separates_both_grid_settings(tmp_path, monkeypatch):
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    locations = []
    def cached(path):
        locations.append(path)
        return {'fixture': True}
    monkeypatch.setattr(aero, '_load_cache', cached)
    aero.tables(cfg)
    aero.tables(cfg)
    cfg['aero']['alpha_step_deg'] *= 2
    aero.tables(cfg)
    cfg['aero']['cl_table'][-1] *= 2
    aero.tables(cfg)
    assert locations[0] == locations[1]
    assert len(set(locations)) == 3


def test_loader_pins_actual_bytes(tmp_path, monkeypatch):
    from target_rl.v4r import drag_residual
    monkeypatch.setattr(drag_residual, 'verify_model', lambda model: model)
    path = tmp_path/'model.json'
    path.write_text('{"schema":"fixture","id":1}')
    original = driver._sha(path)
    assert driver._load_model(path, original)['id'] == 1
    path.write_text('{"schema":"fixture","id":2}')
    assert driver._load_model(path)['id'] == 2
    with pytest.raises(ValueError, match='changed'):
        driver._load_model(path, original)


def cases(seeds):
    return [dict(case_id=f'ld_{i}_{s}', scenario_id=f'L2_{i}', scenario=dict(level='L2', seed=i),
                 target=dict(name=s, range_km=1., speed_mps=2.)) for i in seeds for s in 'FM']


def test_collection_opening_and_missing_or_duplicate_cases(tmp_path, monkeypatch):
    cfg = {'v4r': {'region_file': 'test-region'}}
    monkeypatch.setattr(config, 'load', lambda: cfg)
    monkeypatch.setattr(identity, 'dependency_manifest', lambda *a, **kw: {'a': 1})
    monkeypatch.setattr(identity, 'source_identity', lambda *a: dict(commit='rev', source_clean=True))
    monkeypatch.setattr(identity, 'file_manifest', lambda *a: {})
    monkeypatch.setattr(identity, 'runtime_versions', lambda: {})
    records = cases([7])
    folder = tmp_path/'round'
    meta = dict(seeds=[7, 7], actor=dict(kind='planner'), planner=dict(drag_model_sha256='test'))
    opening, _ = driver._open_collection(folder, 'collect', records, meta, {}, 1)
    rows = [dict(case=c['case_id']) for c in records]
    idx = dict(schema='v4r-mbrl-plan-data/2', **opening, flights=rows)
    assert identity.verify_collection_index(idx, folder, 'collect') == 'BOUND_AT_OPENING'
    for bad in (rows[:1], rows[:1]*2):
        with pytest.raises(ValueError, match='collection case'):
            identity.verify_collection_index(dict(idx, flights=bad), folder, 'collect')
    with pytest.raises(ValueError, match='schema'):
        identity.verify_collection_index(dict(idx, schema='v4r-mbrl-plan-data/1'), folder, 'collect')
    with pytest.raises(ValueError, match='digest'):
        identity.verify_collection_index(dict(idx, manifest_sha256='0'), folder, 'collect')
    with pytest.raises(ValueError, match='differs from opening'):
        identity.verify_collection_index(dict(idx, source=dict(opening['source'], source_clean=False)), folder, 'collect')
    manifest_path = folder/'collection_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for case in manifest['cases']:
        case.update(scenario_id='L2_8', scenario=dict(level='L2', seed=8))
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='scenario seed'):
        identity.verify_collection_index(dict(idx, manifest_sha256=identity.content_hash(manifest)), folder, 'collect')


def test_dev_selection_checks_cohort_before_ranking(tmp_path):
    methods = ['strong_pc_morph', 'mbrl_v1', 'mbrl_v2', 'mbrl_v3']
    models = dict.fromkeys(methods[1:], {})
    opening = dict(seeds=[68000,68015], methods=methods, models=models,
                   cases=32, development_reuse_of_configured_split=False)
    counts = dict(hits=14, hit_rate=14/32, by_stratum={'F':[6,16], 'M':[8,16]})
    summary = dict(cases=32, scenarios=16, methods=dict.fromkeys(methods, counts))
    result = dict(opened=opening, summary=summary)
    path = tmp_path/'manifest.json'
    identity.verify_development_split(result, path)
    for bad in (dict(seeds=[72000,72015]), dict(cases=31), dict(development_reuse_of_configured_split=True)):
        with pytest.raises(ValueError, match='development split'):
            identity.verify_development_split(dict(result, opened=dict(opening, **bad)), path)
    counts['hits'] = 15
    with pytest.raises(ValueError, match='hit count'):
        identity.verify_development_split(result, path)
    counts['hits'] = 14
    manifest = dict(cases=cases(range(68000,68016)), methods=methods, models=models)
    for seed_offset in (0,1):
        manifest['cases'] = cases(range(68000+seed_offset,68016+seed_offset))
        path.write_text(json.dumps(manifest))
        opening['manifest_sha256'] = content_hash(manifest)
        if seed_offset:
            with pytest.raises(ValueError, match='registered cases'):
                identity.verify_development_split(result, path)
        else:
            identity.verify_development_split(result, path)


def test_dev_selection_requires_exact_frozen_config_and_cases(tmp_path):
    methods = ['strong_pc_morph', 'mbrl_v1', 'mbrl_v2', 'mbrl_v3']
    models = dict.fromkeys(methods[1:], {})
    cfg = {'mission': {'duration_s': 1200}, 'v4r': {'region_file': 'region.json'}}
    registered = cases(range(68000, 68016))
    manifest = dict(cases=registered, methods=methods, models=models,
                    resolved_config=cfg, config_sha256=content_hash(cfg))
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    counts = dict(hits=14, hit_rate=14/32, by_stratum={'F':[6,16], 'M':[8,16]})
    result = dict(opened=dict(seeds=[68000,68015], methods=methods, models=models, cases=32,
                              development_reuse_of_configured_split=False,
                              manifest_sha256=content_hash(manifest)),
                  summary=dict(cases=32, scenarios=16, methods=dict.fromkeys(methods, counts)))
    assert identity.verify_development_split(result, path, expected_cfg=cfg,
                                             expected_cases=registered, require_manifest=True) == 'BOUND_AT_OPENING'
    with pytest.raises(ValueError, match='configuration'):
        identity.verify_development_split(result, path, expected_cfg=dict(cfg, mission={'duration_s': 900}),
                                          expected_cases=registered, require_manifest=True)
    changed = deepcopy(registered)
    changed[0]['target']['range_km'] += 1
    with pytest.raises(ValueError, match='case targets'):
        identity.verify_development_split(result, path, expected_cfg=cfg,
                                          expected_cases=changed, require_manifest=True)
    path.unlink()
    with pytest.raises((ValueError, OSError), match='manifest'):
        identity.verify_development_split(result, path, expected_cfg=cfg,
                                          expected_cases=registered, require_manifest=True)


def test_dev_selection_binds_source_physics_region_and_protocol(tmp_path, monkeypatch):
    methods = ['strong_pc_morph', 'mbrl_v1', 'mbrl_v2', 'mbrl_v3']
    models = dict.fromkeys(methods[1:], {})
    cfg = {'v4r': {'region_file': 'region.json'}}
    registered = cases(range(68000, 68016))
    source = {'commit': 'frozen', 'source_clean': True}
    dependencies, region = {'physics': 'digest'}, {'region.json': 'digest'}
    monkeypatch.setattr(identity, 'source_identity', lambda root: source)
    monkeypatch.setattr(identity, 'dependency_manifest', lambda *a, **kw: dependencies)
    monkeypatch.setattr(identity, 'file_manifest', lambda *a: region)
    monkeypatch.setattr(identity, 'file_sha256', lambda *a: 'protocol-digest')
    manifest = dict(cases=registered, methods=methods, models=models, resolved_config=cfg,
                    config_sha256=content_hash(cfg), source=source, dependencies=dependencies,
                    target_region=region, protocol_sha256='protocol-digest')
    counts = dict(hits=14, hit_rate=14/32, by_stratum={'F':[6,16], 'M':[8,16]})
    opened = dict(seeds=[68000,68015], methods=methods, models=models, cases=32,
                  development_reuse_of_configured_split=False)
    result = dict(opened=opened,
                  summary=dict(cases=32, scenarios=16, methods=dict.fromkeys(methods, counts)))
    path = tmp_path/'manifest.json'

    def verify(value):
        path.write_text(json.dumps(value), encoding='utf-8')
        opened['manifest_sha256'] = content_hash(value)
        return identity.verify_development_split(result, path, expected_cfg=cfg,
                                                 expected_cases=registered,
                                                 expected_root=tmp_path, require_manifest=True)

    assert verify(manifest) == 'BOUND_AT_OPENING'
    for changed in (dict(source={'commit': 'other', 'source_clean': True}),
                    dict(dependencies={'physics': 'other'}),
                    dict(target_region={'region.json': 'other'}),
                    dict(protocol_sha256='other')):
        with pytest.raises(ValueError, match='source, target region, or protocol'):
            verify(dict(manifest, **changed))


@pytest.mark.parametrize('stage', ['telemetry', 'collect'])
def test_public_collection_entry_binds_index_before_dispatch(tmp_path, monkeypatch, stage):
    source = dict(commit='review', source_clean=True)
    monkeypatch.setattr(identity, 'source_identity', lambda *a: source)
    monkeypatch.setattr(identity, 'dependency_manifest', lambda *a, **kw: {})
    monkeypatch.setattr(identity, 'file_manifest', lambda *a: {})
    monkeypatch.setattr(identity, 'runtime_versions', lambda: {})
    monkeypatch.setattr(driver, 'cases_for', lambda *args: cases([8]))
    folder = tmp_path/stage
    def dispatch(fn, jobs, workers, stream=None):
        assert (folder/'collection_manifest.json').exists() and not (folder/'index.json').exists()
        rows = []
        for job in jobs:
            cid = job[0]['case_id']
            path = folder/f'{cid}.npz'
            path.write_bytes(b'unit-test payload')
            row = dict(case=cid, hit=False, sha256=driver._sha(path))
            if stream is not None:
                stream.write(json.dumps(row)+'\n')
            rows.append(row)
        return rows
    monkeypatch.setattr(driver, '_pool', dispatch)
    model = ROOT/'experiments/v4r/mbrl_policy_20261208/nn_drag_model.json'
    args = SimpleNamespace(seeds=[8, 8], model=str(model), policy=None, out=folder,
                           certifier_q_margin=None, workers=1, allow_repeat_scenarios=False,
                           batch_limit=0, resume=False)
    getattr(driver, stage)(args)
    index = json.loads((folder/'index.json').read_text())
    assert identity.verify_collection_index(index, folder, stage) == 'BOUND_AT_OPENING'


def test_summary_uses_supplied_reward():
    from test_learned_drag_evidence import sample
    rows, cs = sample()
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    cfg['reward']['hit_bonus'] = 0.5
    rows[0]['G'] = 0.4
    rows[1]['G'] = 0.5
    with pytest.raises(ValueError, match='terminal reward'):
        driver.summarize(rows, ['pc'], cs, cfg=cfg)
    rows[0]['G'] = 0.5
    assert driver.summarize(rows, ['pc'], cs, cfg=cfg)['methods']['pc']['mean_G'] == 0.5


def test_summary_uses_supplied_duration_and_failure_reward():
    from test_learned_drag_evidence import sample
    rows, cases = sample()
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    cfg['mission']['duration_s'] = 900.
    cfg['reward']['violation'] = -5.
    with pytest.raises(ValueError, match='terminal time outside task'):
        driver.summarize(rows, ['pc'], cases, cfg=cfg)
    rows[0]['t_end'] = 899.
    rows[1]['t_end'] = 900.
    with pytest.raises(ValueError, match='END without 900 s completion'):
        driver.summarize(rows, ['pc'], cases, cfg=cfg)
    rows[0].update(hit=False, G=-5., reason='NOT_CERTIFIED', feasible=False,
                   failure_category='CERTIFICATION_REJECTED', total_failure=True)
    assert driver.summarize(rows, ['pc'], cases, cfg=cfg)['methods']['pc']['mean_G'] == -2.


def test_all_outcome_validation_entries_use_supplied_config():
    from target_rl.v4r.validation import validate_outcome, validate_payload, InvalidScientificOutcome
    from target_rl.v4r.report import validate_evaluation_outcomes
    from test_learned_drag_evidence import sample
    rows, _ = sample()
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    cfg['mission']['duration_s'] = 900.
    cfg['reward']['hit_bonus'] = 0.5
    row = rows[0]
    row.update(G=0.5, t_end=900.)
    assert validate_outcome(row, cfg=cfg) is row
    assert validate_payload({'outcome': {'result': row}}, cfg=cfg)
    assert validate_evaluation_outcomes({'case_F': row}, ['case_F'], method='pc', cfg=cfg)
    row['t_end'] = 1200.
    with pytest.raises(InvalidScientificOutcome, match='terminal time outside task'):
        validate_payload({'outcome': {'result': row}}, cfg=cfg)


@pytest.mark.parametrize('section,key,value,error', [
    ('mission', 'end', 'speed', 'fixed-duration'),
    ('mission', 'duration_s', True, 'positive and finite'),
    ('hit', 'speed_mps', 0., 'positive and finite'),
    ('reward', 'miss_cap', -1., 'nonnegative and finite'),
    ('reward', 'shape', 'unknown', 'unsupported paired reward shape'),
])
def test_summary_rejects_invalid_config(section, key, value, error):
    from test_learned_drag_evidence import sample
    rows, cases = sample()
    cfg = deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    cfg[section][key] = value
    with pytest.raises(ValueError, match=error):
        driver.summarize(rows, ['pc'], cases, cfg=cfg)


@pytest.mark.parametrize('error', [None, 'gap', 'duplicate', 'wrong_count', 'wrong_end', 'fractional_count',
                                  'missing_count', 'invalid_execution', 'zero_duration', 'state_gap',
                                   'rollout_mismatch', 'sample_mismatch', 'missing_samples',
                                   'margin_mismatch', 'footer_state'])
def test_full_evidence_chronology(tmp_path, error):
    import gzip
    from certified_flight.diagnostics import MARGIN_NAMES
    from target_rl.v4r.paired_evidence import check_evidence
    from test_learned_drag_evidence import sample
    rows, cs = sample()
    row, case = rows[0], cs[0]
    row['evidence_stats'].update(attempted_steps=3 if error == 'wrong_count' else 2, committed_steps=2)
    if error == 'fractional_count':
        row['evidence_stats']['committed_steps'] = 2.0
    if error == 'missing_count':
        del row['evidence_stats']['attempted_steps']
    x0, x1, x2 = [1., 2., 3., 4.], [5., 6., 7., 8.], [20000., 1250., 0., 100004.]
    margins = [.2]*len(MARGIN_NAMES)
    row['evidence_stats']['minimum_margins'] = dict.fromkeys(MARGIN_NAMES, .2)
    def truth_rollout(start, end):
        # x contains substep endpoints. RK samples start with the pre-step state.
        samples = [[value]+[0.]*29 for value in start] + [[0.]*30 for _ in range(8)]
        return {'x': [end]*6, 'samples': samples, 'margins': margins}

    header = dict(kind='header', schema='plan-flight-evidence/1',
                  initial_state={'attributes': {'t': 1194., 'x': x0, 's0': 4.}},
                  metadata=dict(case=case['case_id'], method='strong_pc_morph'))
    first = dict(kind='decision', before={'t':1194., 'x':x0}, t_end=1197., x_end=x1,
                 execution={'truth_rollout': truth_rollout(x0, x1)})
    last = dict(kind='decision', before={'t':1198. if error == 'gap' else 1197.,
                                         'x':x0 if error == 'state_gap' else x1},
                t_end=1199. if error == 'wrong_end' else 1200., x_end=x2,
                 execution={'truth_rollout': truth_rollout(x1, x2)})
    if error == 'rollout_mismatch':
        last['execution']['truth_rollout']['x'][-1] = x0
    if error == 'sample_mismatch':
        last['execution']['truth_rollout']['samples'][0][0] = x0[0]
    if error == 'missing_samples':
        del last['execution']['truth_rollout']['samples']
    if error == 'zero_duration':
        last['t_end'] = 1197.
    if error == 'margin_mismatch':
        last['execution']['truth_rollout']['margins'] = [.1]*len(MARGIN_NAMES)
    if error == 'footer_state':
        last['x_end'] = [21000., 1250., 0., 100004.]
        last['execution']['truth_rollout']['x'][-1] = last['x_end']
    if error == 'invalid_execution':
        last['execution'] = True
    records = [header, first, last, dict(row, kind='outcome', target=case['target']['name'], exception=None)]
    if error == 'duplicate':
        records.insert(2, first)
    folder = tmp_path/row['method']
    folder.mkdir()
    path = folder/(case['case_id']+'.jsonl.gz')
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record)+'\n')
    row['evidence_sha256'] = driver._sha(path)
    if error:
        with pytest.raises(ValueError, match='timeline|counts|duration|state|endpoint|execution|margins'):
            check_evidence(tmp_path, row, case, expected_start_s=1194.)
    else:
        assert check_evidence(tmp_path, row, case, expected_start_s=1194.)

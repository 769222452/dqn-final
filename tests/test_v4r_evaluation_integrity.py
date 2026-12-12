"""Independent-test aggregates cannot promote invalid cached flights to results."""

import gzip
import math
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from target_rl import config

from target_rl.plan_identity import (IdentityMismatch, RECORD_SCHEMA,
                                     content_hash, file_sha256)
from target_rl.v4r import report, runner, stage_integrity
from target_rl.v4r.validation import InvalidScientificOutcome


def _cfg(seeds=(17,), bootstrap=None):
    cfg = deepcopy(config.load(Path(__file__).resolve().parents[1]/'configs/v4r_full.yaml'))
    cfg['v4r']['training_seeds'] = list(seeds)
    if bootstrap is not None:
        cfg['experiment']['bootstrap'] = bootstrap
    return cfg


def _terminal():
    return dict(failure_category='COMPLETED_MISS', exception=None, reason='END',
                G=-.5 * math.log2(math.hypot(2., .4)), t_end=1200.0, range_km=1200.0, V_end=1300.0,
                dD_km=-10.0, dV_mps=10.0, hit=False,
                physical_violation=False, total_failure=False,
                n_switches=0, wall_s=1.0, evidence_stats={})


def _cases():
    return [dict(case_id=f'case_{i}', scenario_id=f'scenario_{i//2}')
            for i in range(1024)]


@pytest.mark.parametrize('change', [
    {'failure_category': 'ENGINEERING_EXCEPTION', 'reason': 'END'},
    {'t_end': None},
    {'wall_s': float('nan')},
    {'evidence_stats': {'minimum_margins': {'heat': '+Infinity'}}},
    {'hit': True},
    {'evidence_stats': {'attempted_steps': 0, 'committed_steps': 0}},
    {'physical_violation': True},
])
def test_evaluation_outcome_validation_rejects_non_scientific_rows(change):
    row = _terminal() | change
    with pytest.raises(InvalidScientificOutcome):
        report.validate_evaluation_outcomes({'case_0': row}, ['case_0'], method='pc')


def test_evaluation_outcome_validation_requires_exact_case_ids():
    with pytest.raises(InvalidScientificOutcome, match='independent-test case'):
        report.validate_evaluation_outcomes({'case_0': _terminal()},
                                            ['case_0', 'case_1'], method='pc')


def _stub_policies(monkeypatch):
    monkeypatch.setattr(runner, 'legacy_parent',
                        lambda cfg, morph, identity: SimpleNamespace(identity=f'legacy_{morph}'))
    monkeypatch.setattr(runner, 'load_frozen_policy',
                        lambda out, manifest, cfg, seed, morph:
                        SimpleNamespace(identity=f'rl_{morph}_{seed}'))


def _write_flight_evidence(out, case, *, morph=False, policy_hash='legacy_False',
                           outcome=None):
    """Build one immutable cached flight and its genuine gzip footer."""
    outcome = _terminal() if outcome is None else outcome
    mode = 'morph' if morph else 'fixed'
    key = dict(case=case['case_id'], method='policy', policy_hash=policy_hash,
               evidence=True, morph=morph)
    relative = f'{mode}/full_evidence/{case["case_id"]}.jsonl.gz'
    evidence = out/'evaluation'/relative
    evidence.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(evidence, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps({'kind': 'header'})+'\n')
        footer = {name: value for name, value in outcome.items() if name != 'wall_s'}
        stream.write(json.dumps(dict(kind='outcome', **footer))+'\n')
    result = dict(schema='v4r-full-flight/1', key=key,
                  outcome={'result': outcome}, evidence_file=relative,
                  evidence_sha256=file_sha256(evidence))
    envelope = dict(schema=RECORD_SCHEMA, identity='experiment', key=key,
                    dependency_identity=content_hash(key), result=result,
                    result_sha256=content_hash(result))
    path = out/'evaluation'/mode/'store'/'results'/'flights'/(content_hash(key)+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope), encoding='utf-8')
    return evidence


def test_cached_flight_requires_complete_matching_gzip(tmp_path):
    case = {'case_id': 'case_0'}
    manifest = {'id': 'experiment', 'resolved_config': _cfg()}
    outcome = _terminal()
    evidence = _write_flight_evidence(tmp_path, case, outcome=outcome)
    assert stage_integrity.verify_flight_evidence(
        tmp_path, manifest, case, False, 'legacy_False', outcome)['outcome']['result'] == outcome
    evidence.write_bytes(evidence.read_bytes()[:-8])
    with pytest.raises(IdentityMismatch, match='incomplete'):
        stage_integrity.verify_flight_evidence(
            tmp_path, manifest, case, False, 'legacy_False', outcome)
    evidence.unlink()
    with pytest.raises(IdentityMismatch, match='missing'):
        stage_integrity.verify_flight_evidence(
            tmp_path, manifest, case, False, 'legacy_False', outcome)


def test_cached_flight_footer_must_match_aggregate(tmp_path):
    case = {'case_id': 'case_0'}
    outcome = _terminal()
    _write_flight_evidence(tmp_path, case, outcome=outcome)
    changed = outcome | {'G': 0.1}
    with pytest.raises(IdentityMismatch, match='aggregate differs'):
        stage_integrity.verify_flight_evidence(
            tmp_path, {'id': 'experiment', 'resolved_config': _cfg()}, case, False, 'legacy_False', changed)


def test_cached_flight_rejects_valid_but_modified_gzip(tmp_path):
    case = {'case_id': 'case_0'}
    outcome = _terminal()
    evidence = _write_flight_evidence(tmp_path, case, outcome=outcome)
    with gzip.open(evidence, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps({'kind': 'header', 'changed': True})+'\n')
        footer = {name: value for name, value in outcome.items() if name != 'wall_s'}
        stream.write(json.dumps(dict(kind='outcome', **footer))+'\n')
    with pytest.raises(IdentityMismatch, match='gzip evidence differs'):
        stage_integrity.verify_flight_evidence(
            tmp_path, {'id': 'experiment', 'resolved_config': _cfg()}, case, False, 'legacy_False', outcome)


def test_run_evaluate_cached_aggregate_missing_gzip_does_not_rerun(tmp_path, monkeypatch):
    _stub_policies(monkeypatch)
    cases = _cases()
    outcomes = {case['case_id']: _terminal() for case in cases}
    record = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                  method='legacy_fixed', morph=False, policy_hash='legacy_False',
                  outcomes=outcomes, completed_at='2026-12-02T00:00:00Z')
    record['sha256'] = content_hash(record)
    path = tmp_path/'evaluation'/'legacy_fixed.json'
    path.parent.mkdir()
    path.write_text(json.dumps(record), encoding='utf-8')
    monkeypatch.setattr(runner, '_flight_pairs',
                        lambda *args, **kwargs: pytest.fail('cached flight was rerun'))
    with pytest.raises(IdentityMismatch, match='full-flight result is missing'):
        runner.run_evaluate(tmp_path, {'id': 'experiment'},
                            _cfg(),
                            {'splits': {'test': cases}}, 1, None)


def test_run_evaluate_rejects_validly_hashed_cached_engineering_result(tmp_path, monkeypatch):
    _stub_policies(monkeypatch)
    cases = _cases()
    outcomes = {case['case_id']: _terminal() for case in cases}
    outcomes['case_13']['failure_category'] = 'ENGINEERING_EXCEPTION'
    record = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                  method='legacy_fixed', morph=False, policy_hash='legacy_False',
                  outcomes=outcomes, completed_at='2026-12-02T00:00:00Z')
    record['sha256'] = content_hash(record)
    path = tmp_path/'evaluation'/'legacy_fixed.json'
    path.parent.mkdir()
    path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(InvalidScientificOutcome, match='legacy_fixed/case_13'):
        runner.run_evaluate(tmp_path, {'id': 'experiment'},
                            _cfg(),
                            {'splits': {'test': cases}}, 1, None)


def test_run_evaluate_rejects_new_incomplete_result_before_write(tmp_path, monkeypatch):
    _stub_policies(monkeypatch)
    cases = _cases()
    outcomes = {case['case_id']: _terminal() for case in cases}
    outcomes['case_44'].pop('t_end')
    monkeypatch.setattr(runner, '_flight_pairs', lambda *args, **kwargs: outcomes)
    with pytest.raises(InvalidScientificOutcome, match='legacy_fixed/case_44'):
        runner.run_evaluate(tmp_path, {'id': 'experiment'},
                            _cfg(),
                            {'splits': {'test': cases}}, 1, None)
    assert not (tmp_path/'evaluation'/'legacy_fixed.json').exists()


def test_build_report_rejects_cached_pc_without_terminal(tmp_path):
    cases = _cases()
    first = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                 method='legacy_fixed', morph=False, policy_hash='legacy_hash',
                 outcomes={case['case_id']: _terminal() for case in cases})
    first['sha256'] = content_hash(first)
    outcomes = {case['case_id']: _terminal() for case in cases}
    outcomes['case_3']['reason'] = None
    row = dict(schema='v4r-independent-test/1', experiment_id='experiment',
               method='strong_pc_fixed', morph=False, policy_hash=None,
               outcomes=outcomes)
    row['sha256'] = content_hash(row)
    first_path = tmp_path/'evaluation'/'legacy_fixed.json'
    first_path.parent.mkdir()
    first_path.write_text(json.dumps(first), encoding='utf-8')
    path = tmp_path/'evaluation'/'strong_pc_fixed.json'
    path.write_text(json.dumps(row), encoding='utf-8')
    with pytest.raises(InvalidScientificOutcome, match='strong_pc_fixed/case_3'):
        report.build_report(tmp_path, {'id': 'experiment'},
                            _cfg(), cases)
    assert not (tmp_path/'V4R_REPORT.json').exists()


def test_build_report_accepts_valid_rl_morph_method_identity(tmp_path):
    cases = _cases()
    seeds = [17, 23, 41, 59, 83]
    names = ['legacy_fixed', 'strong_pc_fixed', 'legacy_morph', 'strong_pc_morph']
    names += [f'rl_{mode}_s{seed}' for mode in ('fixed', 'morph') for seed in seeds]
    folder = tmp_path/'evaluation'
    folder.mkdir()
    for name in names:
        row = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                   method=name, morph='_morph' in name,
                   policy_hash=None if name.startswith('strong_pc_') else name,
                   outcomes={case['case_id']: _terminal() for case in cases})
        row['sha256'] = content_hash(row)
        (folder/f'{name}.json').write_text(json.dumps(row), encoding='utf-8')
    result = report.build_report(tmp_path,
                                 {'id': 'experiment', 'source': {'commit': 'abc'}},
                                 _cfg(seeds, 10), cases)
    assert result['test_cases'] == 1024
    assert result['method_summaries']['rl_morph_s17']['cases'] == 1024


def test_discordant_targets_do_not_disappear_when_scenario_net_cancels():
    cases = _cases()
    ids = [case['case_id'] for case in cases]
    left = {case_id: dict(hit=False, G=0.0) for case_id in ids}
    right = {case_id: dict(hit=False, G=0.0) for case_id in ids}
    left['case_0']['hit'] = True
    left['case_0']['G'] = 1.0
    right['case_1']['hit'] = True
    right['case_1']['G'] = 1.0
    effect = report._paired_effects({'left_17': left, 'right_17': right},
                                    cases, [17], ('left_{seed}', 'right_{seed}'), 10)
    assert effect['mean_hit_difference'] == 0.0
    assert effect['paired_case_discordance_fraction'] == 2 / 1024
    assert effect['paired_scenario_any_discordance_fraction'] == 1 / 512
    assert effect['paired_scenario_net_discordance_fraction'] == 0.0


def test_cached_evaluation_stage_rechecks_policy_and_scientific_case(tmp_path, monkeypatch):
    _stub_policies(monkeypatch)
    monkeypatch.setattr(stage_integrity, 'legacy_parent', runner.legacy_parent)
    checked = []
    monkeypatch.setattr(stage_integrity, 'verify_flight_evidence',
                        lambda out, manifest, case, morph, policy_hash, aggregate:
                        checked.append((case['case_id'], morph, policy_hash)))
    cases = _cases()
    names = ('legacy_fixed', 'strong_pc_fixed', 'rl_fixed_s17',
             'legacy_morph', 'strong_pc_morph', 'rl_morph_s17')
    marker = {}
    folder = tmp_path/'evaluation'
    folder.mkdir()
    for name in names:
        morph = '_morph' in name
        policy_hash = None if name.startswith('strong_pc_') else (
            f'legacy_{morph}' if name.startswith('legacy_') else f'rl_{morph}_17')
        row = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                   method=name, morph=morph, policy_hash=policy_hash,
                   outcomes={case['case_id']: _terminal() for case in cases})
        row['sha256'] = content_hash(row)
        (folder/f'{name}.json').write_text(json.dumps(row), encoding='utf-8')
        marker[name] = {'cases': 1024, 'path': f'evaluation/{name}.json'}
    cfg = _cfg()
    manifest = {'id': 'experiment'}
    # A historical Windows marker can coexist with current POSIX markers.
    marker['legacy_fixed']['path'] = r'evaluation\legacy_fixed.json'
    rows = stage_integrity.verify_evaluation(tmp_path, manifest, cfg, cases, marker)
    assert set(rows) == set(names)
    assert len(checked) == len(names)*len(cases)
    path = folder/'rl_morph_s17.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record['policy_hash'] = 'wrong-but-well-hashed'
    record['sha256'] = content_hash({k: v for k, v in record.items() if k != 'sha256'})
    path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(Exception, match='identity changed'):
        stage_integrity.verify_evaluation(tmp_path, manifest, cfg, cases, marker)


def test_cached_report_stage_rechecks_markdown_and_figures(tmp_path):
    cases = _cases()
    seeds = [17, 23, 41, 59, 83]
    names = ['legacy_fixed', 'strong_pc_fixed', 'legacy_morph', 'strong_pc_morph']
    names += [f'rl_{mode}_s{seed}' for mode in ('fixed', 'morph') for seed in seeds]
    methods = {name: {case['case_id']: _terminal() for case in cases} for name in names}
    folder = tmp_path/'evaluation'
    folder.mkdir()
    for name in names:
        row = dict(schema='v4r-independent-test/1', experiment_id='experiment',
                   method=name, morph='_morph' in name,
                   policy_hash=None if name.startswith('strong_pc_') else name,
                   outcomes=methods[name])
        row['sha256'] = content_hash(row)
        (folder/f'{name}.json').write_text(json.dumps(row), encoding='utf-8')
    manifest = {'id': 'experiment', 'source': {'commit': 'abc'}}
    cfg = _cfg(seeds, 10)
    built = report.build_report(tmp_path, manifest, cfg, cases)
    marker = {'path': 'V4R_REPORT_ZH.md', 'report_hash': built['sha256'],
              'markdown_sha256': file_sha256(tmp_path/'V4R_REPORT_ZH.md')}
    assert stage_integrity.verify_report(tmp_path, manifest, cfg, cases, marker, methods) == built
    (tmp_path/'V4R_REPORT_ZH.md').write_text('changed', encoding='utf-8')
    with pytest.raises(Exception, match='report identity changed'):
        stage_integrity.verify_report(tmp_path, manifest, cfg, cases, marker, methods)

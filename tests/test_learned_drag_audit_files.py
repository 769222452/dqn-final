"""End-to-end file interfaces with small artificial datasets."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from target_rl.plan_identity import content_hash, file_sha256
from test_learned_drag_evidence import sample

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from audit_learned_drag import audit_files, check_archive_index
from index_paired_archive import receipt
from audit_plan_labels import audit as label_audit
from describe_paired_targets import describe
from v4r_learned_drag import policy_test_gates, summarize


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


@pytest.mark.parametrize('use_bound_config', [False, True])
def test_historical_and_bound_file_reports(tmp_path, use_bound_config):
    rows, cases = sample()
    from target_rl import config
    frozen = config.load('configs/v4r_decision_restart_s23.yaml')
    cfg = frozen
    if use_bound_config:
        cfg = dict(frozen, mission=dict(duration_s=900.), reward=dict(
            hit_bonus=1.5, violation=-5., miss_cap=2., range_scale_km=10., speed_scale_mps=25.))
        rows[0].update(t_end=900., G=1.5)
        rows[1].update(t_end=900., range_km=130., dD_km=30., hit=False, G=-2.,
                       failure_category='COMPLETED_MISS')
    manifest = dict(methods=['pc'], cases=cases, controllers={'pc': {'kind':'legacy_pc'}}, models={})
    if use_bound_config:
        manifest['resolved_config'] = cfg
    mf = write(tmp_path/'manifest.json', manifest)
    opened = dict(methods=['pc'], cases=2, models={})
    op = write(tmp_path/'opened.json', opened)
    raw = tmp_path/'flights.jsonl'
    raw.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
    result = dict(schema='v4r-learned-drag-paired-test/2', opened=opened,
                  summary=summarize(rows, ['pc'], cases, cfg=cfg))
    rp = write(tmp_path/'result.json', result)
    assert audit_files(mf, op, raw, rp)['manifest_origin'] == 'EXTERNALLY_SUPPLIED_HISTORICAL_MANIFEST'
    manifest['resolved_config'] = cfg
    write(mf, manifest)
    opened['manifest_sha256'] = content_hash(manifest)
    write(op, opened)
    write(rp, result)
    assert audit_files(mf, op, raw, rp)['status'] == 'VALID'
    result['summary']['methods']['pc']['hits'] += 1
    write(rp, result)
    with pytest.raises(ValueError, match='hits'):
        audit_files(mf, op, raw, rp)
    raw.write_text(raw.read_text(encoding='utf-8')+'\n{bad json}\n', encoding='utf-8')
    audit = audit_files(mf, op, raw, rp)
    assert audit['status'] == 'INVALID' and 'line 3:' in audit['errors'][0]


@pytest.mark.parametrize('rate,interval,passes', [(.90,[.01,.1],False), (.95,[-.02,.1],False),
                                                  (.91,[.001,.12],True)])
def test_gate_is_strict_and_conjunctive(rate, interval, passes):
    s = dict(methods=dict(mbrl_policy=dict(hit_rate=rate)),
             paired=[dict(comparison='mbrl_policy minus strong_pc_morph', hit_95pct=interval)])
    assert policy_test_gates(s)['both_met'] == passes


@pytest.mark.parametrize('interval,historical', [([-.12,-.01], True), ([-.12,0.], False), ([0.,.12], False)])
def test_superiority_rejects_negative_or_zero_touching_intervals(interval, historical):
    s = dict(methods=dict(mbrl_policy=dict(hit_rate=.95)), paired=[
        dict(comparison='other minus strong_pc_morph', hit_95pct=[.03,.2]),
        dict(comparison='mbrl_policy minus strong_pc_morph', hit_95pct=interval)])
    assert policy_test_gates(s, historical=True)['both_met'] is historical
    assert not policy_test_gates(s)['both_met']


def test_target_geometry_without_sampling():
    _, cases = sample()
    manifest = dict(cases=cases, methods=['pc'], resolved_config=dict(
        targets=dict(v2=dict(scale=[1,1], margin=1)), hit=dict(range_km=5., speed_mps=25.)))
    # The eligible square has side 8. The fixed hull covers its left half.
    region = dict(region=[[0,0],[10,0],[10,10],[0,10]], fixed_hull=[[0,0],[5,0],[5,10],[0,10]])
    for c, x in zip(cases, [3., 8.]):
        c['target'].update(range_km=x, speed_mps=6.)
    _, r = describe(manifest, region)
    assert r['strata']['M']['eligible_area_share'] == pytest.approx(.5)
    assert r['strata']['M']['common_tolerance_rectangle'] == [[3.,-19.],[13.,31.]]


def test_archive_receipts_detect_missing_duplicate_digest_and_wrong_endpoint(tmp_path):
    import gzip
    rows, cases = sample()
    archive = tmp_path / 'pc'
    archive.mkdir()
    entries = []
    for r, c in zip(rows, cases):
        path = archive / (c['case_id'] + '.jsonl.gz')
        header = dict(kind='header', schema='plan-flight-evidence/1',
                      metadata=dict(case=c['case_id'], method='strong_pc_morph'))
        footer = dict(r, kind='outcome', target=c['target']['name'], exception=None)
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            stream.write(json.dumps(header)+'\n'+json.dumps({'filler': 'x'*(2**20+21)})+'\n'+json.dumps(footer))
        entries.append(receipt(path))
        r['evidence_sha256'] = file_sha256(path)
    index = tmp_path / 'archive.jsonl'
    def write_entries(items):
        index.write_text('\n'.join(map(json.dumps, items)), encoding='utf-8')
    write_entries(entries)
    assert check_archive_index(index, rows, cases) == 2
    for items, message in [(entries[:1], 'missing'), (entries+entries[:1], 'repeated'),
                           ([dict(entries[0], sha256='0'*64), entries[1]], 'digest'),
                           ([dict(entries[0], outcome=dict(entries[0]['outcome'], G=0)), entries[1]], 'outcome')]:
        write_entries(items)
        with pytest.raises(ValueError, match=message):
            check_archive_index(index, rows, cases)


def test_readonly_label_audit_uses_real_index_and_flags_short_sample(tmp_path):
    drag = json.loads((ROOT/'experiments/v4r/mbrl_policy_20261208/nn_drag_model.json').read_text())
    cases = []
    for side, n in [('F', 4), ('M', 1)]:
        cid = 'ld_1_'+side
        obs = np.zeros((n, 30))
        obs[:, -6:] = .4
        obs[np.arange(n), 19 + np.maximum(0, np.arange(n)-1)] = 1.
        plans = np.full((n, 6), .9)
        for phase in range(1, n-1):
            plans[phase+1, :phase] = .4
            plans[phase+1, 3:3+phase] = .4
        path = tmp_path/(cid+'.npz')
        np.savez(path, obs=obs, plans=plans)
        cases.append(dict(case=cid, n_plans=n, sha256=file_sha256(path)))
    ix = write(tmp_path/'index.json', dict(schema='v4r-mbrl-plan-data/1', seeds=[1,1], flights=cases,
               planner=dict(drag_model_sha256=drag['sha256'], certifier_q_margin=.05)))
    weights = [np.zeros(s).tolist() for s in [(30,2),(2,),(2,2),(2,),(2,6),(6,)]]
    model = dict(schema='v4r-mbrl-policy/2', hidden=2, plan_head=weights, correction_head=weights,
                 obs_mean=[0.]*30, obs_std=[1.]*30, phases=[400.,800.], cycle_s=48.,
                 bounds=[[.3]*3+[0.]*3,[.95]*3+[1.]*3], delta=[.08,.08,.3,.1,.25,.3],
                 drag_model=drag, certifier_q_margin=.05, fit_cases=['ld_1_F'], holdout_scenarios=[],
                 n_flights=1, n_plans=4, fit_identity=dict(plan_data=[dict(index_sha256=file_sha256(ix))]))
    model['sha256'] = content_hash(model)
    path = write(tmp_path/'frozen.json', model)
    r = label_audit(path, [tmp_path])['rounds'][0]
    assert r['short_flights'][0]['case'] == 'ld_1_M'
    metrics = r['correction_dimensions_by_phase']['train/phase_1']
    assert metrics['clipped_fraction'] == [1.]*6
    assert metrics['original_plan_rmse'] != metrics['clipped_delta_rmse']
    assert r['pooled_by_split']['train']['clipped_components'] == 12
    assert r['pooled_by_split']['train']['components'] == 18
    relevance = r['components_by_phase_status']['train']
    assert relevance['active']['corrections'] == 3
    assert relevance['active']['components'] == 12
    assert relevance['active']['clipped_components'] == 12
    assert relevance['active']['original_plan_rmse'] == pytest.approx(.5)
    assert relevance['expired']['corrections'] == 2
    assert relevance['expired']['components'] == 6
    assert relevance['expired']['clipped_components'] == 0
    assert relevance['expired']['original_plan_rmse'] == pytest.approx(0.)
    with (tmp_path/'ld_1_M.npz').open('ab') as stream:
        stream.write(b'!')
    with pytest.raises(ValueError, match='digest'):
        label_audit(path, [tmp_path])

import json
from pathlib import Path
import pytest
from experiments.conference_300s_g42 import common

def test_identity_refuses_changed_configuration(tmp_path):
    p = tmp_path/'identity.json'
    common.bind_identity(p, {'model':'a', 'config':{'budget':80}})
    common.bind_identity(p, {'model':'a', 'config':{'budget':80}})
    with pytest.raises(ValueError, match='differs'):
        common.bind_identity(p, {'model':'b', 'config':{'budget':80}})
    assert json.loads(p.read_text())['model'] == 'a'

def test_new_scenarios_do_not_reuse_historical_test():
    from rollout_improvement.evaluation import test_set_points
    p = Path(__file__).resolve().parents[1]
    s = json.loads((p/'scenarios.json').read_text())
    offsets = [(r['offset_h_m'], r['offset_V_mps']) for r in s['test']]
    old = set()
    for name in ('development','held-out-1','held-out-2','held-out-3'):
        old.update(test_set_points(name)[0])
    assert len(offsets) == len(set(offsets)) == 40
    assert not set(offsets) & old
    assert all(abs(h)<=2000 and abs(v)<=100 for h,v in offsets)

def test_runtime_keeps_protections_and_candidate_scope(tmp_path):
    # Configuration-only fixture; this is never loaded as a deployable model.
    model = tmp_path/'controller.npz'
    meta = json.loads((common.ROOT/'data/surrogate_v4c/controller.json').read_text(encoding='utf-8'))
    meta['mission_sha256'] = common.sha256(common.ROOT/common.MISSION)
    meta['candidate_count'] = 2089
    meta['candidate_ids_sha256'] = common.canonical_hash(common.allowed_ids())
    meta['physical'] = {'start_geometry': common.START}
    model.with_suffix('.json').write_text(json.dumps(meta), encoding='utf-8')
    a = common.runtime(model, fixed=False)
    b = common.runtime(model, fixed=True)
    assert a['physical']['allowed_geometry_ids'] == common.allowed_ids()
    assert b['physical']['allowed_geometry_ids'] == [common.START]
    for c in (a,b):
        assert c['physical']['start_geometry'] == 'ladder_00000'
        assert c['physical']['mission'] == common.MISSION
        assert c['physical']['snapshot'] == 'data/geometry_f8d2000b'
        assert c['physical']['transition']['duration_s'] == 8
        assert c['safety_options']['lookahead_enabled']
        assert c['safety_options']['lookahead_horizon_s'] == 30
        assert c['physical']['ocp']['audit_dt_s'] == .1
        assert c['dead_end_retry']['enabled']

def test_1200s_model_is_not_relabelled_as_300s():
    with pytest.raises(ValueError, match='different mission'):
        common.runtime(common.ROOT/'data/surrogate_v4c/controller.npz')

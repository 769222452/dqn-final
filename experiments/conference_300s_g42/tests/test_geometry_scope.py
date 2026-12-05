import json
from pathlib import Path
import pytest
from certified_flight.aero import AeroDatabase
from experiments.conference_300s_g42 import common,policy_stage,surrogate_stage
from experiments.conference_300s_2089 import policy_stage as original
import numpy as np


def test_only_initial_geometry_and_experiment_identity_change_in_protocol():
    before=json.loads((common.ROOT/'experiments/conference_300s_2089/protocol.json').read_text(encoding='utf-8'))
    after=json.loads(Path(__file__).parents[1].joinpath('protocol.json').read_text(encoding='utf-8'))
    for key in ('surrogate','evaluation','resources','modes','seeds','mission_s','mission_config','objective','safety_variant','task_definition'):
        assert before[key]==after[key],key
    expected=dict(before['training'],iterations=300,early_stop_no_accept=12,clean_sweep_stop=False)
    assert after['training']==expected
    assert after['geometry_count']==2089
    assert after['start_geometry']=='ladder_00000'
    assert after['start_geometry_display']=='G42'
    assert after['excluded_geometry_ids']==before['excluded_geometry_ids']
    assert common.allowed_ids()==json.loads((common.ROOT/'experiments/conference_300s_2089/allowed_geometry_ids.json').read_text())


def test_original_absolute_cl_training_is_called_unchanged():
    assert policy_stage.T.train is original.T.train
    assert policy_stage.R.dispatch is original.R.dispatch
    assert policy_stage.ChainPolicy is original.ChainPolicy
    assert policy_stage.FEATURE_DEFINITION==original.FEATURE_DEFINITION
    assert policy_stage.SEEDS==original.SEEDS and policy_stage.MODES==original.MODES
    assert policy_stage.DECISION_S==12


def test_exactly_two_geometries_excluded_without_reindexing():
    full=AeroDatabase(common.ROOT/common.SNAPSHOT)
    allowed=common.allowed_ids()
    assert len(allowed)==len(set(allowed))==2089
    assert set(full.ids)-set(allowed)=={'F8D_01351','F8D_00081'}
    assert 'ladder_00081' in allowed
    db=AeroDatabase(common.ROOT/common.SNAPSHOT,allowed_ids=allowed)
    assert list(db.ids)==list(full.ids)
    for m,cl in ((7.6,.025),(8.,.015),(6.,.04),(5.75,.06)):
        assert db.generate(m,cl)['geometry_id'] in allowed
    assert surrogate_stage.physical_config()['allowed_geometry_ids']==allowed


def test_g42_is_documented_undeformed_parent_and_unmodified_runtime_entry():
    base=Path(__file__).parents[1]
    proof=json.loads((base/'g42_identity.json').read_text(encoding='utf-8'))
    for name,digest in proof['source_sha256'].items():
        assert common.sha256(base/'provenance'/name)==digest
    source=np.load(base/'provenance/BrakeLadder_p2_grid.npz',allow_pickle=False)
    runtime=np.load(common.ROOT/common.SNAPSHOT/'aerodynamics/p2_grid.npz',allow_pickle=False)
    legacy=np.load(common.ROOT/'data/geometry_subset/aerodynamics/p2_grid.npz',allow_pickle=False)
    a=list(source['geometry_ids']).index(common.START)
    b=list(runtime['geometry_ids']).index(common.START)
    c=list(legacy['geometry_ids']).index('G42')
    assert source['parents'][a]=='G42'
    assert np.count_nonzero(source['upper'][a])==np.count_nonzero(source['lower'][a])==0
    for field in ('mach_grid','alpha_deg_grid'):
        assert np.array_equal(source[field],runtime[field])
        assert np.array_equal(legacy[field],runtime[field])
    for field in ('CL','CD_pressure','usable_p2'):
        assert np.array_equal(source[field][a],runtime[field][b])
    for field in ('CL','CD_pressure'):
        error=float(np.max(np.abs(runtime[field][b]-legacy[field][c])))
        assert error==proof['historical_G42_coefficient_max_abs_difference'][field]
        assert error<1e-13
    assert common.sha256(common.ROOT/common.SNAPSHOT/'manifest.json')==proof['snapshot_sha256']
    assert common.sha256(common.ROOT/common.SNAPSHOT/'aerodynamics/p2_grid.npz')==proof['grid_sha256']


def test_fixed_g42_generator_cannot_change_geometry():
    db=AeroDatabase(common.ROOT/common.SNAPSHOT,allowed_ids=[common.START])
    for mach,cl in ((7.6,.025),(8.,.015),(6.,.04),(5.75,.06)):
        assert db.generate(mach,cl)['geometry_id']==common.START


def test_initial_geometry_change_rejects_old_proxy_metadata(tmp_path):
    model=tmp_path/'controller.npz'
    meta=json.loads((common.ROOT/'data/surrogate_v4c/controller.json').read_text(encoding='utf-8'))
    meta.update(mission_sha256=common.sha256(common.ROOT/common.MISSION),candidate_count=2089,
                candidate_ids_sha256=common.canonical_hash(common.allowed_ids()),
                physical={'start_geometry':'F8D_01412'})
    model.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='initial-geometry experiment'):
        common.runtime(model)


def test_early_stop_remains_twelve_rejections_and_resets_on_acceptance():
    rows=lambda n:[{'iteration':i,'accepted':False} for i in range(n)]
    assert policy_stage.no_accept_stop(rows(11),4) is None
    assert policy_stage.no_accept_stop(rows(12),4)=='no candidate accepted in 12 iterations'
    h=rows(20);h[8]['accepted']=True
    assert policy_stage.no_accept_stop(h,4) is None
    h.append({'iteration':20,'accepted':False})
    assert policy_stage.no_accept_stop(h,4)


@pytest.mark.parametrize('count,hash_value',[(2091,'old'),(2089,'wrong')])
def test_previous_or_altered_candidate_proxy_rejected(tmp_path,count,hash_value):
    model=tmp_path/'controller.npz'
    meta=json.loads((common.ROOT/'data/surrogate_v4c/controller.json').read_text(encoding='utf-8'))
    meta.update(mission_sha256=common.sha256(common.ROOT/common.MISSION),candidate_count=count,candidate_ids_sha256=hash_value)
    model.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='allowed candidate set'):common.runtime(model)

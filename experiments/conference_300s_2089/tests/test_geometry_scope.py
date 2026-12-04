import json
from pathlib import Path
import pytest
from certified_flight.aero import AeroDatabase
from experiments.conference_300s_2089 import common,policy_stage,surrogate_stage
from experiments.conference_300s_retrain import policy_stage as original


def test_only_library_identity_changes_in_protocol():
    before=json.loads((common.ROOT/'experiments/conference_300s_retrain/protocol.json').read_text(encoding='utf-8'))
    after=json.loads(Path(__file__).parents[1].joinpath('protocol.json').read_text(encoding='utf-8'))
    for key in ('surrogate','evaluation','resources','modes','seeds','mission_s','mission_config','objective','safety_variant','task_definition'):
        assert before[key]==after[key],key
    expected=dict(before['training'],iterations=300,early_stop_no_accept=12,clean_sweep_stop=False)
    assert after['training']==expected
    assert after['geometry_count']==2089
    assert after['start_geometry']=='F8D_01412'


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


def test_initial_geometry_is_remaining_minimum_cd():
    evidence=json.loads(Path(__file__).parents[1].joinpath('start_geometry_selection.json').read_text(encoding='utf-8'))
    db=AeroDatabase(common.ROOT/common.SNAPSHOT,allowed_ids=common.allowed_ids())
    actual=db.generate(evidence['Mach'],.025)
    assert actual['geometry_id']==common.START=='F8D_01412'
    assert actual==evidence['result']


@pytest.mark.parametrize('count,hash_value',[(2091,'old'),(2089,'wrong')])
def test_previous_or_altered_candidate_proxy_rejected(tmp_path,count,hash_value):
    model=tmp_path/'controller.npz'
    meta=json.loads((common.ROOT/'data/surrogate_v4c/controller.json').read_text(encoding='utf-8'))
    meta.update(mission_sha256=common.sha256(common.ROOT/common.MISSION),candidate_count=count,candidate_ids_sha256=hash_value)
    model.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='allowed candidate set'):common.runtime(model)

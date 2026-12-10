"""Immutable V4R job attempts distinguish interruptions from engineering failures."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from target_rl import config

from target_rl.plan_identity import IdentityMismatch, content_hash
from target_rl.v4r.store import V4RStore


def _store(folder):
    store = object.__new__(V4RStore)
    store.out = folder
    store.identity = 'frozen-test-identity'
    store.morph = False
    store.cfg = config.load(Path(__file__).resolve().parents[1]/'configs/v4r_full.yaml')
    return store


def _attempts(store, key):
    job_id = content_hash(dict(experiment=store.identity,
                               geometry_permission=store.morph, job=key))
    folder = store.out / 'fixed' / 'attempts' / job_id
    return [json.loads(path.read_text(encoding='utf-8'))
            for path in sorted(folder.glob('*.json'))]


def _valid_payload():
    return dict(result=dict(
        G=1.0, t_end=1200.0, range_km=2000.0, V_end=1400.0,
        dD_km=0.0, dV_mps=0.0, reason='END', hit=True,
        failure_category='COMPLETED_HIT', exception=None,
    ))


def test_engineering_failure_blocks_same_identity_retry_and_retains_source(tmp_path):
    store = _store(tmp_path)
    key = dict(case='case_1', t=48.0, action_id=2)

    def failed_operation():
        raise ValueError('certificate bookkeeping drift')

    with pytest.raises(ValueError, match='bookkeeping drift'):
        store._attempt(key, failed_operation)
    records = _attempts(store, key)
    assert len(records) == 1
    assert records[0]['status'] == 'ENGINEERING_EXCEPTION'
    assert records[0]['identity'] == store.identity
    assert records[0]['key'] == key
    assert records[0]['exception'] == 'ValueError'
    assert 'bookkeeping drift' in records[0]['message']

    called = []
    with pytest.raises(RuntimeError, match='previously had an engineering exception'):
        store._attempt(key, lambda: called.append(True) or _valid_payload())
    assert called == []
    assert _attempts(store, key) == records


def test_interrupted_attempt_can_resume_without_erasing_original(tmp_path):
    store = _store(tmp_path)
    key = dict(case='case_2', t=96.0, action_id=1)

    def interrupted_operation():
        raise InterruptedError('scheduled wall-time checkpoint')

    with pytest.raises(InterruptedError, match='wall-time checkpoint'):
        store._attempt(key, interrupted_operation)
    original = _attempts(store, key)
    assert len(original) == 1 and original[0]['status'] == 'INTERRUPTED'

    result = store._attempt(key, _valid_payload)
    assert result == _valid_payload()
    records = _attempts(store, key)
    assert len(records) == 2
    assert [record['status'] for record in records].count('INTERRUPTED') == 1
    assert [record['status'] for record in records].count('COMPLETED') == 1
    assert original[0] in records


def test_unpublished_completed_attempt_requires_identical_recomputed_result(tmp_path):
    store = _store(tmp_path)
    key = dict(case='case_4', t=144.0, action_id=3)
    original = _valid_payload()
    assert store._attempt(key, lambda: original) == original
    first = _attempts(store, key)
    assert len(first) == 1 and first[0]['status'] == 'COMPLETED'
    # _attempt is the pre-publication portion of a job. A simulated crash
    # leaves its attempt but no PlanStore result; an exact rerun may proceed.
    assert store._attempt(key, lambda: _valid_payload()) == original
    assert len(_attempts(store, key)) == 2

    changed = _valid_payload()
    changed['result']['G'] = 0.5
    with pytest.raises(IdentityMismatch, match='differs from an unpublished completed attempt'):
        store._attempt(key, lambda: changed)
    attempts = _attempts(store, key)
    assert len(attempts) == 3
    assert [row['status'] for row in attempts].count('COMPLETED') == 2
    assert [row['status'] for row in attempts].count('ENGINEERING_EXCEPTION') == 1


def test_completed_flight_reader_never_launches_missing_job(tmp_path):
    store = _store(tmp_path)
    store.store = SimpleNamespace(read_result=lambda *args: None)
    with pytest.raises(IdentityMismatch, match='Completed V4R flight is missing'):
        store.read_verified_flight(dict(case_id='case_3'), 'policy',
                                   SimpleNamespace(identity='parent'), evidence=True)
    assert not (tmp_path / 'fixed' / 'attempts').exists()


def test_completed_flight_reader_checks_nested_identity(tmp_path):
    store = _store(tmp_path)
    row = dict(schema='v4r-full-flight/1',
               key=dict(case='other_case', method='policy', policy_hash='parent',
                        evidence=False, morph=False),
               outcome=_valid_payload())
    store.store = SimpleNamespace(read_result=lambda *args: row)
    with pytest.raises(IdentityMismatch, match='different nested identity'):
        store.read_verified_flight(dict(case_id='case_3'), 'policy',
                                   SimpleNamespace(identity='parent'))
    assert not (tmp_path / 'fixed' / 'attempts').exists()

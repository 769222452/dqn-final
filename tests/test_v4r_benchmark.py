"""Cheap durability and resource gates for the certified V4R load benchmark."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from target_rl.plan_identity import IdentityMismatch, file_sha256
from target_rl.v4r import benchmark as B
from target_rl.v4r import scheduler as S
from target_rl.v4r.resources import memory_preflight


OUTCOME = dict(G=0.25, t_end=1200.0, range_km=1200.0, V_end=1200.0,
               reason='END', hit=False, failure_category='COMPLETED_MISS')
MANIFEST = {'id': 'fixed-experiment-id'}
PARENT = SimpleNamespace(identity='fixed-parent-hash', manifest={'name': 'parent'})
TRIALS = [dict(kind='benchmark', snapshot={'t': 0}, action_id=0,
               stratum='early', trial_id=f'early_{i}') for i in range(3)]


def _fake_row(job):
    path = job.get('evidence_path')
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(kind='header', schema='test'))+'\n')
            stream.write(json.dumps(dict(kind='outcome', **OUTCOME))+'\n')
    return dict(kind='benchmark', trial_id=job['trial_id'], stratum=job['stratum'],
                action_id=job['action_id'], outcome=dict(OUTCOME), timeout_count=0,
                wall_s=0.5, peak_rss_kib=200*1024,
                evidence_sha256=file_sha256(path) if path else None,
                evidence_bytes=Path(path).stat().st_size if path else None)


def _dispatch_all(calls):
    def run(_out, _manifest, _cfg, _parent_manifest, _morph, jobs, _workers,
            *, stop, on_result, on_error, progress_every):
        calls.append([job['trial_id'] for job in jobs])
        for job in jobs:
            on_result(_fake_row(job))
    return run


def test_completed_load_is_immutable_and_reused(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    first, reused = B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                                 TRIALS, 1, None, None, None)
    assert not reused
    assert len(first['outcomes']) == 3
    complete = tmp_path/'loads'/'workers_01'/'complete.json'
    assert complete.is_file()
    second, reused = B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                                  TRIALS, 1, None, None, None,
                                  launch_allowed=False)
    assert reused and second == first and len(calls) == 1
    assert len(list((complete.parent/'attempts').iterdir())) == 1
    with pytest.raises(IdentityMismatch):
        B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                     TRIALS, 2, None, None, None)
    job = complete.parent/'attempts'/first['attempt_id']/'jobs'/'early_0.json'
    changed = json.loads(job.read_text(encoding='utf-8'))
    changed['result']['wall_s'] = 99.0
    job.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(IdentityMismatch, match='job evidence changed'):
        B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                     TRIALS, 1, None, None, None)


def test_incomplete_attempt_kept_but_never_pooled(tmp_path, monkeypatch):
    calls = []

    def interrupted(_out, _manifest, _cfg, _parent_manifest, _morph, jobs, _workers,
                    *, stop, on_result, on_error, progress_every):
        jobs = list(jobs)
        calls.append([job['trial_id'] for job in jobs])
        on_result(_fake_row(jobs[0]))
        raise InterruptedError('controlled interruption')

    monkeypatch.setattr(B, 'dispatch', interrupted)
    with pytest.raises(InterruptedError, match='controlled'):
        B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                     TRIALS, 1, None, None, None)
    folder = tmp_path/'loads'/'workers_01'
    assert not (folder/'complete.json').exists()
    old = next((folder/'attempts').iterdir())
    assert len(list((old/'jobs').glob('*.json'))) == 1
    assert (old/'failure.json').is_file()
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    complete, reused = B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                                    TRIALS, 1, None, None, None)
    assert not reused
    assert len(calls) == 2 and calls[0] == calls[1]
    assert complete['attempt_id'] != old.name
    assert len(list((folder/'attempts').iterdir())) == 2
    assert len(list((folder/'attempts'/complete['attempt_id']/'jobs').glob('*.json'))) == 3


def test_worker_exception_records_failed_trial_identity(tmp_path, monkeypatch):
    class FakePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, _job, item):
            future = Future()
            if item['trial_id'] == 'early_1':
                future.set_exception(ValueError('controlled worker failure'))
            else:
                future.set_result(_fake_row(item))
            return future

    monkeypatch.setattr(S, 'ProcessPoolExecutor', FakePool)
    monkeypatch.setattr(S, 'V4RStore', lambda *_args: None)
    monkeypatch.setattr(B, 'dispatch', S.dispatch)
    with pytest.raises(ValueError, match='controlled worker failure'):
        B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                     TRIALS[:2], 1, None, None, None)
    attempt = next((tmp_path/'loads'/'workers_01'/'attempts').iterdir())
    failed = json.loads((attempt/'failures'/'early_1.json').read_text(encoding='utf-8'))
    assert failed['trial_id'] == 'early_1'
    assert failed['snapshot_sha256']
    assert failed['type'] == 'ValueError'
    assert (attempt/'jobs'/'early_0.json').is_file()
    assert not (attempt.parent.parent/'complete.json').exists()
    calls = []
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    with pytest.raises(RuntimeError, match='previously failed with ValueError'):
        B._run_batch(tmp_path, 'workers_01', MANIFEST, {}, PARENT,
                     TRIALS[:2], 1, None, None, None)
    assert calls == []


def test_evidence_grade_probe_verifies_trace_on_write_and_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    complete, _ = B._run_batch(tmp_path, 'probe', MANIFEST, {}, PARENT,
                               TRIALS, 1, None, None, None, evidence=True)
    path = (tmp_path/'loads'/'probe'/'attempts'/complete['attempt_id']/'evidence'/
            'early_0.jsonl.gz')
    assert path.is_file()
    B._run_batch(tmp_path, 'probe', MANIFEST, {}, PARENT,
                 TRIALS, 1, None, None, None, evidence=True)
    assert len(calls) == 1
    path.write_bytes(b'changed')
    with pytest.raises(IdentityMismatch, match='trace missing or changed'):
        B._run_batch(tmp_path, 'probe', MANIFEST, {}, PARENT,
                     TRIALS, 1, None, None, None, evidence=True)


def test_ram_gate_prevents_unmeasured_or_oversized_concurrency():
    mb = 1024*1024
    assert memory_preflight(1, None, 700*mb)['safe']
    assert not memory_preflight(1, None, 0)['safe']
    assert not memory_preflight(1, None, 100*mb, 50*mb)['safe']
    assert not memory_preflight(8, None, 700*mb)['safe']
    assert memory_preflight(1, 200*mb, 700*mb, 50*mb)['safe']
    gate = memory_preflight(8, 200*mb, 700*mb, 50*mb)
    assert gate['status'] == 'INSUFFICIENT_MEMORY'
    assert gate['required_bytes'] > gate['available_bytes']


def test_auto_benchmark_stops_before_unsafe_level_and_runs_bounded_probe(
        tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    monkeypatch.setattr(B, 'limits', lambda _out, _budget: dict(
        effective_cpu_limit=8, memory_available_bytes=700*1024*1024,
        disk_free_bytes=10**9))
    monkeypatch.setattr(B, 'parent_resident_bytes', lambda: 50*1024*1024)
    monkeypatch.setattr(B, 'legacy_parent', lambda *_args: PARENT)
    monkeypatch.setattr(B, 'V4RStore', lambda *_args: SimpleNamespace(
        read_snapshot=lambda _case, t, _parent: {'attributes': {'morph': True}, 't': t}))
    monkeypatch.setattr(B, 'prefix_snapshots', lambda *_args, **_kwargs: dict(
        reached_times=[0.0, 576.0, 1152.0]))
    monkeypatch.setattr(B, 'action_manifest', lambda *_args: [
        SimpleNamespace(action_id=i) for i in range(31)])
    monkeypatch.setattr(B, 'expected_work', lambda _cfg: dict(maximum_alternative_suffixes=336000))
    result = B.run_benchmark(tmp_path, MANIFEST, {}, [{'case_id': 'test'}], cpu_budget=8)
    assert result['selected_workers'] == 1
    assert [row['workers'] for row in result['loads']] == [1]
    assert result['memory_gates'][-1]['workers'] == 8
    assert result['memory_gates'][-1]['status'] == 'INSUFFICIENT_MEMORY'
    assert [len(batch) for batch in calls] == [3, 4]
    probe = result['forecast']['evidence_grade_probe']
    assert probe['cases'] == 4 and probe['action_ids'] == [0, 29]


def test_completed_levels_reused_when_live_memory_falls(tmp_path, monkeypatch):
    calls = []
    memory = [3*1024**3]
    monkeypatch.setattr(B, 'dispatch', _dispatch_all(calls))
    monkeypatch.setattr(B, 'limits', lambda _out, _budget: dict(
        effective_cpu_limit=8, memory_available_bytes=memory[0], disk_free_bytes=10**9))
    monkeypatch.setattr(B, 'parent_resident_bytes', lambda: 50*1024*1024)
    monkeypatch.setattr(B, 'legacy_parent', lambda *_args: PARENT)
    monkeypatch.setattr(B, 'V4RStore', lambda *_args: SimpleNamespace(
        read_snapshot=lambda _case, t, _parent: {'attributes': {'morph': True}, 't': t}))
    monkeypatch.setattr(B, 'prefix_snapshots', lambda *_args, **_kwargs: dict(
        reached_times=[0.0, 576.0, 1152.0]))
    monkeypatch.setattr(B, 'action_manifest', lambda *_args: [
        SimpleNamespace(action_id=i) for i in range(31)])
    monkeypatch.setattr(B, 'expected_work', lambda _cfg: dict(maximum_alternative_suffixes=336000))
    first = B.run_benchmark(tmp_path, MANIFEST, {}, [{'case_id': 'test'}], cpu_budget=8)
    assert [row['workers'] for row in first['loads']] == [1, 8]
    assert [len(batch) for batch in calls] == [3, 24, 4]
    memory[0] = 700*1024*1024
    second = B.run_benchmark(tmp_path, MANIFEST, {}, [{'case_id': 'test'}], cpu_budget=8)
    assert [row['workers'] for row in second['loads']] == [1, 8]
    assert all(row['reused_complete_load'] for row in second['loads'])
    assert not second['loads'][1]['current_memory_safe']
    assert second['selected_workers'] == 1
    assert second['forecast']['evidence_grade_probe']['reused_complete_load']
    assert [len(batch) for batch in calls] == [3, 24, 4]


def test_evidence_grade_rss_limits_selected_workers_and_stage_resume(
        tmp_path, monkeypatch):
    calls = []

    def dispatch(_out, _manifest, _cfg, _parent_manifest, _morph, jobs, _workers,
                 *, stop, on_result, on_error, progress_every):
        batch = list(jobs)
        calls.append([job['trial_id'] for job in batch])
        for job in batch:
            row = _fake_row(job)
            if job.get('evidence_path'):
                row['peak_rss_kib'] = 400*1024
            on_result(row)

    monkeypatch.setattr(B, 'dispatch', dispatch)
    monkeypatch.setattr(B, 'limits', lambda _out, _budget: dict(
        effective_cpu_limit=8, memory_available_bytes=3*1024**3, disk_free_bytes=10**9))
    monkeypatch.setattr(B, 'parent_resident_bytes', lambda: 50*1024*1024)
    monkeypatch.setattr(B, 'legacy_parent', lambda *_args: PARENT)
    monkeypatch.setattr(B, 'V4RStore', lambda *_args: SimpleNamespace(
        read_snapshot=lambda _case, t, _parent: {'attributes': {'morph': True}, 't': t}))
    monkeypatch.setattr(B, 'prefix_snapshots', lambda *_args, **_kwargs: dict(
        reached_times=[0.0, 576.0, 1152.0]))
    monkeypatch.setattr(B, 'action_manifest', lambda *_args: [
        SimpleNamespace(action_id=i) for i in range(31)])
    monkeypatch.setattr(B, 'expected_work', lambda _cfg: dict(maximum_alternative_suffixes=336000))
    result = B.run_benchmark(tmp_path, MANIFEST, {}, [{'case_id': 'test'}], cpu_budget=8)
    assert [row['workers'] for row in result['loads']] == [1, 8]
    assert result['loads'][1]['memory_preflight']['safe']
    assert not result['loads'][1]['evidence_grade_memory_preflight']['safe']
    assert result['selected_workers'] == 1
    assert result['measured_worker_peak_bytes'] == 400*1024**2
    assert B.validate_completed_benchmark(tmp_path, MANIFEST, result) == dict(
        loads=2, load_jobs=27, evidence_grade_jobs=4)
    assert [len(batch) for batch in calls] == [3, 24, 4]
    probe = result['forecast']['evidence_grade_probe']
    trace = (tmp_path/'loads'/'evidence_grade_probe_workers_01'/'attempts'/
             probe['attempt_id']/'evidence'/'early_action_0.jsonl.gz')
    trace.write_bytes(b'corrupt')
    with pytest.raises(IdentityMismatch):
        B.validate_completed_benchmark(tmp_path, MANIFEST, result)

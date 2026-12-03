"""Cross-process budget and pre-launch memory protection regressions."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from target_rl.v4r import benchmark as B
from target_rl.v4r import flights as F
from target_rl.v4r import runner as R


ROOT = Path(__file__).resolve().parents[1]
CHILD = r'''
from pathlib import Path
import sys
import time
from target_rl.v4r.runner import Budget

budget = Budget(Path(sys.argv[1]), core_hours=0.001)
budget.begin(8, 'controlled-load')
if sys.argv[2] == 'graceful':
    while not budget.stop():
        time.sleep(.02)
    budget.add(time.monotonic()-budget.active_started, 8)
else:
    time.sleep(60)
'''


def _started_child(tmp_path, mode):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH', '')
    process = subprocess.Popen([sys.executable, '-c', CHILD, str(tmp_path), mode],
                               cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic()+15
    path = tmp_path/'budget_state.json'
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                if json.loads(path.read_text(encoding='utf-8')).get('active'):
                    return process
            except json.JSONDecodeError:
                pass
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise AssertionError('Budget child exited before active marker: '+stdout+stderr)
        time.sleep(.02)
    process.kill()
    process.communicate(timeout=5)
    raise AssertionError('Budget child never published its active marker')


def test_hard_kill_cannot_resume_with_undercounted_budget(tmp_path):
    process = _started_child(tmp_path, 'kill')
    process.kill()
    process.communicate(timeout=5)
    record = json.loads((tmp_path/'budget_state.json').read_text(encoding='utf-8'))
    assert record['active']['workers'] == 8
    with pytest.raises(RuntimeError, match='unsettled'):
        R.Budget(tmp_path, core_hours=0.001)


@pytest.mark.skipif(sys.platform == 'win32', reason='Windows SIGTERM hard-kills Python')
def test_sigterm_finishes_active_segment_and_new_process_can_resume(tmp_path):
    process = _started_child(tmp_path, 'graceful')
    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=15)
    assert process.returncode == 0, stdout+stderr
    record = json.loads((tmp_path/'budget_state.json').read_text(encoding='utf-8'))
    assert record['active'] is None
    assert record['core_seconds'] > 0
    resumed = R.Budget(tmp_path, core_hours=0.001)
    assert resumed.estimated_core_seconds == pytest.approx(record['core_seconds'])


def test_formal_ram_drop_starts_zero_jobs(tmp_path, monkeypatch):
    budget = R.Budget(tmp_path)
    budget.set_worker_memory_guard(400*1024**2, 8)
    monkeypatch.setattr(R, 'limits', lambda _out, _cpu: dict(
        effective_cpu_limit=8, memory_available_bytes=700*1024**2))
    monkeypatch.setattr(R, 'parent_resident_bytes', lambda: 50*1024**2)
    started = []
    monkeypatch.setattr(R, 'dispatch', lambda *_args, **_kwargs: started.append(True))
    with pytest.raises(InterruptedError, match='RAM preflight'):
        R._dispatch(tmp_path, {'id': 'test'}, {}, None, True,
                    [dict(kind='benchmark')], 8, budget)
    assert started == []
    state = json.loads((tmp_path/'budget_state.json').read_text(encoding='utf-8'))
    assert state['active'] is None


def test_benchmark_prefix_is_charged_when_stop_occurs_inside(tmp_path, monkeypatch):
    budget = R.Budget(tmp_path)
    checks = [False, True]

    def stop():
        return checks.pop(0) if checks else True

    def prefix(*_args, **_kwargs):
        if stop():
            raise InterruptedError('controlled prefix stop')
        raise AssertionError('Expected prefix interruption')

    monkeypatch.setattr(B, 'limits', lambda _out, _cpu: dict(
        effective_cpu_limit=1, memory_available_bytes=10**9))
    # Pair synthetic available RAM with synthetic RSS; this checks stop accounting.
    monkeypatch.setattr(B, 'parent_resident_bytes', lambda: 50*1024**2)
    monkeypatch.setattr(B, 'legacy_parent', lambda *_args: type('Parent', (), {
        'identity': 'parent', 'manifest': {'parent': True}})())
    monkeypatch.setattr(B, 'V4RStore', lambda *_args: object())
    monkeypatch.setattr(B, 'prefix_snapshots', prefix)
    with pytest.raises(InterruptedError, match='controlled prefix stop'):
        B.run_benchmark(tmp_path/'benchmark', {'id': 'test'}, {},
                        [{'case_id': 'case'}], cpu_budget=1, stop=stop,
                        on_load_start=lambda workers: budget.begin(workers, 'benchmark-prefix'),
                        on_load_end=lambda workers, wall: budget.add(wall, workers))
    state = json.loads((tmp_path/'budget_state.json').read_text(encoding='utf-8'))
    assert state['active'] is None
    assert state['core_seconds'] > 0


def test_prefix_checks_stop_before_creating_flight(tmp_path, monkeypatch):
    case = {'case_id': 'case'}
    parent = type('Parent', (), {'identity': 'parent'})()
    store = type('Store', (), {'store': type('Inner', (), {
        'read_result': lambda *_args: None})()})()
    monkeypatch.setattr(F, 'new_flight', lambda *_args: pytest.fail('flight should not start'))
    cfg = {'macro': {'duration_s': 48}, 'mission': {'duration_s': 1200}}
    with pytest.raises(InterruptedError, match='before certified flight'):
        F.prefix_snapshots(case, parent, cfg, [0], store, stop=lambda: True)


def test_initial_low_ram_rejects_before_benchmark_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(B, 'limits', lambda _out, _cpu: dict(
        effective_cpu_limit=1, memory_available_bytes=0))
    monkeypatch.setattr(B, 'legacy_parent', lambda *_args: type('Parent', (), {
        'identity': 'parent', 'manifest': {'parent': True}})())
    monkeypatch.setattr(B, 'V4RStore', lambda *_args: object())
    monkeypatch.setattr(B, 'prefix_snapshots',
                        lambda *_args, **_kwargs: pytest.fail('prefix should not start'))
    with pytest.raises(RuntimeError, match='initial RAM preflight'):
        B.run_benchmark(tmp_path/'benchmark', {'id': 'test'}, {},
                        [{'case_id': 'case'}], cpu_budget=1)

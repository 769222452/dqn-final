"""Process-boundary regression tests for the V4R engineering checkpoints.

The real engineering stage runs pytest, a controlled true-OCP takeover, and
certified flights.  These tests replace only those expensive operations with
small immutable evidence files; the checkpoint and resume code is real.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import gzip

import pytest

from target_rl.plan_identity import file_sha256
from target_rl.v4r import runner
from target_rl.v4r.store import _complete_gzip


ROOT = Path(__file__).resolve().parents[1]
STEPS = ('pytest', 'controlled_ocp', 'flight_fixed', 'flight_morph')

CHILD = r'''
import json
from pathlib import Path
import sys

from target_rl.v4r.runner import _engineering_step

out = Path(sys.argv[1])
interrupt_after = sys.argv[2]
manifest = {'id': 'frozen-engineering-identity'}
steps = ('pytest', 'controlled_ocp', 'flight_fixed', 'flight_morph')

class Budget:
    def stop(self):
        return False
    def checkpoint(self):
        pass

def verify(name, result):
    assert result['name'] == name
    evidence = out / result['evidence']
    assert json.loads(evidence.read_text(encoding='utf-8')) == {
        'identity': manifest['id'], 'step': name,
    }

for name in steps:
    def operation(name=name):
        evidence = out / 'raw' / (name + '.json')
        evidence.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation detects any accidental rerun of a completed unit.
        with evidence.open('x', encoding='utf-8') as stream:
            json.dump({'identity': manifest['id'], 'step': name}, stream)
        return {'name': name, 'evidence': str(evidence.relative_to(out))}

    def after_step(completed):
        if completed == interrupt_after:
            raise InterruptedError('injected after ' + completed)

    try:
        _engineering_step(out, manifest, name, Budget(), operation,
                          lambda value, name=name: verify(name, value), after_step)
    except InterruptedError as exc:
        if str(exc) != 'injected after ' + interrupt_after:
            raise
        sys.exit(19)
'''


def _child(out, interrupt_after):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run(
        [sys.executable, '-c', CHILD, str(out), interrupt_after],
        cwd=ROOT, env=env, capture_output=True, text=True,
        encoding='utf-8', errors='replace', timeout=45,
    )


@pytest.mark.parametrize('interrupt_after', STEPS[:3])
def test_engineering_resumes_after_completed_step_in_new_process(tmp_path, interrupt_after):
    """Each completed expensive stage survives interruption and a new process."""
    first = _child(tmp_path, interrupt_after)
    assert first.returncode == 19, first.stdout + first.stderr

    completed = STEPS[:STEPS.index(interrupt_after) + 1]
    checks = tmp_path / 'engineering' / 'checks'
    original = {name: (checks / (name + '.json')).read_bytes() for name in completed}
    assert sorted(path.stem for path in (tmp_path / 'raw').glob('*.json')) == sorted(completed)

    resumed = _child(tmp_path, '-')
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr

    for name in STEPS:
        check = json.loads((checks / (name + '.json')).read_text(encoding='utf-8'))
        assert check['identity'] == 'frozen-engineering-identity'
        assert check['name'] == name
        assert check['result']['name'] == name
        assert (tmp_path / check['result']['evidence']).is_file()
        attempts = list((tmp_path / 'engineering' / 'attempts' / name).glob('*.json'))
        assert len(attempts) == 1, (name, attempts)
        assert json.loads(attempts[0].read_text(encoding='utf-8'))['status'] == 'PASS'
    assert {name: (checks / (name + '.json')).read_bytes() for name in completed} == original
    assert sorted(path.stem for path in (tmp_path / 'raw').glob('*.json')) == sorted(STEPS)


def test_engineering_rejects_tampered_checkpoint_without_rerunning(tmp_path):
    first = _child(tmp_path, 'controlled_ocp')
    assert first.returncode == 19, first.stdout + first.stderr
    check = tmp_path / 'engineering' / 'checks' / 'pytest.json'
    row = json.loads(check.read_text(encoding='utf-8'))
    row['result']['name'] = 'altered'
    check.write_text(json.dumps(row), encoding='utf-8')

    resumed = _child(tmp_path, '-')
    assert resumed.returncode != 0
    assert 'Engineering checkpoint changed' in resumed.stderr
    assert sorted(path.stem for path in (tmp_path / 'raw').glob('*.json')) == [
        'controlled_ocp', 'pytest',
    ]


def test_pass_attempt_with_damaged_gzip_cannot_publish_check(tmp_path, monkeypatch):
    """A crash between PASS attempt and check must not bless damaged evidence."""
    evidence = tmp_path / 'flight.jsonl.gz'
    check = tmp_path / 'engineering' / 'checks' / 'flight_fixed.json'
    manifest = {'id': 'frozen-engineering-identity'}

    class Budget:
        def stop(self):
            return False

        def checkpoint(self):
            pass

    def operation():
        with gzip.open(evidence, 'wt', encoding='utf-8') as stream:
            stream.write(json.dumps({'kind': 'outcome', 'G': 0.0}) + '\n')
        return {'evidence': str(evidence), 'sha256': file_sha256(evidence)}

    def verify(result):
        path = Path(result['evidence'])
        _complete_gzip(path)
        assert file_sha256(path) == result['sha256']

    original = runner._write_once

    def crash_before_check(path, value):
        if Path(path) == check:
            raise InterruptedError('injected before stable check')
        return original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(runner, '_write_once', crash_before_check)
        with pytest.raises(InterruptedError, match='before stable check'):
            runner._engineering_step(tmp_path, manifest, 'flight_fixed', Budget(),
                                     operation, verify)
    attempts = list((tmp_path / 'engineering' / 'attempts' / 'flight_fixed').glob('*.json'))
    assert len(attempts) == 1
    assert json.loads(attempts[0].read_text(encoding='utf-8'))['status'] == 'PASS'
    assert not check.exists()

    evidence.write_bytes(b'not a gzip stream')
    with pytest.raises(OSError):
        runner._engineering_step(
            tmp_path, manifest, 'flight_fixed', Budget(),
            lambda: pytest.fail('completed operation was rerun'), verify,
        )
    assert not check.exists()
    assert len(list((tmp_path / 'engineering' / 'attempts' / 'flight_fixed').glob('*.json'))) == 1

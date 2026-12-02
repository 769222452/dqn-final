"""Process-level first publication of an immutable plan store."""

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from target_rl import plan_identity as P


_CHILD = r'''
import sys
import time
from pathlib import Path
from target_rl import plan_identity as P

folder, ready, release = map(Path, sys.argv[1:4])
mode = sys.argv[4]
version = int(sys.argv[5])
payload = dict(schema=P.SCHEMA, plans=list(range(16)), configuration=dict(version=version))
manifest = dict(payload, id=P.content_hash(payload))
if mode == 'first':
    original = P._write_once
    def interleave(path, value):
        if Path(path).name == 'identity.json':
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'.identity.json.abandoned.tmp').write_text('{partial', encoding='utf-8')
            ready.write_text('waiting', encoding='utf-8')
            until = time.monotonic()+20
            while not release.exists():
                if time.monotonic() >= until:
                    raise TimeoutError('parent did not release controlled interleaving')
                time.sleep(.02)
        return original(path, value)
    P._write_once = interleave
P.PlanStore(folder, manifest)
print(manifest['id'])
'''


def _environment():
    root = Path(__file__).resolve().parents[1]
    return root, dict(os.environ, PYTHONPATH=str(root/'src'))


@pytest.mark.parametrize('second_version', [1, 2])
def test_two_spawned_processes_first_store_initialization(tmp_path, second_version):
    root, env = _environment()
    folder, ready, release = (tmp_path/name for name in ('store', 'ready', 'release'))
    first = subprocess.Popen([sys.executable, '-c', _CHILD, str(folder), str(ready),
                              str(release), 'first', '1'], cwd=root, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    second = None
    try:
        deadline = time.monotonic()+20
        while not ready.exists():
            assert first.poll() is None, first.communicate(timeout=2)[1]
            if time.monotonic() >= deadline:
                raise TimeoutError('first worker never reached controlled publication point')
            time.sleep(.02)
        second = subprocess.Popen([sys.executable, '-c', _CHILD, str(folder), str(ready),
                                   str(release), 'second', str(second_version)],
                                  cwd=root, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        time.sleep(.2)
        assert second.poll() is None, 'second worker did not wait for init lock'
        release.write_text('continue', encoding='utf-8')
        first_out, first_error = first.communicate(timeout=30)
        second_out, second_error = second.communicate(timeout=30)
        assert first.returncode == 0, first_out+first_error
        if second_version == 1:
            assert second.returncode == 0, second_out+second_error
            assert first_out.strip() == second_out.strip()
        else:
            assert second.returncode != 0
            assert 'IdentityMismatch' in second_error
        assert P.verify_identity(P._load_document(folder/'identity.json')) == first_out.strip()
        assert (folder/'.identity.json.abandoned.tmp').exists()
    finally:
        release.write_text('continue', encoding='utf-8')
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.terminate()
                process.communicate(timeout=10)


def test_abandoned_identity_temp_can_resume_but_unknown_output_is_refused(tmp_path, monkeypatch):
    folder = tmp_path/'store'
    folder.mkdir()
    temporary = folder/'.identity.json.abandoned.tmp'
    temporary.write_text('{partial', encoding='utf-8')
    payload = dict(schema=P.SCHEMA, plans=list(range(16)), configuration=dict(version=1))
    manifest = dict(payload, id=P.content_hash(payload))
    original = P._write_once
    called = [False]
    def fail_once(path, value):
        if Path(path).name == 'identity.json' and not called[0]:
            called[0] = True
            raise RuntimeError('controlled interrupted publication')
        return original(path, value)
    monkeypatch.setattr(P, '_write_once', fail_once)
    with pytest.raises(RuntimeError, match='controlled interrupted'):
        P.PlanStore(folder, manifest)
    monkeypatch.setattr(P, '_write_once', original)
    P.PlanStore(folder, manifest)
    assert temporary.is_file()
    unknown = tmp_path/'unknown'
    unknown.mkdir()
    (unknown/'foreign-result.json').write_text('{}', encoding='utf-8')
    with pytest.raises(P.IdentityMismatch, match='Nonempty output'):
        P.PlanStore(unknown, manifest)

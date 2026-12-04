import json
from pathlib import Path
import sys
import threading
import time

import pytest

from experiments.conference_300s_retrain import common
from experiments.conference_300s_retrain.run_pipeline import Supervisor, exclusive_run, require_qualified


def test_failed_stage_stops_without_retry_and_retains_full_log(tmp_path):
    manager = Supervisor(tmp_path)
    command = [sys.executable, '-c', 'print("failure evidence"); raise RuntimeError("expected")']
    with pytest.raises(RuntimeError, match='failed'):
        manager.run('train', command)
    folder = tmp_path/'stages/train'
    state = json.loads((folder/'state.json').read_text())
    assert state['status'] == 'FAILED'
    assert 'failure evidence' in Path(state['log']).read_text()
    assert 'RuntimeError: expected' in Path(state['log']).read_text()
    logs = list(folder.glob('*.log'))
    with pytest.raises(RuntimeError, match='no automatic retry'):
        manager.run('train', command)
    assert list(folder.glob('*.log')) == logs


def test_os_lock_blocks_duplicate_then_releases(tmp_path):
    path = tmp_path/'lock'
    with exclusive_run(path):
        with pytest.raises(RuntimeError, match='Another pipeline'):
            with exclusive_run(path):
                pass
    with exclusive_run(path):
        pass


def test_changed_or_unqualified_model_cannot_enter_training(tmp_path):
    model = tmp_path/'controller.npz'
    model.write_bytes(b'model')
    common.write_json(tmp_path/'stage_result.json',
                      {'status':'COMPLETE','model_sha256':common.sha256(model)})
    report = tmp_path/'qualification/AB_metrics.json'
    common.write_json(report, {'qualification_passed':False})
    with pytest.raises(RuntimeError, match='failed qualification'):
        require_qualified(model)
    common.write_json(report, {'qualification_passed':True})
    require_qualified(model)
    model.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='changed bytes'):
        require_qualified(model)


def test_interrupted_child_is_resumable_not_failed(tmp_path):
    manager = Supervisor(tmp_path)
    errors = []
    def work():
        try:
            manager.run('interrupt', [sys.executable, '-c', 'import time; time.sleep(30)'])
        except RuntimeError as exc:
            errors.append(str(exc))
    worker = threading.Thread(target=work)
    worker.start()
    deadline = time.monotonic()+10
    while not manager.children and time.monotonic() < deadline:
        time.sleep(.01)
    assert manager.children
    manager.cancel()
    worker.join(10)
    assert not worker.is_alive() and errors
    state = json.loads((tmp_path/'stages/interrupt/state.json').read_text())
    assert state['status'] == 'INTERRUPTED'
    Supervisor(tmp_path).run('interrupt', [sys.executable, '-c', 'print("resume")'])
    assert json.loads((tmp_path/'stages/interrupt/state.json').read_text())['status'] == 'COMPLETE'

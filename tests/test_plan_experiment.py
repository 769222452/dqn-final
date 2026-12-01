"""Runner integration with exact-state storage and mocked, costly flights."""
from pathlib import Path

import pytest

from target_rl import plan_evidence as E
from target_rl import plan_experiment as R
from target_rl import plan_identity as I
from target_rl import plan_learning as L


class FakeFlight:
    def __init__(self, t=0., done=False, path=None):
        self.t, self.done, self.path, self.closed = float(t), done, path, False
        self.failed = False
        self.reason = 'END' if done else None
        self._evidence = None

    def features(self, extra=True):
        return [self.t/1200.]*19


@pytest.fixture
def runner(tmp_path, monkeypatch):
    payload = dict(schema=I.SCHEMA, plans=list(range(16)),
                   training_cases=[{'case_id': c} for c in range(32)],
                   acceptance_cases=[{'case_id': c+100} for c in range(32)])
    manifest = dict(payload, id=I.content_hash(payload))
    store = I.PlanStore(tmp_path/'store', manifest)
    monkeypatch.setattr(R, '_store', lambda: store)
    monkeypatch.setattr(R, 'out_dir', lambda: tmp_path)
    calls = {'create': [], 'restore': [], 'fly': [], 'choices': []}

    def attach(env, path=None, metadata=None):
        env.path, env.closed = Path(path) if path else None, False
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text('opened\n')
        return env

    def create(case, path=None, metadata=None):
        calls['create'].append(case)
        return attach(FakeFlight(), path, metadata)

    def restore(state, path=None, metadata=None):
        calls['restore'].append(state.copy())
        return attach(FakeFlight(state['t'], state.get('done', False)), path, metadata)

    def fly(env, plan, until=None):
        calls['fly'].append((env.t, plan, until))
        assert until is None or until >= env.t
        if not env.done:
            env.t = 1200. if until is None else float(until)
            env.done = env.t >= 1200.
            env.reason = 'END' if env.done else None
        return env

    def result(env, wall_s=None):
        return dict(G=1. if env.done else None, G_end=1. if env.done else None, hit=env.done,
                    feasible=True, failed=False, reason=env.reason, dD=1., dV=2., t_end=env.t,
                    wall_s=wall_s, evidence_path=str(env.path))

    def close(env):
        if env.path and not env.closed:
            with env.path.open('a') as f:
                f.write('closed\n')
            env.closed = True

    monkeypatch.setattr(E, 'create_flight', create)
    monkeypatch.setattr(E, 'restore_flight', restore)
    monkeypatch.setattr(E, 'attach_evidence', attach)
    monkeypatch.setattr(E, 'fly_plan', fly)
    monkeypatch.setattr(E, 'snapshot_flight', lambda env: dict(t=env.t, done=env.done))
    monkeypatch.setattr(E, 'flight_result', result)
    monkeypatch.setattr(E, 'close_evidence', close)
    monkeypatch.setattr(E, 'record_plan_choice', lambda env, k, *a, **kw: calls['choices'].append((env.t, k)))
    return store, calls, tmp_path


def state(store, case=0, t=300., **updates):
    checkpoint = {'t': float(t), 'done': False}
    path = store.folder.parent/f'prefix_c{case}_t{int(t)}.gz'
    path.write_text('closed\n')
    meta = dict(checkpoint=checkpoint, features=[t/1200.]*19, reachable=True,
                prefix_evidence=[dict(path=str(path), sha256=I.file_sha256(path))])
    meta.update(updates)
    store.register_state(case, t, I.snapshot_hash(meta['checkpoint']), **meta)


def test_partial_label_run_only_flies_the_requested_missing_plan_and_commits_before_return(runner):
    store, calls, _ = runner
    state(store)
    store.write_plan(0, 300., 0, {'G_end': -.1})
    got = R._label_job((0, 300., 1))
    assert got['plan'] == 1
    assert calls['fly'] == [(300., 1, None)]
    assert store.missing_plans(0, 300.) == list(range(2, 16))
    row = store.read_plan(0, 300., 1)['row']
    assert row['G_end'] == 1. and store.read_plan(0, 300., 1)['status'] == 'completed'
    path = Path(row['evidence_path'])
    assert path.read_text().endswith('closed\n')
    assert row['evidence_sha256'] == I.file_sha256(path)
    assert R._label_job((0, 300., 1))['reused']
    assert len(calls['fly']) == 1


def test_label_checks_exact_checkpoint_before_starting_a_flight(runner):
    store, calls, _ = runner
    cp = {'t': 300., 'done': False}
    store.register_state(0, 300., I.snapshot_hash({'different': 'state'}), checkpoint=cp,
                         reachable=True, features=[0.]*19, prefix_evidence='prefix')
    with pytest.raises(ValueError, match='Snapshot changed'):
        R._label_job((0, 300., 2))
    assert calls['fly'] == [] and calls['restore'] == []


def test_prefix_resume_uses_latest_full_checkpoint_and_preserves_previous_states(runner):
    store, calls, _ = runner
    state(store, t=0.)
    state(store, t=300.)
    before = store.read_state(0, 300.)
    result = R._prefix_job(0)
    assert calls['create'] == []
    assert calls['restore'][0]['t'] == 300.
    assert [t for t, _, _ in calls['fly']] == [300., 600., 900.]
    assert store.read_state(0, 300.) == before
    assert [s['t'] for s in store.states()] == [0., 300., 600., 900.]
    assert result['G'] == 1. and result['t_end'] == 1200.
    again = R._prefix_job(0)
    assert again == result and len(calls['restore']) == 1


def test_prefix_only_publishes_checkpoint_and_outcome_after_closing_the_evidence(runner, monkeypatch):
    store, calls, _ = runner
    original_state = store.register_state
    original_result = store.write_result

    def register(*args, **kwargs):
        for item in kwargs['prefix_evidence']:
            assert Path(item['path']).read_text().endswith('closed\n')
            assert item['sha256'] == I.file_sha256(item['path'])
        return original_state(*args, **kwargs)

    def publish(namespace, key, result, *args, **kwargs):
        for item in result['prefix_segments']:
            assert Path(item['path']).read_text().endswith('closed\n')
            assert item['sha256'] == I.file_sha256(item['path'])
        return original_result(namespace, key, result, *args, **kwargs)

    monkeypatch.setattr(store, 'register_state', register)
    monkeypatch.setattr(store, 'write_result', publish)
    R._prefix_job(0)
    assert len(store.states()) == 4


def test_prefix_resume_refuses_corrupt_saved_trace_before_restarting(runner):
    store, calls, _ = runner
    state(store, t=300.)
    row = store.read_state(0, 300.)
    Path(row['prefix_evidence'][0]['path']).write_text('corrupted')
    with pytest.raises(ValueError, match='Prefix evidence'):
        R._prefix_job(0)
    assert calls['restore'] == [] and calls['fly'] == []


def test_interrupted_unreachable_prefix_records_all_sixteen_outcomes_on_resume(runner):
    store, calls, _ = runner
    state(store, t=0.)
    state(store, t=300., checkpoint={'t': 180., 'done': True}, reachable=False, features=None)
    # An interruption happened partway through writing the explicit statuses.
    for k in range(6):
        store.write_plan(0, 300., k, {'reason': 'BASELINE_STATE_UNREACHABLE'}, status='unreachable')
    R._prefix_job(0)
    for t in (300., 600., 900.):
        status = store.state_status(0, t)
        assert status['accounted_complete'] and not status['labels_complete']
        assert status['status_counts']['unreachable'] == 16
        assert all('G_end' not in store.read_plan(0, t, k)['row'] for k in range(16))
    assert calls['restore'][0] == {'t': 180., 'done': True}


def test_deployment_uses_current_states_at_all_four_times_and_full_selector_identity(runner, monkeypatch):
    store, calls, _ = runner
    selector = {'kind': 'test', 'coef': [1., 2.], 'mu': [0., 0.]}
    monkeypatch.setattr(L, 'load_selector', lambda *a: selector)
    monkeypatch.setattr(L, 'select', lambda sel, f, t: int(t//300)+2)
    got = R._deploy_job(('ridge_G_s0', 'selector.json', 0))
    assert got['G'] == 1. and got['hit']
    assert calls['create'] == [{'case_id': 100}]
    assert calls['choices'] == [(0., 2), (300., 3), (600., 4), (900., 5)]
    result = store.read_result('deployment', {'policy': 'ridge_G_s0', 'case': 0}, I.content_hash(selector))
    assert result['evidence_sha256'] == I.file_sha256(result['evidence_path'])
    assert R._deploy_job(('ridge_G_s0', 'selector.json', 0))['reused']
    assert len(calls['create']) == 1
    selector['coef'][0] = 3.
    with pytest.raises(I.IdentityMismatch, match='identity mismatch'):
        R._deploy_job(('ridge_G_s0', 'selector.json', 0))
    assert len(calls['create']) == 1


def test_unexpected_flight_exception_keeps_original_error_and_does_not_invent_reward(runner, monkeypatch):
    store, calls, _ = runner
    state(store)

    def fail(*args, **kwargs):
        raise FloatingPointError('non-finite dynamics sentinel')

    monkeypatch.setattr(E, 'fly_plan', fail)
    with pytest.raises(FloatingPointError, match='sentinel'):
        R._label_job((0, 300., 3))
    record = store.read_plan(0, 300., 3)
    assert record['status'] == 'numerical_failure'
    assert 'non-finite dynamics sentinel' in record['row']['traceback']
    assert 'G_end' not in record['row']
    assert record['row']['terminal_evidence']['G_end'] is None


def test_artifact_publication_error_is_not_saved_as_a_numerical_flight_failure(runner, monkeypatch):
    store, calls, _ = runner
    state(store)
    attempts = []

    def disk_error(case, t, plan, row, status='completed'):
        attempts.append(status)
        raise OSError('disk-full sentinel')

    monkeypatch.setattr(store, 'write_plan', disk_error)
    with pytest.raises(OSError, match='disk-full'):
        R._label_job((0, 300., 2))
    assert attempts == ['completed']
    assert store.read_plan(0, 300., 2) is None

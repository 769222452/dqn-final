"""The independent transition restart control must preserve full 3 s evidence."""
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = (Path(__file__).resolve().parents[1] / 'experiments/v4r/'
          'transition_replay_20261211/control.py')
SPEC = importlib.util.spec_from_file_location('v4r_transition_replay_control', SCRIPT)
CONTROL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTROL)


def _decision(t):
    return dict(kind='decision', before=dict(t=float(t), x=[float(t)],
                            chain_state=dict(t=float(t))),
                t_end=float(t + 3), x_end=[float(t + 3)],
                status_reason=None,
                execution=dict(chosen_action=7, pool_key='same',
                               truth_rollout=dict(samples=[float(t + 3)]),
                               reward=0.2, done=False))


def test_transition_at_87_is_natural_partial_morph():
    current = CONTROL._transition(CONTROL.EXPECTED_TRANSITION, 87.0)
    assert current['active'] is True
    assert current['fraction'] == 3.0 / 8.0
    assert CONTROL._transition(CONTROL.EXPECTED_TRANSITION, 93.0)['active'] is False
    assert CONTROL._transition(dict(source=2005, target=2005,
                                    started=84.0, duration=8.0), 87.0)['active'] is False


def test_mid_cycle_capture_and_resume_use_original_decision_boundaries(monkeypatch):
    """Exercise the real outer loop with an instrumented inner clock."""
    from target_rl import chain

    class Clock:
        step = chain.ChainFlight.step
        def __init__(self):
            self._evidence = SimpleNamespace(write=self.records_append)
            self.t, self.last_pred_t, self.done = 84., 48., False
            self.records, self.predictions, self.info = [], [], {}
            self.w = dict(decision=12., cl_clip=[0, 1], cl_levels=[.125], w_levels=[.5])
            self.cl_t, self.morph, self.npred = .25, True, 0
            self.chain_state = dict(transition=deepcopy(CONTROL.EXPECTED_TRANSITION))

        def k_rho(self):
            return 1.

        def records_append(self, row):
            self.records.append(row)

        def _chain_step(self, level):
            self.t += 3.
            self.done = self.t == 108.
            self._evidence.write(dict(kind='decision', t_end=self.t, level=level, cl=self.cl_t))

        def _predict(self):
            self.npred += 1
            self.predictions.append(self.t)
            self.last_pred_t = self.t

    monkeypatch.setattr(chain.F, 'decode', lambda *args: (0, 0))
    monkeypatch.setattr(CONTROL.config, 'load', lambda: dict(guidance=dict(predict_every_s=48.)))
    monkeypatch.setattr(CONTROL, 'snapshot_flight', lambda env, **kw: deepcopy(env))
    actions = []
    ctrl = SimpleNamespace(u=np.ones(6), cycles=2, next_cycle=96., inference_wall_s=0.,
                           action=lambda env: actions.append(env.t) or 7)
    env = Clock()
    snap = CONTROL._run_observed_parent(env, ctrl)
    assert actions == [84., 96.]
    assert snap['hold'] == dict(start_s=84., end_s=96., action=7)
    restored = snap['flight']
    assert restored.t == 87.
    restored._evidence = SimpleNamespace(write=restored.records_append)
    with pytest.raises(ValueError, match='interrupted decision'):
        CONTROL._finish_held_decision(restored, dict(snap['hold'], end_s=99.))
    CONTROL._finish_held_decision(restored, snap['hold'])
    assert restored.t == 96. and restored.predictions == [96.]
    assert restored.records == env.records[:4]
    restored.step(ctrl.action(restored))
    assert restored.records == env.records
    assert restored.predictions == env.predictions
    assert actions == [84., 96., 96.]


def test_controller_memory_restores_plan_without_aliasing(monkeypatch):
    class DummyController:
        def __init__(self, env, policy):
            self.u = None
            self.next_cycle = 0.0
            self.cycles = 0
            self.inference_wall_s = 0.0

    monkeypatch.setattr(CONTROL, 'PolicyController', DummyController)
    original = DummyController(None, None)
    original.u = np.array([0.1] * 6)
    original.next_cycle = 96.0
    original.cycles = 2
    original.inference_wall_s = 0.012
    state = CONTROL._controller_memory(original)
    restored = CONTROL._restore_controller(None, None, state)
    assert restored.u.tolist() == original.u.tolist()
    assert restored.next_cycle == 96.0 and restored.cycles == 2
    restored.u[0] = 0.9
    assert original.u[0] == 0.1
    with pytest.raises(ValueError, match='inside a running'):
        CONTROL._restore_controller(None, None, {**state, 'next_cycle': 87.0})


def test_full_suffix_decisions_and_truth_are_compared():
    parent = [_decision(float(t)) for t in range(0, 96, 3)]
    baseline = deepcopy([row for row in parent if row['before']['t'] >= 87.0])
    good = CONTROL.compare_decisions(parent, baseline, 87.0, 96.0, 96.0)
    assert good['errors'] == []
    assert good['compared_suffix_decisions'] == 3
    baseline[1]['execution']['truth_rollout']['samples'][0] += 0.001
    bad = CONTROL.compare_decisions(parent, baseline, 87.0, 96.0, 96.0)
    assert bad['first_difference']['time_s'] == 90.0
    assert 'execution.truth_rollout' in bad['first_difference']['fields']


def test_missing_or_discontinuous_suffix_is_invalid():
    parent = [_decision(float(t)) for t in range(0, 96, 3)]
    missing = deepcopy([row for row in parent if row['before']['t'] >= 87.0])
    missing.pop(1)
    result = CONTROL.compare_decisions(parent, missing, 87.0, 96.0, 96.0)
    assert any('Decision-count mismatch' in err for err in result['errors'])
    assert any('timeline gap' in err for err in result['errors'])
    duplicate = deepcopy([row for row in parent if row['before']['t'] >= 87.0])
    duplicate[1]['before']['t'] = 87.0
    result = CONTROL.compare_decisions(parent, duplicate, 87.0, 96.0, 96.0)
    assert any('duplicate decision time' in err for err in result['errors'])


@pytest.mark.parametrize("field", ["execution", "x_end", "before", "status_reason",
                                   "execution.chosen_action", "execution.truth_rollout",
                                   "execution.reward", "execution.pool_key", "execution.done"])
def test_missing_fields_on_both_sides_are_not_equal(field):
    parent = [_decision(0)]
    if "." in field:
        parent[0]["execution"].pop(field.split(".")[1])
    else:
        parent[0].pop(field)
    assert CONTROL.compare_decisions(parent, deepcopy(parent), 0, 3, 3)["errors"]


def test_equal_but_impossible_time_jump():
    parent = [_decision(t) for t in range(0, 90, 3)]
    parent[-1]["t_end"] = 1200
    report = CONTROL.compare_decisions(parent, deepcopy(parent[-1:]), 87, 1200, 1200)
    assert any("3 s" in error for error in report["errors"])


def test_immutable_control_record(tmp_path):
    path = tmp_path / 'result.json'
    assert CONTROL._write_once(path, dict(status='VALID')) is True
    assert CONTROL._write_once(path, dict(status='VALID')) is False
    with pytest.raises(FileExistsError, match='Existing result differs'):
        CONTROL._write_once(path, dict(status='INVALID'))


def test_evidence_rejects_noncertified_header_and_trailing_records(tmp_path):
    path = tmp_path / 'evidence.jsonl.gz'
    rows = [dict(kind='header', schema='wrong'), _decision(0.0),
            dict(kind='outcome', t_end=3.0)]
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='certified header'):
        CONTROL._evidence(path)
    rows[0]['schema'] = 'plan-flight-evidence/1'
    rows.append(_decision(3.0))
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='decision after outcome'):
        CONTROL._evidence(path)


@pytest.mark.parametrize('changed_action', [False, True])
def test_raw_certified_audit_detects_execution_difference(tmp_path, monkeypatch,
                                                          changed_action):
    flight = dict(attributes=dict(t=87.0),
                  chain_state=dict(transition=deepcopy(CONTROL.EXPECTED_TRANSITION)))
    transition = CONTROL._transition(CONTROL.EXPECTED_TRANSITION, 87.0)
    terminal = dict(G=1.0, hit=True, reason='END', t_end=1200.0,
                    feasible=True, range_km=10.0, V_end=1000.0,
                    h_end=30000.0, dD_km=0.0, dV_mps=0.0,
                    failure_category='COMPLETED_HIT', physical_violation=False,
                    total_failure=False, n_switches=1, channels={},
                    min_margin=0.1, evidence_stats={}, exception=None)
    prior = dict(status='ACTIVE_TRANSITION_CAPTURED',
                 snapshot_hash='snapshot-sha',
                 capture=dict(flight=flight, transition=transition),
                 parent=deepcopy(terminal))
    restored = dict(result=deepcopy(terminal))
    manifest = dict(id='control-id',
                    parent_policy=dict(content_sha256='policy-sha'))
    monkeypatch.setattr(CONTROL, '_open', lambda out: (tmp_path, manifest, None))
    monkeypatch.setattr(CONTROL, '_check_parent', lambda *args: prior)
    monkeypatch.setattr(CONTROL, '_check_baseline', lambda *args: restored)
    for name in ('manifest.json', 'parent.json', 'baseline.json'):
        (tmp_path / name).write_text('{}', encoding='utf-8')
    parent_rows = [_decision(float(t)) for t in range(0, 1200, 3)]
    parent_rows[-1]['status_reason'] = 'END'
    parent_rows[-1]['execution']['done'] = True
    baseline_rows = deepcopy(parent_rows[29:])
    if changed_action:
        baseline_rows[1]['execution']['chosen_action'] = 8
    parent_header = dict(kind='header', schema='plan-flight-evidence/1',
                         initial_state=dict(attributes=dict(t=0.0)),
                         metadata=dict(experiment_id='control-id',
                         case_id=CONTROL.CASE_ID, policy_sha256='policy-sha',
                         branch='parent', control='natural-transition-restart'))
    baseline_header = dict(kind='header', schema='plan-flight-evidence/1',
                           metadata=dict(experiment_id='control-id',
                           case_id=CONTROL.CASE_ID, parent_policy_sha256='policy-sha',
                           snapshot_hash='snapshot-sha', branch='baseline',
                           control='natural-transition-restart'),
                           initial_state=dict(**flight, evidence_stats={}, exception=None))
    for name, header, rows in (
            ('parent_steps.jsonl.gz', parent_header, parent_rows),
            ('baseline_steps.jsonl.gz', baseline_header, baseline_rows)):
        row = prior['parent'] if name.startswith('parent') else restored['result']
        row['evidence_stats'] = dict(attempted_steps=len(rows), committed_steps=len(rows))
        outcome = dict(kind='outcome', **row)
        with gzip.open(tmp_path / name, 'wt', encoding='utf-8') as stream:
            for item in (header, *rows, outcome):
                stream.write(json.dumps(item) + '\n')
    result = CONTROL.audit(tmp_path)
    assert result['compared_suffix_decisions'] == 371
    assert result['status'] == ('INVALID' if changed_action else 'VALID')
    if changed_action:
        assert result['first_difference']['time_s'] == 90.0
        assert 'execution.chosen_action' in result['first_difference']['fields']

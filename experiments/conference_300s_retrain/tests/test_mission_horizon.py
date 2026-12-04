"""Mission horizon reaches physics, labels, features, branches and completion gates."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.conference_300s_retrain import common, surrogate_stage as S
from certified_flight.mission import Mission
from certified_flight.surrogate import Features
from certified_flight.lookahead import LookaheadGuard
from certified_flight import lookahead
from rollout_improvement import training as T, rollouts as R

def test_new_mission_changes_only_name_duration_and_objective():
    old = Mission(common.ROOT)
    new = Mission(common.ROOT, common.MISSION)
    expected = deepcopy(old.data)
    expected.update(name='CONFERENCE_300S_MAXIMUM_RANGE', duration_s=300.)
    expected['objective']['primary'] = 'max_horizontal_range_at_fixed_300s'
    assert new.data == expected
    assert new.n_decisions == 100 and new.n_steps == 600
    x = [30000., 2000., 0., 700000.]
    assert new.outcome(300., x) == 'SUCCESS'
    assert old.outcome(300., x) == 'INCOMPLETE'
    assert new.outcome(1200., x) == 'NUMERICAL_FAILURE'

def test_full_state_schedule_covers_25_decisions_without_post_terminal_labels():
    times = [T.state_times(i,25,48.,300.) for i in range(4)]
    assert list(map(len,times)) == [7,6,6,6]
    assert sorted(t for group in times for t in group) == list(range(0,300,12))
    assert T.state_times(3,25,48.)[-1] == 1188.
    assert T.state_cost(288.,300.) == 104.
    schedule = {t:5 for t in range(0,300,12)}
    assert all(max(row[2]) == 288 for row in R.block_alternatives(288,0,schedule,[2],300.))

def test_surrogate_remaining_time_and_real_ocp_horizon():
    teacher = S.Teacher2091()
    features = Features(teacher.db, teacher.mission)
    c = dict(t=297., x=[40000.,2400.,0.,700000.], alpha_prev=.05,
             CL_des=.025, CD_des=None, source=0, target=0, fraction=1.,rate=0.)
    assert features.physical(c)[-1] == 3.
    assert features.vector(c)[4] == .01
    assert sum(teacher.ocp.grid(teacher.mission.data['duration_s']-c['t'])) == 3.

def test_last_step_guard_does_not_forecast_beyond_300(monkeypatch):
    guard = object.__new__(LookaheadGuard)
    guard.horizon, guard.options = 30., {}
    guard.plant = SimpleNamespace(mission=SimpleNamespace(data={'duration_s':300.}))
    monkeypatch.setattr(lookahead,'audit_controls',lambda *a:{'valid':True})
    result = guard.forecast({'t':297.}, np.zeros(6), 'equal_lift', 1e9)
    assert result['accepted_witness'] and result['horizon_s'] == 0.

def test_resume_rejects_old_horizon(tmp_path):
    T.save_json(tmp_path/'state.json', {'iteration':0,'converged':{'iteration':0,'reason':'old'}})
    with pytest.raises(ValueError, match='different mission'):
        T.train(tmp_path, mission_s=300.)

def test_direct_context_selector_rejects_post_terminal_states():
    with pytest.raises(ValueError,match='outside'):
        S.select_contexts([{'pre_context':{'t':300.}}], S.SPEC)

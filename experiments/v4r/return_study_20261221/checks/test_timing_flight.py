"""Exercise the timing protocol with synthetic proposals and receipts only."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.contract import CFG, NET
from timing_study import flight


def test_registered_windows_and_arms():
    assert tuple(flight.STARTS) == (192, 384, 576)
    assert tuple(flight.WINDOW) == (192, 204, 216, 228, 384, 396, 408, 420,
                                    576, 588, 600, 612)
    assert tuple(flight.ARMS) == ((0, 0), (-1, 12), (1, 12), (-1, 48), (1, 48))


@pytest.mark.parametrize("start", [192, 384, 576])
@pytest.mark.parametrize("direction,length,expected", [
    (0, 0, [2, 2, 3, 1, 2, 2]),
    (-1, 12, [2, 1, 3, 1, 2, 2]),
    (1, 12, [2, 3, 3, 1, 2, 2]),
    (-1, 48, [2, 1, 2, 0, 1, 2]),
    (1, 48, [2, 3, 4, 2, 3, 2]),
])
def test_offset_follows_each_new_proposal(start, direction, length, expected):
    sent = []
    env = SimpleNamespace(step=sent.append)
    actor = SimpleNamespace(decision_log=[])
    deltas = CFG["actions"]["cl_levels"]
    for morph, base in enumerate([2, 2, 3, 1, 2, 2]):
        now = start - 12 + 12 * morph
        levels = [base] + [k for k in range(5) if k != base]
        actions = [6 * k + morph for k in levels]
        req = dict(action=actions[0], delta_cl=deltas[base],
                   requested_w=CFG["actions"]["morph_levels"][morph])
        actor.decision_log.append(req)
        slot = flight.choose(levels, now, start, direction, length)
        flight.take(env, actor, dict(actions=actions, levels=levels), slot)
        assert req["base_action"] == 6 * base + morph
        assert req["base_delta_cl"] == deltas[base]
        assert req["delta_cl"] == deltas[expected[morph]]
        assert req["requested_w"] == CFG["actions"]["morph_levels"][morph]
        assert req["action"] == sent[-1]
    assert sent == [6 * level + morph for morph, level in enumerate(expected)]


@pytest.mark.parametrize("direction,boundary", [(-1, 0), (1, 4)])
def test_saturation_keeps_original_slot_then_correction_resumes(direction, boundary):
    levels = [boundary] + [k for k in range(5) if k != boundary]
    assert flight.choose(levels, 192, 192, direction, 48) == 0
    levels = [2, 0, 1, 3, 4]
    assert levels[flight.choose(levels, 204, 192, direction, 48)] == 2 + direction


@pytest.mark.parametrize("start,direction,length", [
    (None, 1, 12), (204, 1, 12), (192, 2, 12), (192, 0, 48), (384, -1, 24),
])
def test_invalid_arm_rejected_even_outside_window(start, direction, length):
    with pytest.raises(ValueError):
        flight.choose([2, 0, 1, 3, 4], 576, start, direction, length)


def test_incomplete_levels_rejected():
    with pytest.raises(ValueError):
        flight.choose([2, 0, 1, 2, 4], 192, 192, 1, 12)


def test_transaction_checks_transition_even_on_refusal():
    tr = SimpleNamespace(duration=8.)
    record = dict(before=dict(t=0, chain_state=dict(transition=tr)),
                  execution=None, pools=[], oracle_events=[])
    sink = flight.Decisions([])
    sink.write(record)
    assert sink.events[0]["mach"] is None
    tr.duration = None
    with pytest.raises(ValueError):
        sink.write(record)


CASE = dict(split="fit", case_id="synthetic_M")
POLICY = dict(sha256="synthetic")


@pytest.fixture
def parent(monkeypatch):
    # The upstream validator needs a live solver. Isolate only that dependency.
    monkeypatch.setattr(flight.actors, "validate_record", Mock())
    ticks = range(0, 240, 12)
    stats = dict(committed_steps=80, minimum_margins=dict(mach_lower=.01),
                 quantity_extrema=dict(Mach=[3.51, 4.]))
    row = dict(controller=dict(continuation="timing"), failure_category="MISS",
               G=-1., hit=False, dD_km=6., dV_mps=0., t_end=240., min_margin=.01,
               n_switches=0, reason=None, violated_constraints=[], evidence_stats=stats)
    mach = dict(nominal_dense=.02, nominal_actual=.03, nominal=.02, truth=.01)
    trans = [dict(t=t, CL_raw=.03, channel="test", checked=[[2]], mach=mach.copy())
             for t in range(0, 240, 3)]
    ex = [dict(t=t, certified_cl=.03, channel="test", cl_target=.03)
          for t in range(0, 240, 3)]
    obs = dict(levels=[2, 0, 1, 3, 4], actions=[14, 2, 8, 20, 26],
               diagnostics=[dict(cl_target=.03 + .0025*(k-2), first_index=k)
                            for k in [2, 0, 1, 3, 4]])
    windows = [dict(t=t, obs=deepcopy(obs), selected=0) for t in (192, 204, 216, 228)]
    requests = [dict(t=t, action=14, delta_cl=0., requested_w=.4) for t in ticks]
    for q in requests[16:]:
        q.update(base_action=14, base_delta_cl=0.)
    snapshot = dict(base=14, state=dict(chain_state=dict(transition=dict(duration=8.))))
    return dict(row=row, steps=list(range(80)), plans=[], transactions=trans, execution=ex,
                windows=windows, requests=requests, margins=[dict(t=t) for t in ticks],
                snapshots={"192": snapshot})


def test_parent_and_original_replay(parent):
    summary = flight.validate(parent, CASE, POLICY)
    flight.actors.validate_record.assert_called_once_with(parent, CASE, NET, POLICY["sha256"], True)
    assert summary["n_committed"] == 80
    replay = dict(deepcopy(parent), snapshots={})
    assert flight.validate(replay, CASE, POLICY, parent=parent, t=192) == summary
    replay["row"]["G"] += .1
    with pytest.raises(ValueError, match="baseline"):
        flight.validate(replay, CASE, POLICY, parent=parent, t=192)


def test_no_cold_intervention_even_if_no_window_was_reached(parent):
    parent.update(requests=parent["requests"][:16], windows=[], snapshots={},
                  margins=parent["margins"][:16])
    for key in ("transactions", "execution", "steps"):
        del parent[key][64:]
    parent["row"]["evidence_stats"]["committed_steps"] = 64
    parent["row"]["t_end"] = 192.
    assert flight.validate(parent, CASE, POLICY)["n_committed"] == 64
    with pytest.raises(ValueError):
        flight.validate(parent, CASE, POLICY, t=192, direction=1, length=12)


@pytest.mark.parametrize("t,direction,length", [
    (None, 0, 0), (192., 1, 12), (384, 1, 12), (192, True, 12), (192, -1, 48.),
    (192, 2, 48), (192, 0, 12), (192, 1, 0),
])
def test_branch_requires_reached_checkpoint_and_registered_arm(parent, t, direction, length):
    with pytest.raises(ValueError):
        flight.validate_arm(parent, t, direction, length)


@pytest.mark.parametrize("length,count", [(12, 1), (48, 4)])
def test_validate_requires_exact_number_of_corrected_requests(parent, length, count):
    branch = dict(deepcopy(parent), snapshots={})
    for w in branch["windows"][:count]:
        w["selected"] = 3
        t = w["t"]
        branch["requests"][t // 12].update(action=20, delta_cl=.0025)
        branch["execution"][t // 3]["cl_target"] = w["obs"]["diagnostics"][3]["cl_target"]
        branch["transactions"][t // 3]["checked"] = [[3]]
    args = dict(parent=parent, t=192, direction=1)
    flight.validate(branch, CASE, POLICY, **args, length=length)
    with pytest.raises(ValueError):
        flight.validate(branch, CASE, POLICY, **args, length=48 if length == 12 else 12)
    branch["windows"][0]["obs"]["features"] = ["changed"]
    with pytest.raises(ValueError, match="decision state"):
        flight.validate(branch, CASE, POLICY, **args, length=length)


@pytest.mark.parametrize("damage", [
    lambda r: r["row"]["controller"].update(continuation="base"),
    lambda r: r["row"].update(failure_category="NUMERICAL_FAILURE"),
    lambda r: r["snapshots"]["192"]["state"]["chain_state"]["transition"].update(duration=None),
    lambda r: r["windows"].pop(),
    lambda r: r["windows"][0].update(selected=False),
    lambda r: r["requests"][0].update(base_action=14),
    lambda r: r["requests"][16].update(base_delta_cl=.005),
    lambda r: r["requests"][16].update(action=15),
    lambda r: r["execution"][64].update(cl_target=.04),
    lambda r: r["transactions"][64].update(checked=[[1]]),
], ids=["role", "failure", "transition", "missing_tick", "slot_type", "off_window",
        "base_delta", "morph", "command", "preference"])
def test_reject_invalid_timing_evidence(parent, damage):
    damage(parent)
    with pytest.raises(ValueError):
        flight.validate(parent, CASE, POLICY)

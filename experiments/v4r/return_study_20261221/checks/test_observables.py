"""Differential tests against the frozen engine. Stop before any certification or integration."""
from __future__ import annotations

import copy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from certified_flight.transition import Transition
from target_rl import chain, config, dynamics
from target_rl.flight import LoadEstimator
from target_rl.scenario import Target

from return_study import observables as obs


PLAN = [.81, .73, .7, 0., .2, .4]
GRID = np.array([-.01, 0., .01, .015, .02, .025, .03, .035, .04, .045,
                 .05, .055, .06, .07, .08, .09, .10, .11, .12])


class _AtPool(Exception):
    """Capture engine preference just before the real certifier would run."""


class _Field:
    def __call__(self, s):
        assert s == 510_000., "observer accessed the field away from the current measurement"
        return 1.02


@pytest.fixture
def live(monkeypatch):
    cfg = config.load(config.ROOT / "configs/v4r_decision_restart_s23.yaml")
    w = dict(model=dynamics.Model(cfg), limits=dynamics.Limits(cfg), T=1200., decision=12.,
             qmax=cfg["mission"]["limits"]["dynamic_pressure_pa_max"], hit=cfg["hit"],
             cl_clip=cfg["actions"]["cl_clip"], cl_levels=cfg["actions"]["cl_levels"],
             w_levels=cfg["actions"]["morph_levels"], prot=dict(cfg["protection"]))
    # No simulator or cache initialisation. ChainFlight.step reads only these fields
    # before requesting the first certificate.
    env = object.__new__(chain.ChainFlight)
    env.__dict__.update(
        morph=True, phys=False, done=False, kg=cfg["execution"]["kg"], w=w, t=384.,
        x=[30_000., 2000., -.008, 510_000.], s0=10_000., cl_t=.03, w_cur=.8,
        pred=np.array([1901., 1200.]), pred_valid=True, last_pred_t=336.,
        est=LoadEstimator(), field=_Field(), sc=None, plant_cfg={},
        chain_state={"transition": Transition(1, 2, 381.)}, target=Target("unused", 1900., 1220.),
    )
    def stop(pref):
        raise _AtPool(pref)
    cert = SimpleNamespace(pool=stop, records=[], pool_records=[], tag={})
    sim = SimpleNamespace(cl_actions=GRID.copy(), db=SimpleNamespace(), physics_events=[],
                          truth=SimpleNamespace(set_scenario=lambda *args: None))
    monkeypatch.setattr(chain.F, "world", lambda morph: w)
    monkeypatch.setattr(chain, "core", lambda phys: dict(env=sim, certifier=cert))
    return env


@pytest.mark.parametrize("h,v,gamma,cmd,estimate", [
    (40_000., 2400., -.015, .12, .4),    # upper clip, estimate floor
    (21_000., 1100., -.035, .03, 1.7),   # floor guard, estimate ceiling
    (32_000., 1850., .01, -.01, 1.),     # lower clip
    (26_000., 2160., -.005, .02, .94),   # pressure guard
])
def test_all_encoded_actions_match_original_preference(live, h, v, gamma, cmd, estimate):
    live.x[:3] = h, v, gamma
    live.cl_t = cmd
    live.est.num[0] *= estimate
    before = pickle.dumps(live)
    for base in range(30):
        out = obs.observe(live, np.int64(base), retained=np.array(PLAN))
        assert pickle.dumps(live) == before
        assert json.loads(json.dumps(out, allow_nan=False)) == out
        assert out["actions"][0] == base
        assert out["levels"] == [base // 6] + [k for k in range(5) if k != base // 6]
        assert len({tuple(row[:len(obs.STATE_NAMES)]) for row in out["features"]}) == 1
        for code, level, row, diag in zip(out["actions"], out["levels"], out["features"],
                                          out["diagnostics"], strict=True):
            assert code == chain.F.encode(level, base % 6)
            assert diag["locked"] and diag["transition_remaining_s"] == 5.
            assert row[-1] == level
            assert len(row) == len(set(obs.FEATURE_NAMES)) == len(obs.FEATURE_NAMES)
            candidate = copy.deepcopy(live)
            with pytest.raises(_AtPool) as stop:
                candidate.step(code)
            pref = stop.value.args[0]
            assert diag["cl_target"] == candidate.cl_t
            assert diag["requested_w"] == candidate.w_cur
            assert (diag["desired"], diag["protected"]) == candidate.desired_cl()
            assert diag["first_index"] == np.argsort(-pref)[0]
            assert diag["first_cl"] == GRID[diag["first_index"]]
            assert diag["first_gap"] == pytest.approx(np.diff(sorted(pref)[-2:])[0])


def test_bias_changes_nearest_and_lock_expires(live):
    live.x[0:3] = [40_000., 2000., 0.]
    live.cl_t = .0325002
    live.t = 389.
    item = obs.observe(live, 12, retained=PLAN)["diagnostics"][0]
    assert not item["locked"] and item["transition_remaining_s"] == 0
    assert GRID[np.argmin(abs(GRID - item["desired"]))] == .035
    assert item["first_cl"] == .03


def test_five_requests_survive_identical_first_choice(live):
    live.x[0:3] = [21000., 1300., -.03]
    live.cl_t = 0.
    out = obs.observe(live, 17, retained=PLAN)
    assert len({d["first_index"] for d in out["diagnostics"]}) == 1
    assert all(d["protected"] for d in out["diagnostics"])
    assert len({tuple(row) for row in out["features"]}) == 5
    assert out["actions"] == [17, 5, 11, 23, 29]


def test_feature_timing_memory_and_measurement_boundary(live):
    live.t = 420.
    live.pred_valid = False
    base = obs.observe(live, 7, retained=PLAN)
    x = dict(zip(obs.FEATURE_NAMES, base["features"][0], strict=True))
    assert x["phase"] == 1 and x["plan_age_s"] == 36.
    assert [x["retained_q_" + str(i)] for i in range(3)] == PLAN[:3]
    assert [x["retained_w_" + str(i)] for i in range(3)] == PLAN[3:]
    assert (x["prediction_dD_km"], x["prediction_dV_mps"], x["prediction_complete"]) == (1., -20., 0.)
    assert x["range_remaining_km"] == 1400.
    assert x["delta_target_vs_base"] == x["delta_first_vs_base"] == 0.
    live.sc = SimpleNamespace(k_lift=10, k_drag=20, seed=887)
    live.plant_cfg = {"extra_drag": 3.}
    live.target = Target("new name", 1900., 1220.)
    live.G = -4.
    assert obs.observe(live, 7, retained=PLAN) == base


def test_loose_bounds_use_only_current_energy(live):
    live.x[0:3] = [20_100., 1050., -.01]
    live.t = 1152.
    item = obs.observe(live, 7, retained=PLAN)["diagnostics"][0]
    r = 6371000.
    vmax = np.sqrt(1050.001**2 + 2 * 9.80665 * r**2 * (1/(r+20000) - 1/(r+20100.01)))
    assert item["speed_upper_slack_mps"] == pytest.approx(vmax - 1195.)
    assert item["range_upper_slack_km"] == pytest.approx(500. + .997 * 48 * vmax / 1000 - 1895.)
    assert item["range_lower_slack_km"] == pytest.approx(1905. - 500. - .927 * 48 * 983.9 / 1000)
    live.target = Target("other", 515., 1050.)
    out = obs.observe(live, 0, retained=PLAN)
    assert len(out["features"]) == 5
    assert out["diagnostics"][0]["range_lower_slack_km"] < 0


@pytest.mark.parametrize("bad", [-1, 30, 1.5, True, None])
def test_invalid_action(live, bad):
    with pytest.raises(ValueError):
        obs.observe(live, bad, retained=PLAN)


def test_reject_wrong_contract(live):
    for bad in [None, [0.]*5, [0.]*5 + [np.nan]]:
        with pytest.raises(ValueError):
            obs.observe(live, 0, retained=bad)
    live.morph = False
    with pytest.raises(ValueError):
        obs.observe(live, 0, retained=PLAN)
    live.morph = True
    live.done = True
    with pytest.raises(ValueError):
        obs.observe(live, 0, retained=PLAN)

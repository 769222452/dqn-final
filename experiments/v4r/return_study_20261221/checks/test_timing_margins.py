"""Use the frozen solver's margin calculation on hand-built samples, no flight."""
from types import SimpleNamespace

import numpy as np
import pytest

from certified_flight.plant import CompiledPlant
from target_rl.plan_evidence import accumulate, empty_stats, json_value
from timing_study.margins import step_mach, summarize_mach


def record(dense=.02, actual=.03, truth=.01):
    limits = dict(altitude_m=[10000, 50000], velocity_mps=[1000, 3000],
                  gamma_rad=[-.1, .1], dynamic_pressure_pa_max=10000,
                  heat_proxy_wm2_max=10000, load_factor_g_max=10)
    plant = SimpleNamespace(db=SimpleNamespace(M=[3.5, 8.25]),
                            mission=SimpleNamespace(data=dict(limits=limits)))
    start = [24000, 1200, 0, 0]
    commands = np.arange(6) * .001

    def rollout(margin, n, perturbed=False):
        s = np.zeros((12, 5*n))
        s[:4, :] = np.array(start)[:, None]
        s[4] = 9999  # A tighter pressure constraint must not mask Mach.
        s[7] = 4.
        s[7, -3] = 3.5 + margin  # minimum at k3, missed by endpoint checks
        mm = CompiledPlant.normalized_margins(plant, s).min(axis=1)
        return dict(dt=3/n, valid=True, samples=s, margins=mm.tolist(),
                    alpha=np.repeat(commands, n//6), min_margin=float(mm.min()),
                    truth=perturbed)

    return dict(before=dict(x=start), execution_nominal_audit=dict(
        valid=True, dense=rollout(dense, 30), actual=rollout(actual, 6)),
        execution=dict(info=dict(plant=dict(alpha=commands.tolist())),
                       truth_rollout=rollout(truth, 6, True)),
        certificates=[], physics_events=[], oracle_events=[], wall_s=0.)


def test_two_grids_and_independent_truth_statistics():
    r = record(dense=.025, actual=.012, truth=.004)
    stats = empty_stats()
    accumulate(stats, r)
    m = step_mach(r)
    assert m == pytest.approx(dict(nominal_dense=.025, nominal_actual=.012,
                                   nominal=.012, truth=.004))
    assert m == step_mach(json_value(r))
    assert m["truth"] == stats["minimum_margins"]["mach_lower"]
    assert m["truth"] != r["execution"]["truth_rollout"]["min_margin"]


def test_full_flight_matches_statistics_or_rejects_drift():
    stats = empty_stats()
    rows = []
    for t, truth in [(0, .02), (3, .01)]:
        r = record(truth=truth)
        accumulate(stats, r)
        rows.append(dict(t=t, mach=step_mach(r)))
    assert summarize_mach(rows, stats)["truth_min"] == pytest.approx(.01)
    with pytest.raises(ValueError):
        summarize_mach(rows[1:], stats)
    stats["quantity_extrema"]["Mach"][0] += .03
    with pytest.raises(ValueError):
        summarize_mach(rows, stats)


def test_distinct_minimum_steps_and_paired_differences():
    rows = [dict(t=0, mach=step_mach(record(.001, .002, .003))),
            dict(t=3, mach=step_mach(record(.006, .01, -.002)))]
    result = summarize_mach(rows)
    assert result["n_committed"] == 2
    assert result["nominal_step_s"] == 0 and result["truth_step_s"] == 3
    assert result["truth_violation"] is True
    assert result["nominal_min"] == pytest.approx(.001)
    assert result["truth_min"] == pytest.approx(-.002)
    assert result["truth_minus_nominal"] == pytest.approx(-.003)
    assert result["nominal_at_truth_step"] == pytest.approx(.006)
    assert result["truth_minus_nominal_at_truth_step"] == pytest.approx(-.008)
    assert result["truth_minus_actual_at_truth_step"] == pytest.approx(-.012)


def test_refusal_has_no_truth_and_near_zero_respects_solver_tolerance():
    r = record()
    r["execution"] = None
    refused = dict(t=3, mach=step_mach(r))
    assert refused["mach"] is None
    empty = summarize_mach([refused])
    assert empty.pop("n_committed") == 0 and set(empty.values()) == {None}
    near = dict(t=0, mach=step_mach(record(truth=-5e-8)))
    result = summarize_mach([near, refused])
    assert result["n_committed"] == 1 and result["truth_violation"] is False
    with pytest.raises(ValueError):
        summarize_mach([dict(refused, CL_raw=.03)])


@pytest.mark.parametrize("damage", ["sample", "margin", "grid", "plant", "state",
                                    "command", "missing_audit", "nominal_violation"])
def test_inconsistent_evidence_fails_closed(damage):
    r = record()
    a = r["execution_nominal_audit"]
    truth = r["execution"]["truth_rollout"]
    if damage == "sample":
        truth["samples"][7, 5] = np.nan
    elif damage == "margin":
        truth["margins"][9] = truth["min_margin"]
    elif damage == "grid":
        a["dense"]["samples"] = a["dense"]["samples"][:, :-1]
    elif damage == "plant":
        truth["truth"] = False
    elif damage == "state":
        truth["samples"][1, 0] += 1
    elif damage == "command":
        a["actual"]["alpha"][2] += .001
    elif damage == "missing_audit":
        r["execution_nominal_audit"] = None
    else:
        r = record(dense=-.01)
    with pytest.raises(ValueError):
        step_mach(r)

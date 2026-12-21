"""Synthetic contract tests. No use of any historical holdout or final-test flight."""
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from return_study import learn
from return_study.observables import FEATURE_NAMES
from return_study.records import digest

ID = digest("fixture")
REJECT = "CERTIFICATION_REJECTED"


def sample(scene, case, split="fit", t=48, base=2, rewards=(-4., 1., -.5, -.5, -2.)):
    rows = []
    for slot, level in enumerate([base] + [a for a in range(5) if a != base]):
        f = dict.fromkeys(FEATURE_NAMES, 0.)
        f.update(t_s=float(t), height_m=30000., base_delta_cl=float(learn.LEVELS[base]),
                 delta_cl=float(learn.LEVELS[level]), level_index=float(level))
        reward = rewards[level]
        category = "COMPLETED_HIT" if reward == 1 else REJECT if reward == -4 else "COMPLETED_MISS"
        rows.append(dict(split=split, scenario_id=scene, case_id=case, t=t, action=slot,
                         level_index=level, features=list(f.values()), G=reward, hit=reward == 1,
                         failure_category=category, record_sha256=digest([scene, case, t, level]),
                         identity=ID))
    return rows


def features(group):
    return [r["features"] for r in group]


@pytest.fixture(scope="module")
def model():
    return learn.fit(sample("s1", "a") + sample("s1", "b") +
                     sample("s2", "c", base=3) + sample("s2", "d", base=3), ID)


def test_probe_sizes_and_closed_serialization(model):
    assert model["fit"]["n_states"] == 4
    assert model["fit"]["failure_categories"][REJECT] == 4
    assert model["signs"] == {"positive": 4, "negative": 8, "zero": 4}
    assert len(model["ensemble"]) == 5
    assert [m["seed"] for m in model["ensemble"]] == [17, 18, 19, 20, 21]
    loaded = json.loads(json.dumps(model, allow_nan=False))
    policy = learn.frozen(loaded, ID)
    xs = [features(sample("s1", "a")), features(sample("s2", "c", base=3))]
    for method in learn.METHODS:
        out = policy.select_batch(method, xs)
        assert out == [2, 2]
        assert out == [learn.select(model, method, x) for x in xs]
        assert learn.select_batch(loaded, method, xs) == out
    assert learn.fit(list(reversed(sample("s1", "a") + sample("s1", "b") +
                                    sample("s2", "c", base=3) + sample("s2", "d", base=3))),
                     ID) == model


def test_holdout_summary_is_measured_per_state_and_resampled_by_scene(model):
    # Student wins a refusal, loses a hit and ties a miss. No sum of snapshot
    # gains is labeled as an independent closed-loop flight.
    groups = sample("u", "z", "holdout", rewards=(-1., 1., -4., -1., 1.))
    groups += sample("u", "z", "holdout", t=96, rewards=(1., -4., 1., 1., 1.))
    groups += sample("v", "w", "holdout", rewards=(-1., -1., -1., -1., -1.))
    before = deepcopy(model)
    result = learn.evaluate(model, groups, ID)
    assert model == before
    assert result["n_scenarios"] == 2 and result["n_states"] == 3
    m = result["methods"]["mean"]
    assert m["gains"] == m["losses"] == 1 and m["net_hits"] == 0
    assert m["selected_counts"][REJECT] == 1
    assert m["avg_advantage"] == m["delta_hit_rate"] == 0
    assert m["positive"] == m["negative"] == m["zero"] == 1
    assert m["ci95"] == dict(avg_advantage=[0., 0.], delta_hit_rate=[0., 0.])
    assert sum(len(s["choices"]) for s in m["scenarios"]) == 3
    assert set(result["pairwise"]) == {"ensemble_minus_ridge", "ensemble_minus_mean",
                                       "ridge_minus_mean"}
    for pair, stats in result["pairwise"].items():
        lhs, rhs = (result["methods"][method] for method in pair.split("_minus_"))
        assert stats["avg_advantage"] == pytest.approx(lhs["avg_advantage"] - rhs["avg_advantage"])
        assert stats["net_hits"] == lhs["net_hits"] - rhs["net_hits"]
        assert stats["n_scenarios"] == 2 and stats["n_states"] == 3
        assert stats["ci95"] is not None


def test_paired_difference_preserves_scene_clusters():
    # Two contradictory switches in the same disturbance must travel together.
    rows = sample("u", "z", "holdout", rewards=(-1., 1., -4., -1., 1.))
    rows += sample("u", "z", "holdout", t=96, rewards=(1., -4., 1., 1., 1.))
    rows += sample("v", "w", "holdout", rewards=(-1., 1., -4., -1., -1.))
    groups, *_ = learn._data(rows, ID, "holdout")
    pair = learn._contrast(groups, [2, 2, 2], [0, 0, 0], 17)
    assert pair["gains"] == 2 and pair["losses"] == 1
    assert pair["avg_advantage"] == pytest.approx(5 / 3)
    assert pair["ci95"] == dict(avg_advantage=[0., 5.], delta_hit_rate=[0., 1.])


@pytest.mark.parametrize("change", [
    {"G": float("nan")}, {"G": -3.}, {"G": False}, {"hit": 1}, {"hit": True},
    {"level_index": 2}, {"failure_category": "NUMERICAL_FAILURE"}, {"identity": digest("other")},
    {"split": "holdout"}, {"split": "test"}, {"record_sha256": "not a hash"},
    {"action": True}, {"action": 0}, {"scenario_id": "wrong"}, {"t": 12}, {"t": 49},
])
def test_bad_rows_refused(change):
    rows = sample("s", "c")
    rows[1].update(change)
    with pytest.raises(ValueError):
        learn.fit(rows, ID)


def test_incomplete_duplicate_inconsistent_groups(model):
    rows = sample("s", "c")
    with pytest.raises(ValueError):
        learn.fit(rows[:-1], ID)
    with pytest.raises(ValueError):
        learn.fit(rows + [rows[0]], ID)
    rows[-1]["features"][FEATURE_NAMES.index("height_m")] += 1
    with pytest.raises(ValueError, match="inconsistent state"):
        learn.fit(rows, ID)
    for malformed in (features(rows), features(rows)[:4], list(reversed(features(rows)))):
        with pytest.raises(ValueError):
            learn.select(model, "ridge", malformed)
    with pytest.raises(ValueError):
        learn.fit([], ID)


def test_no_split_leakage(model):
    for sid, cid in [("s1", "unknown"), ("unknown", "a")]:
        with pytest.raises(ValueError, match="leakage"):
            learn.evaluate(model, sample(sid, cid, "holdout"), ID)
    rows = sample("val", "v", "holdout")
    rows[1]["record_sha256"] = model["fit"]["receipts"][0]
    with pytest.raises(ValueError, match="receipts"):
        learn.evaluate(model, rows, ID)
    with pytest.raises(ValueError, match="split"):
        learn.evaluate(model, sample("t", "q", "test"), ID)


def test_unsupported_alternative_and_zero_labels_hold():
    rows = sample("s", "q", rewards=(-1.,) * 5)
    model = learn.fit(rows, ID)
    assert model["support"][2] == 0
    x = features(sample("u", "z", base=0))
    for method in learn.METHODS:
        assert learn.select(model, method, x) == 0
    # Positive labels are unavailable for the previously factual-only level.
    assert learn.frozen(model, ID)._scores("mean", *learn._inputs([x]))[0, 2] < 0
    assert learn.evaluate(model, sample("u", "z", "holdout"), ID)["methods"]["mean"]["ci95"] is None


def test_gate_is_strict_and_baseline_order_is_relative_to_current_level():
    rows = sample("s", "c", rewards=(1., 1., -4., -4., -4.))
    assert learn.select(learn.fit(rows, ID), "mean", features(rows)) == 1
    assert learn.select(learn.fit(rows, ID, threshold=5.), "mean", features(rows)) == 0
    with pytest.raises(ValueError):
        learn.fit(rows, ID, threshold=-1.)


def test_bound_identity_and_shape_validation(model):
    with pytest.raises(ValueError):
        learn.verify(model, digest("other"))
    b = deepcopy(model)
    b["threshold"] += .1
    with pytest.raises(ValueError, match="altered"):
        learn.verify(b, ID)
    for key in ("center", "ridge", "ensemble", "support"):
        b = deepcopy(model)
        b[key].pop()
        del b["sha256"]
        b["sha256"] = digest(b)
        with pytest.raises(ValueError):
            learn.verify(b, ID)
    with pytest.raises(ValueError):
        learn.select(model, "test", features(sample("x", "a")))

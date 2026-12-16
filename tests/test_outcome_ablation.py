"""Pure array and attestation tests. No simulation or final-test data."""
from copy import deepcopy

import numpy as np
import pytest

from experiments.v4r.paired_outcome_study import visits as v
from experiments.v4r.paired_outcome_study.weights import case_weights, fit_balanced
from target_rl.v4r import policy_control as pc


def test_total_mass_stays_identical_even_with_repeated_visits():
    ids = ["one", "one", "two", "one", "three", "one", "two"]
    flags = [True, False, False, True, True, True, False]
    w = case_weights(ids, flags)
    np.testing.assert_allclose(w, [2/3, 2., 1., 2/3, 1., 2/3, 1.])
    for key in set(ids):
        keep = np.array(ids) == key
        assert np.isclose(w[keep].sum(), keep.sum())


@pytest.mark.parametrize("ids,flags", [([], []), ([""], [False]), (["a"], [0]),
                                       (["a"], [False, True])])
def test_invalid_weights(ids, flags):
    with pytest.raises(ValueError):
        case_weights(ids, flags)


def test_uniform_path_matches_original_including_optimizer_and_stopping_rule():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(30, 4))
    y = rng.random((30, 6))
    cfg = dict(pc.TRAIN, steps=60, eval_every=3, batch=8, patience=4)
    args = (x[:20], y[:20], x[20:], y[20:], 5, 18, cfg)
    raw, evidence = pc._train_head(*args)
    repeat, history = fit_balanced(*args, np.ones(20))
    assert history == evidence["history"]
    for p, q in zip(raw, repeat):
        np.testing.assert_array_equal(p, q)
    changed, _ = fit_balanced(*args, np.tile([.25, 1.75], 10))
    assert any(not np.array_equal(p, q) for p, q in zip(raw, changed))
    with pytest.raises(ValueError):
        fit_balanced(*args, np.full(20, np.nan))


def sample():
    x = [0.] * 30
    init = x[-6:]
    raw = [1.] * 6
    labels = [[x, init, init, v.CHANGE, None, None],
              [x, init, init, "FAILED_HOLD", "INCOMPLETE_BASE", None],
              [x, raw, pc.DELTA.tolist(), v.CHANGE, None, None],
              [x, init, init, v.HOLD, None, None]]
    return deepcopy(labels), ["a", 4, 2, v.CHANGE] + [None]*6 + [
        {"FAILED_HOLD": 1, v.HOLD: 1, v.CHANGE: 1}]


def test_excluded_not_treated_as_hold():
    labels, count = sample()
    _, target, keep = v.verified_labels(labels, count, pc.DELTA, 30)
    assert keep.tolist() == [True, False, True, True]
    np.testing.assert_allclose(target[keep[1:]], [[1.]*6, [.5]*6])


@pytest.mark.parametrize("where,value", [((2, 2), [1.]*6), ((2, 0), [np.nan]*30),
                                          ((3, 3), v.CHANGE), ((0, 2), [1.]*6)])
def test_corrupt_labels(where, value):
    labels, count = sample()
    labels[where[0]][where[1]] = value
    with pytest.raises(ValueError):
        v.verified_labels(labels, count, pc.DELTA, 30)


def test_artifact_pin_and_no_overwrite(tmp_path):
    from experiments.v4r.paired_outcome_study.__main__ import dump
    p = tmp_path / "data"
    p.mkdir()
    dump(p / "frozen_09.json.gz", {"untrusted": True})
    with pytest.raises(ValueError, match="archive mismatch"):
        v.model_v9(tmp_path, None)
    with pytest.raises(FileExistsError):
        dump(p / "frozen_09.json.gz", {})

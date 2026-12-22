"""Both arms share training rows, normalization, minibatches and validation."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import contract as c, core_warm as warm
from target_rl.v4r import policy_control as pc


def _args(count=8, parent=None):
    rng = np.random.default_rng(41)
    cases, keys, groups, statuses, targets = [], [], [], [], []
    for i in range(count):
        group = f"warm_{i // 2}"
        key = f"{group}_{i % 2}"
        obs = rng.normal(size=(3, pc.OBS_DIM))
        obs[:, 0] += (1e4 if i < 2 else (5 if i >= 8 else 0))
        obs[:, 1] = 0
        obs[:, -6:] = pc.U0
        plan = np.tile(pc.U0, (3, 1))
        plan[1, 0] += 0.02
        cases.append((f"r0_{key}", obs, plan))
        keys.append(key)
        groups.append(group)
        statuses.append(np.array(["FEASIBLE_HOLD", "ACCEPTED_IMPROVEMENT", "FAILED_HOLD"]))
        targets.append(plan.copy())
    identity = dict(experiment="new" if parent else "original", fit_seed=17)
    if parent:
        identity["warm_parent_sha256"] = parent["sha256"]
    return dict(
        samples=cases, drag_model=c.teacher_model(), certifier_q_margin=c.Q,
        hidden=7, seed=17, cfg=dict(pc.TRAIN, steps=2, batch=4, eval_every=1),
        fit_identity=identity, scenario_groups=groups, label_statuses=statuses,
        training_targets=targets, holdout_groups=["warm_0"], initial_case_keys=keys,
    )


@pytest.fixture(scope="module")
def parent():
    return pc.verify_policy(pc.fit_policy(**_args()), cfg=c.CFG)


def test_initial_predictions_and_minibatch_stream(parent):
    cold = pc.fit_policy(**_args(12))
    assert parent["obs_mean"] != cold["obs_mean"]
    for i, key in enumerate(("plan_head", "correction_head")):
        old = pc.feature_scale(parent, initial=i == 0)
        new = pc.feature_scale(cold, initial=i == 0)
        weights = warm._rebase(parent[key], old, new)
        rng = np.random.default_rng(17 + i)
        ref = np.random.default_rng(17 + i)
        sizes = (pc.OBS_DIM, 7, 7, 6)
        pc.init(ref, sizes)
        start = warm._initializer(weights)(rng, sizes)
        np.testing.assert_array_equal(rng.integers(0, 8, 80), ref.integers(0, 8, 80))
        X = np.concatenate([x[:2] for _, x, _ in _args(12)["samples"][2:]])
        orig = [np.asarray(p) for p in parent[key]]
        np.testing.assert_allclose(
            pc.forward(orig, (X - old[0]) / old[1])[0],
            pc.forward(start, (X - new[0]) / new[1])[0], atol=2e-13, rtol=2e-13,
        )


def test_warm_fit_identity_scaler_and_isolation(parent):
    original = (pc.init, pc._train_head, pc.fit_policy)
    before = c.content_hash(parent)
    kwargs = _args(12, parent)
    cold = pc.fit_policy(**_args(12))
    model = warm.fit_warm(parent, **kwargs)
    assert model == warm.fit_warm(parent, **kwargs)
    assert pc.verify_policy(model, cfg=c.CFG)["fit_identity"]["warm_parent_sha256"] == parent["sha256"]
    assert c.content_hash(parent) == before
    assert (pc.init, pc._train_head, pc.fit_policy) == original
    assert pc.fit_policy(**_args(12)) == cold
    for key in ("obs_mean", "obs_std", "fit_counts", "first_weighting", "label_training"):
        assert model[key] == cold[key]
    assert model["obs_mean"][0] < 5
    for key in ("plan_head", "correction_head"):
        assert parent[key] != model[key] != cold[key]
        assert model[key][-1] != parent[key][-1]


def test_actual_optimizer_starts_from_both_rebased_heads():
    # With a zero learning rate a checkpoint exposes the exact initialization
    # seen by the optimizer, including its real normalized input convention.
    args = _args()
    args["cfg"]["lr"] = 0.0
    source = pc.fit_policy(**args)
    updated = _args(12, source)
    updated["cfg"]["lr"] = 0.0
    model = warm.fit_warm(source, **updated)
    assert source["obs_std"] != model["obs_std"]
    for i, key in enumerate(("plan_head", "correction_head")):
        old = pc.feature_scale(source, initial=i == 0)
        new = pc.feature_scale(model, initial=i == 0)
        rebased = warm._rebase(source[key], old, new)
        for p, expected in zip(model[key], rebased, strict=True):
            np.testing.assert_array_equal(p, expected)


def test_refuse_bad_lineage_or_different_fold(parent):
    args = _args(12, parent)
    with pytest.raises(ValueError, match="identity mismatch"):
        warm.fit_warm(dict(parent, seed=999), **args)
    with pytest.raises(ValueError, match="parent SHA"):
        warm.fit_warm(parent, **_args(12))
    with pytest.raises(ValueError, match="validation fold"):
        warm.fit_warm(parent, **dict(args, holdout_groups=["warm_1"]))
    with pytest.raises(ValueError, match="incompatible"):
        warm.fit_warm(parent, **dict(args, seed=23))
    with pytest.raises(ValueError, match="qualified"):
        warm.fit_warm(parent, **dict(args, initial_anchor=parent))
    args["training_targets"][1][1, 1] += 0.01
    with pytest.raises(ValueError, match="actual clipped training plan"):
        warm.fit_warm(parent, **args)

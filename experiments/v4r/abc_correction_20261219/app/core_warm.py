"""Isolated warm initialization for the matched, two-head DAgger comparison."""

from types import FunctionType

import numpy as np

from target_rl.v4r import policy_control as pc
from .contract import CFG, check, content_hash


def _local(fn, **bindings):
    """Give a single call its own globals. The upstream module is shared by other runs."""
    local = FunctionType(
        fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__
    )
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def _rebase(head, old_scale, new_scale):
    """Express the same first affine map in the new training fold's coordinates."""
    params = [np.array(p, dtype=float, copy=True) for p in head]
    old_mean, old_std = old_scale
    new_mean, new_std = new_scale
    w, b = params[:2]
    params[0] = (new_std / old_std)[:, None] * w
    params[1] = b + ((new_mean - old_mean) / old_std) @ w
    check(all(np.isfinite(p).all() for p in params), "nonfinite warm initialization")
    return params


def _initializer(params):
    def init(rng, sizes):
        # Consume exactly the same initialization draws as the cold arm. The stock
        # trainer constructs fresh zero Adam moments after calling init.
        fresh = pc.init(rng, sizes)
        check([p.shape for p in fresh] == [p.shape for p in params], "warm shape mismatch")
        return [p.copy() for p in params]

    return init


def fit_warm(parent, **kwargs):
    """Fit both heads with pc.fit_policy keyword arguments and a frozen source SHA."""
    pc.verify_policy(parent, cfg=CFG)
    identity = kwargs.get("fit_identity") or {}
    check(identity.get("warm_parent_sha256") == parent["sha256"], "wrong warm parent SHA")
    check(
        parent["schema"] == pc.STATUS_SCHEMA
        and "dual" not in parent
        and "head_pair" not in parent
        and kwargs.get("initial_anchor") is None
        and kwargs.get("label_statuses") is not None
        and kwargs.get("training_targets") is not None,
        "warm fitting requires a qualified two-head policy",
    )
    check(
        (parent.get("fit_identity") or {}).get("geometry_lock") == identity.get("geometry_lock")
        and parent["drag_model"] == kwargs["drag_model"]
        and parent["certifier_q_margin"] == kwargs.get("certifier_q_margin")
        and parent["seed"] == identity.get("fit_seed", parent["seed"])
        and parent["hidden"] == kwargs.get("hidden", pc.HIDDEN)
        and parent["training"] == kwargs.get("cfg", pc.TRAIN),
        "incompatible warm source",
    )

    # Let the pinned fitter validate executable targets, deduplicate first visits,
    # compute the scaler and construct both splits. Defer just the optimizer until
    # the aggregate scaler is available. No intermediate checkpoint is published.
    jobs = []

    def defer(x, y, vx, vy, hidden, seed, cfg):
        jobs.append((x, y, vx, vy, hidden, seed, cfg))
        return [], {}

    result = _local(pc.fit_policy, _train_head=defer)(**kwargs)
    check(
        len(jobs) == 2
        and result["seed"] == parent["seed"]
        and result["holdout_scenarios"] == parent["holdout_scenarios"]
        and result["bounds"] == parent["bounds"],
        "incompatible warm fit, seed or validation fold",
    )
    for i, key in enumerate(("plan", "correction")):
        weights = _rebase(
            parent[key + "_head"],
            pc.feature_scale(parent, initial=i == 0),
            pc.feature_scale(result, initial=i == 0),
        )
        train = _local(pc._train_head, init=_initializer(weights))
        params, diagnostics = train(*jobs[i])
        result[key + "_head"] = [p.tolist() for p in params]
        result[key + "_diagnostics"] = diagnostics
    del result["sha256"]
    result["sha256"] = content_hash(result)
    return pc.verify_policy(result, cfg=CFG)

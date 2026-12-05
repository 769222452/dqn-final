"""Scenario-grouped differential-advantage ensemble for frozen V4R parents.

All targets stay in the original task-return units.  Model checkpoint selection
uses whole-scenario OOB groups; a separate group holdout chooses the action gate.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from target_rl.plan_identity import content_hash

from .actions import action_manifest
from .observation import names_units, NAMES_UNITS, Observation
from .rollout import ParentPolicy


SCHEMA = "v4r-differential-ensemble/1"


def dataset(labels: list[dict], parent: ParentPolicy, cfg: dict) -> dict:
    """Require one complete, identity-consistent action table per snapshot."""
    options = action_manifest(cfg, parent.manifest["morph"])
    n_actions = len(options)
    action_hash = content_hash(parent.manifest["action_manifest"])
    states: dict[tuple, dict] = {}
    for row in labels:
        if (row.get("schema") != "v4r-advantage-label/1" or
                row.get("parent_policy_hash") != parent.identity or
                row.get("action_manifest_hash") != action_hash):
            raise ValueError("A V4R label has incompatible parent or action semantics")
        if row.get("experiment_id") != parent.manifest.get("experiment_id"):
            raise ValueError("A V4R label has incompatible experiment identity")
        action = int(row["action_id"])
        if action not in range(n_actions):
            raise ValueError("Unknown macro action in label")
        key = (row["scenario_id"], row["target_id"], row["case_id"], row["snapshot_hash"])
        block = states.setdefault(key, {})
        if action in block:
            if content_hash(block[action]) != content_hash(row):
                raise ValueError("Conflicting duplicate macro action label")
            continue
        block[action] = row
    if not states:
        raise ValueError("No V4R labels")
    keys, X, A, base, groups = [], [], [], [], []
    for key, block in sorted(states.items()):
        if set(block) != set(range(n_actions)):
            raise ValueError(f"Incomplete macro action table: {key}")
        rows = [block[a] for a in range(n_actions)]
        first = rows[0]
        base_id = int(first["baseline_action_id"])
        if base_id not in range(n_actions):
            raise ValueError("Invalid parent action ID")
        obs = first["observation"]
        if set(obs) != {name for name, _ in names_units(cfg)}:
            raise ValueError("Actor observation schema differs from training schema")
        for row in rows:
            if (row["observation"] != obs or int(row["baseline_action_id"]) != base_id or
                    row["baseline"] != first["baseline"]):
                raise ValueError("Same-snapshot macro labels have inconsistent baselines")
        adv = [float(row["advantage"]) for row in rows]
        if not np.isfinite(adv).all() or abs(adv[base_id]) > 1e-10:
            raise ValueError("Nonfinite advantages or a nonzero parent action")
        keys.append(key)
        groups.append(key[0])
        X.append([float(obs[name]) for name, _ in names_units(cfg)])
        A.append(adv)
        base.append(base_id)
    return dict(keys=keys, X=np.asarray(X, float), A=np.asarray(A, float),
                a0=np.asarray(base, int), groups=np.asarray(groups, str),
                label_hash=content_hash(sorted(
                    row.get('scientific_label_sha256') or
                    content_hash({key: value for key, value in row.items()
                                  if key not in ('full_record_sha256', 'scientific_label_sha256')})
                    for row in labels)))


def grouped_holdout(groups, seed: int, fraction: float = 0.2):
    names = np.unique(groups)
    if len(names) < 5:
        raise ValueError("At least five independent scenarios are needed for grouped validation")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(names)
    n = max(1, round(len(names) * fraction))
    held = set(shuffled[:n])
    train = np.array([g not in held for g in groups], bool)
    if not train.any() or train.all():
        raise ValueError("Grouped validation produced an empty partition")
    return train, ~train


def differential_loss_grad(params, x, target, a0, l2=0.0):
    """MSE gradient; every row's baseline head receives all differential errors."""
    activations = [np.asarray(x, float)]
    for index, (weight, bias) in enumerate(params):
        z = activations[-1] @ weight + bias
        activations.append(np.tanh(z) if index < len(params) - 1 else z)
    output = activations[-1]
    n, actions = output.shape
    difference = output - output[np.arange(n), a0, None]
    error = difference - target
    loss = 0.5 * float(np.mean(error * error))
    gradient = error / (n * actions)
    gradient[np.arange(n), a0] -= gradient.sum(axis=1)
    result = [None] * len(params)
    for index in range(len(params) - 1, -1, -1):
        weight, _ = params[index]
        result[index] = (activations[index].T @ gradient + l2 * weight,
                         gradient.sum(axis=0))
        if index:
            gradient = (gradient @ weight.T) * (1.0 - activations[index] ** 2)
    regularized = loss + 0.5 * l2 * sum(float(np.sum(w * w)) for w, _ in params)
    return regularized, result


def _normalizer(x):
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale[scale < 1e-9] = 1.0
    return mean, scale


def _predict(member, x, a0):
    if member.get('schema') == 'v4r-action-return-hit-terminal-member/1':
        from .terminal_learning import _predict as predict_terminal
        return predict_terminal(member, x, a0)[:, 0]
    if member.get('schema') == 'v4r-return-hit-member/1':
        from .hitguard_learning import _predict as predict_both
        return predict_both(member, x, a0)[:, 0]
    xx = (np.asarray(x, float) - member["normalizer"]["mean"]) / member["normalizer"]["scale"]
    y = xx
    for index, layer in enumerate(member["layers"]):
        y = y @ np.asarray(layer["weight"], float) + np.asarray(layer["bias"], float)
        if index < len(member["layers"]) - 1:
            y = np.tanh(y)
    return y - y[np.arange(len(y)), a0, None]


def fit_member(x, advantage, a0, groups, seed, hidden=(64, 64), steps=3000,
               learning_rate=0.003, l2=0.001, checkpoint_every=100):
    """Bootstrap whole disturbance scenarios and select a checkpoint on disjoint OOB."""
    x = np.asarray(x, float)
    advantage = np.asarray(advantage, float)
    a0 = np.asarray(a0, int)
    groups = np.asarray(groups, str)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("A member needs at least three scenario groups")
    rng = np.random.default_rng(seed)
    for _ in range(100):
        boot = rng.choice(unique, len(unique), replace=True)
        in_boot = np.isin(groups, boot)
        oob = ~in_boot
        if oob.any():
            break
    else:
        raise RuntimeError("Could not draw a disjoint scenario OOB sample")
    # Multiplicity applies to every state of a bootstrapped scenario.
    indices = np.concatenate([np.flatnonzero(groups == group) for group in boot])
    mean, scale = _normalizer(x[indices])
    train_x = (x[indices] - mean) / scale
    oob_x = (x[oob] - mean) / scale
    dimensions = (x.shape[1],) + tuple(map(int, hidden)) + (advantage.shape[1],)
    params = [(rng.normal(0, 1 / np.sqrt(left), (left, right)), np.zeros(right))
              for left, right in zip(dimensions[:-1], dimensions[1:])]
    first_moment = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    second_moment = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    best = (float("inf"), 0, None)
    for step in range(1, int(steps) + 1):
        _, grads = differential_loss_grad(params, train_x, advantage[indices], a0[indices], l2)
        updated = []
        for layer, ((weight, bias), (gw, gb)) in enumerate(zip(params, grads)):
            mw, mb = first_moment[layer]
            vw, vb = second_moment[layer]
            mw, mb = 0.9 * mw + 0.1 * gw, 0.9 * mb + 0.1 * gb
            vw, vb = 0.999 * vw + 0.001 * gw * gw, 0.999 * vb + 0.001 * gb * gb
            first_moment[layer], second_moment[layer] = (mw, mb), (vw, vb)
            correction1, correction2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            updated.append((weight - learning_rate * (mw / correction1) / (np.sqrt(vw / correction2) + 1e-8),
                            bias - learning_rate * (mb / correction1) / (np.sqrt(vb / correction2) + 1e-8)))
        params = updated
        if step % checkpoint_every == 0 or step == steps:
            error, _ = differential_loss_grad(params, oob_x, advantage[oob], a0[oob])
            if error < best[0]:
                best = (error, step, deepcopy(params))
    if best[2] is None:
        raise RuntimeError("No ensemble checkpoint")
    return dict(schema="v4r-ensemble-member/1", seed=int(seed),
                normalizer=dict(mean=mean.tolist(), scale=scale.tolist()),
                layers=[dict(weight=w.tolist(), bias=b.tolist()) for w, b in best[2]],
                bootstrap_groups=boot.tolist(), oob_groups=unique[~np.isin(unique, boot)].tolist(),
                checkpoint_step=int(best[1]), oob_mse=float(2 * best[0]))


def fit_ensemble(d, train_rows, seed, cfg, *, steps=3000):
    train_rows = np.asarray(train_rows, bool)
    if len(train_rows) != len(d["X"]) or not train_rows.any():
        raise ValueError("Invalid grouped training mask")
    members = []
    for member_index in range(int(cfg["v4r"]["ensemble_members"])):
        item = fit_member(d["X"][train_rows], d["A"][train_rows], d["a0"][train_rows],
                          d["groups"][train_rows], seed * 1000 + member_index,
                          hidden=cfg["v4r"]["hidden"], steps=steps)
        members.append(item)
    return members


def scores(members, x, a0, beta=1.0):
    a0 = np.asarray(a0, int)
    predictions = np.stack([_predict(member, x, a0) for member in members])
    mean = predictions.mean(axis=0)
    spread = predictions.std(axis=0)
    result = mean - float(beta) * spread
    result[np.arange(len(result)), a0] = 0.0
    return result, mean, spread


def choose(score, a0, margin=0.0):
    score = np.asarray(score, float)
    a0 = np.asarray(a0, int)
    winners = np.argmax(score, axis=1)
    output = np.where(score[np.arange(len(score)), winners] > float(margin) + 1e-12,
                      winners, a0)
    return output.astype(int)


def _validation_metrics(d, rows, selected):
    true = d["A"][rows, selected]
    baseline = d["a0"][rows]
    scenarios = d["groups"][rows]
    groups = np.unique(scenarios)
    balanced = np.mean([np.mean(true[scenarios == group]) for group in groups])
    return dict(states=int(len(true)), scenarios=int(len(groups)),
                mean_advantage=float(np.mean(true)), scenario_mean_advantage=float(balanced),
                negative_selection_fraction=float(np.mean(true[selected != baseline] < -1e-9))
                if np.any(selected != baseline) else 0.0,
                selected_nonparent=int(np.sum(selected != baseline)),
                regret=float(np.mean(np.max(d["A"][rows], axis=1) - true)))


def fit_stage(labels, parent: ParentPolicy, cfg, fit_seed, *, steps=3000):
    d = dataset(labels, parent, cfg)
    if len(np.unique(d["groups"])) < int(cfg["v4r"]["min_labeled_scenarios"]):
        raise ValueError("Insufficient independent scenarios for a V4R policy stage")
    train, valid = grouped_holdout(d["groups"], fit_seed)
    members = fit_ensemble(d, train, fit_seed, cfg, steps=steps)
    score, _, _ = scores(members, d["X"][valid], d["a0"][valid], cfg["v4r"]["score_beta"])
    candidates = []
    for margin in cfg["v4r"]["margins"]:
        selected = choose(score, d["a0"][valid], margin)
        candidates.append(dict(margin=float(margin),
                               metrics=_validation_metrics(d, valid, selected)))
    winner = max(candidates, key=lambda row: (row["metrics"]["scenario_mean_advantage"], row["margin"]))
    gate = winner["metrics"]["scenario_mean_advantage"] > 0.0 and winner["metrics"]["selected_nonparent"] > 0
    # The members that passed grouped validation are the ones deployed to the
    # expensive full-flight gates. A different full-data refit would not inherit
    # this validation result.
    stage = dict(schema=SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest.get("experiment_id"),
                 action_manifest_hash=content_hash(parent.manifest["action_manifest"]),
                 observation_names_units=[list(row) for row in names_units(cfg)],
                 macro=deepcopy(cfg["macro"]), start_rule=deepcopy(cfg["start_rule"]),
                 label_continuation=cfg["v4r"]["label_continuation"],
                 reward=deepcopy(cfg["reward"]), label_hash=d["label_hash"],
                 fit_seed=int(fit_seed), margin=float(winner["margin"]),
                 beta=float(cfg["v4r"]["score_beta"]), members=members,
                 validation=dict(groups=np.unique(d["groups"][valid]).tolist(),
                                 candidates=candidates, passed=bool(gate)))
    stage["sha256"] = content_hash(stage)
    return stage


def staged_parent(parent: ParentPolicy, stage: dict, cfg: dict) -> ParentPolicy:
    raw = {key: value for key, value in stage.items() if key != "sha256"}
    if stage.get("sha256") != content_hash(raw):
        raise ValueError("V4R stage content digest mismatch")
    if (stage.get("schema") != SCHEMA or stage["parent_policy_hash"] != parent.identity or
            stage["action_manifest_hash"] != content_hash(parent.manifest["action_manifest"]) or
            stage["macro"] != cfg["macro"] or stage["start_rule"] != cfg["start_rule"] or
            stage["reward"] != cfg["reward"] or
            stage["label_continuation"] != cfg["v4r"]["label_continuation"] or
            stage["observation_names_units"] != [list(row) for row in names_units(cfg)] or
            stage["experiment_id"] != parent.manifest.get("experiment_id")):
        raise ValueError("V4R stage is incompatible with its frozen parent or experiment")
    if not stage["validation"]["passed"]:
        raise ValueError("A stage that failed grouped validation cannot be deployed")
    members = deepcopy(stage["members"])
    hitguard = stage.get('hitguard')
    if hitguard != cfg['v4r'].get('hitguard'):
        raise ValueError('Stage hit supervision differs from the frozen experiment')
    terminal_guard = stage.get('terminal_guard')
    if terminal_guard != cfg['v4r'].get('terminal_guard'):
        raise ValueError('Stage terminal supervision differs from experiment')
    decision_learning = stage.get('decision_learning')
    if decision_learning != cfg['v4r'].get('decision_learning'):
        raise ValueError('Stage decision learning differs from experiment')
    if decision_learning:
        for member in members:
            if member.get('decision_training') != decision_learning:
                raise ValueError('Member decision training identity differs from stage')
        if stage['beta'] not in decision_learning['score_betas'] or stage['margin'] not in decision_learning['margins']:
            raise ValueError('Decision calibration outside frozen search set')
    expected_member = 'v4r-action-return-hit-terminal-member/1' if terminal_guard else 'v4r-return-hit-member/1'
    if any((member.get('schema') == expected_member) != bool(hitguard)
           for member in members):
        raise ValueError('Stage ensemble head schema differs from the experiment')
    guard = deepcopy(stage.get('trust_guard'))
    if cfg['v4r'].get('trust') and guard is None:
        raise ValueError('A trust-profile stage is missing its frozen guard')
    if guard is not None:
        from .trust_learning import validate_guard
        validate_guard(guard, cfg)
    margin, beta = float(stage["margin"]), float(stage["beta"])
    frozen_hit_stage = deepcopy(stage) if hitguard is not None else None
    def selector(observation: Observation):
        baseline = parent.choose(observation)
        if hitguard is not None:
            from .trust_learning import guarded_choose
            return int(guarded_choose(frozen_hit_stage, np.asarray(observation.values, float)[None, :],
                                      np.asarray([baseline]))[0])
        if guard is not None:
            from .trust_learning import support_mask
            if not support_mask(guard, np.asarray(observation.values, float)[None, :])[0]:
                return baseline
        score, _, _ = scores(members, np.asarray(observation.values, float)[None, :],
                             np.asarray([baseline]), beta)
        return int(choose(score, np.asarray([baseline]), margin)[0])
    manifest = deepcopy(parent.manifest)
    manifest["stages"] = manifest["stages"] + [stage]
    return ParentPolicy(manifest, selector)

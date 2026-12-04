"""Joint differential return and hit learning from complete certified labels.

The hit output estimates the change in hit probability relative to the parent.
It is a conditional-mean estimate, not a calibrated safety guarantee.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from . import learning as L


MEMBER_SCHEMA = 'v4r-return-hit-member/1'


def dataset(labels, parent, cfg):
    """Extend the existing identity-checked table with observed hit differences."""
    d = L.dataset(labels, parent, cfg)
    index = {key: i for i, key in enumerate(d['keys'])}
    hit_difference = np.full(d['A'].shape, np.nan)
    hit_bonus = float(cfg['reward']['hit_bonus'])
    for row in labels:
        key = (row['scenario_id'], row['target_id'], row['case_id'], row['snapshot_hash'])
        i, action = index[key], int(row['action_id'])
        baseline, candidate = row['baseline'], row['candidate']
        for result in (baseline, candidate):
            if not isinstance(result.get('hit'), (bool, np.bool_)):
                raise ValueError('Hit supervision requires explicit boolean outcomes')
            if not np.isfinite(float(result['G'])):
                raise ValueError('Hit supervision requires finite original returns')
            if result['hit'] and abs(float(result['G']) - hit_bonus) > 1e-10:
                raise ValueError('Successful outcome contradicts the original hit reward')
        if abs(float(candidate['G']) - float(baseline['G']) - d['A'][i, action]) > 1e-10:
            raise ValueError('Advantage contradicts the recorded terminal returns')
        hit_difference[i, action] = int(candidate['hit']) - int(baseline['hit'])
    if (not np.isfinite(hit_difference).all() or
            np.any(hit_difference[np.arange(len(hit_difference)), d['a0']] != 0)):
        raise ValueError('Incomplete hit targets or contradictory parent hit outcome')
    d['H'] = hit_difference
    return d


def differential_loss_grad(params, x, target_G, target_H, a0, l2=0.0):
    """Sum the two equally weighted differential MSE losses on a shared trunk."""
    activations = [np.asarray(x, float)]
    for index, (weight, bias) in enumerate(params):
        z = activations[-1] @ weight + bias
        activations.append(np.tanh(z) if index < len(params) - 1 else z)
    target = np.stack((target_G, target_H), axis=1)
    n, _, actions = target.shape
    output = activations[-1].reshape(n, 2, actions)
    rows = np.arange(n)
    parent = output[rows, :, a0]
    error = output - parent[:, :, None] - target
    loss = 0.5 * float(np.mean(np.sum(error * error, axis=1)))
    gradient = error / (n * actions)
    gradient[rows, :, a0] -= gradient.sum(axis=2)
    gradient = gradient.reshape(n, 2 * actions)
    result = [None] * len(params)
    for index in range(len(params) - 1, -1, -1):
        weight, _ = params[index]
        result[index] = (activations[index].T @ gradient + l2 * weight,
                         gradient.sum(axis=0))
        if index:
            gradient = (gradient @ weight.T) * (1.0 - activations[index] ** 2)
    penalty = 0.5 * l2 * sum(float(np.sum(w * w)) for w, _ in params)
    return loss + penalty, result


def _predict(member, x, a0):
    if member.get('schema') != MEMBER_SCHEMA:
        raise ValueError('Expected a return/hit ensemble member')
    x, a0 = np.asarray(x, float), np.asarray(a0, int)
    y = (x - member['normalizer']['mean']) / member['normalizer']['scale']
    for index, layer in enumerate(member['layers']):
        y = y @ np.asarray(layer['weight'], float) + np.asarray(layer['bias'], float)
        if index < len(member['layers']) - 1:
            y = np.tanh(y)
    y = y.reshape(len(x), 2, member['n_actions'])
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite return/hit prediction')
    return y - y[np.arange(len(y)), :, a0][:, :, None]


def fit_member(x, advantage, hit_difference, a0, groups, seed, hidden=(16, 16),
               steps=3000, learning_rate=0.003, l2=0.001, checkpoint_every=100):
    """Fit both heads with bootstrap and checkpoint selection by whole scenario."""
    x = np.asarray(x, float)
    advantage, hit_difference = np.asarray(advantage, float), np.asarray(hit_difference, float)
    a0, groups = np.asarray(a0, int), np.asarray(groups, str)
    if (advantage.shape != hit_difference.shape or len(x) != len(advantage) or
            len(x) != len(a0) or len(x) != len(groups) or int(steps) < 1):
        raise ValueError('Invalid return/hit training arrays or budget')
    if not all(np.isfinite(v).all() for v in (x, advantage, hit_difference)):
        raise ValueError('Nonfinite return/hit training data')
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError('A member needs at least three scenario groups')
    rng = np.random.default_rng(seed)
    for _ in range(100):
        boot = rng.choice(unique, len(unique), replace=True)
        oob = ~np.isin(groups, boot)
        if oob.any():
            break
    else:
        raise RuntimeError('Could not draw a disjoint scenario OOB sample')
    indices = np.concatenate([np.flatnonzero(groups == group) for group in boot])
    mean, scale = L._normalizer(x[indices])
    train_x, oob_x = (x[indices] - mean) / scale, (x[oob] - mean) / scale
    actions = advantage.shape[1]
    dimensions = (x.shape[1],) + tuple(map(int, hidden)) + (2 * actions,)
    params = [(rng.normal(0, 1 / np.sqrt(left), (left, right)), np.zeros(right))
              for left, right in zip(dimensions[:-1], dimensions[1:])]
    first_moment = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    second_moment = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    best = (float('inf'), 0, None)
    for step in range(1, int(steps) + 1):
        _, grads = differential_loss_grad(params, train_x, advantage[indices],
                                          hit_difference[indices], a0[indices], l2)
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
            error, _ = differential_loss_grad(params, oob_x, advantage[oob],
                                              hit_difference[oob], a0[oob])
            if error < best[0]:
                best = (error, step, deepcopy(params))
    if best[2] is None:
        raise RuntimeError('No finite return/hit ensemble checkpoint')
    return dict(schema=MEMBER_SCHEMA, seed=int(seed), n_actions=int(actions),
                normalizer=dict(mean=mean.tolist(), scale=scale.tolist()),
                layers=[dict(weight=w.tolist(), bias=b.tolist()) for w, b in best[2]],
                bootstrap_groups=boot.tolist(), oob_groups=unique[~np.isin(unique, boot)].tolist(),
                checkpoint_step=int(best[1]), oob_joint_mse=float(2 * best[0]),
                hit_loss_weight=1.0)


def fit_ensemble(d, train_rows, seed, cfg, *, steps=3000):
    train_rows = np.asarray(train_rows, bool)
    if len(train_rows) != len(d['X']) or not train_rows.any():
        raise ValueError('Invalid grouped training mask')
    return [fit_member(d['X'][train_rows], d['A'][train_rows], d['H'][train_rows],
                       d['a0'][train_rows], d['groups'][train_rows], seed * 1000 + i,
                       hidden=cfg['v4r']['hidden'], steps=steps)
            for i in range(int(cfg['v4r']['ensemble_members']))]


def scores(members, x, a0, beta=1.0):
    a0 = np.asarray(a0, int)
    predictions = np.stack([_predict(member, x, a0) for member in members])
    mean, spread = predictions.mean(axis=0), predictions.std(axis=0)
    result = mean[:, 0] - float(beta) * spread[:, 0]
    result[np.arange(len(result)), a0] = 0.0
    return result, mean[:, 0], spread[:, 0], mean[:, 1], spread[:, 1]


def choose(score, hit_mean, a0, margin=0.0):
    """Rank original-return bounds among predicted non-harmful hit choices."""
    score, hit_mean = np.asarray(score, float), np.asarray(hit_mean, float)
    a0 = np.asarray(a0, int)
    if score.shape != hit_mean.shape or not np.isfinite(score).all() or not np.isfinite(hit_mean).all():
        raise ValueError('Invalid return/hit action scores')
    eligible = np.where(hit_mean >= 0.0, score, -np.inf)
    eligible[np.arange(len(eligible)), a0] = 0.0
    return L.choose(eligible, a0, margin)

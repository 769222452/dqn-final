"""Small NumPy student policy; no flight-project dependencies."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np


class Policy:
    def __init__(self, width: int, seed: int, mean=None, scale=None):
        rng = np.random.default_rng(seed)
        self.mean = np.zeros(12, dtype=np.float32) if mean is None else mean.astype(np.float32)
        self.scale = np.ones(12, dtype=np.float32) if scale is None else scale.astype(np.float32)
        self.params = [rng.normal(0, .16, (12, width)).astype(np.float32),
                       np.zeros(width, np.float32),
                       rng.normal(0, .12, (width, 1)).astype(np.float32),
                       np.zeros(1, np.float32)]

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        z = np.clip((x - self.mean) / self.scale, -8., 8.)
        h = np.tanh(z @ self.params[0] + self.params[1])
        return np.tanh(h @ self.params[2] + self.params[3]).reshape(-1)

    def save(self, path: Path) -> str:
        tmp = path.with_name(path.name + '.tmp.npz')
        np.savez_compressed(tmp, mean=self.mean, scale=self.scale,
                            w1=self.params[0], b1=self.params[1],
                            w2=self.params[2], b2=self.params[3])
        os.replace(tmp, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as z:
            obj = cls(z['w1'].shape[1], 0, z['mean'], z['scale'])
            obj.params = [z[k].copy() for k in ('w1', 'b1', 'w2', 'b2')]
        return obj


def train(policy: Policy, x: np.ndarray, y: np.ndarray, val_x: np.ndarray,
          val_y: np.ndarray, cfg: dict, seed: int) -> dict:
    """Adam with validation-only early stop; never sees development/test labels."""
    rng = np.random.default_rng(seed)
    p = policy.params
    m = [np.zeros_like(v) for v in p]
    v = [np.zeros_like(v) for v in p]
    best = [a.copy() for a in p]
    best_val = float('inf')
    bad = 0
    loss_history = []
    steps = int(cfg['steps_per_generation'])
    every = int(cfg['validation_every'])
    batch_size = int(cfg['batch_size'])
    if len(val_x) > cfg['checkpoint_validation_limit']:
        keep = rng.choice(len(val_x), cfg['checkpoint_validation_limit'], replace=False)
        checkpoint_x, checkpoint_y = val_x[keep], val_y[keep]
    else:
        checkpoint_x, checkpoint_y = val_x, val_y
    vx = np.clip((checkpoint_x - policy.mean) / policy.scale, -8., 8.)
    vy = checkpoint_y.reshape(-1, 1)
    for step in range(1, steps + 1):
        idx = rng.integers(len(x), size=batch_size)
        z = np.clip((x[idx] - policy.mean) / policy.scale, -8., 8.)
        target = y[idx].reshape(-1, 1)
        h = np.tanh(z @ p[0] + p[1])
        prediction = np.tanh(h @ p[2] + p[3])
        diff = prediction - target
        dz2 = 2. * diff * (1. - prediction * prediction) / batch_size
        grads = [None] * 4
        grads[2] = h.T @ dz2
        grads[3] = dz2.sum(axis=0)
        dh = (dz2 @ p[2].T) * (1. - h * h)
        grads[0] = z.T @ dh
        grads[1] = dh.sum(axis=0)
        for j in range(4):
            m[j] = .9 * m[j] + .1 * grads[j]
            v[j] = .999 * v[j] + .001 * grads[j] ** 2
            p[j] -= cfg['learning_rate'] * (m[j] / (1. - .9 ** step)) / (
                np.sqrt(v[j] / (1. - .999 ** step)) + 1e-8)
        if step % every == 0 or step == steps:
            train_loss = float(np.mean(diff ** 2))
            pred_val = np.tanh(np.tanh(vx @ p[0] + p[1]) @ p[2] + p[3])
            val_loss = float(np.mean((pred_val - vy) ** 2))
            loss_history.append(dict(step=step, train_loss=train_loss, validation_loss=val_loss))
            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best = [a.copy() for a in p]
                bad = 0
            else:
                bad += 1
            if bad >= cfg['validation_patience']:
                break
    policy.params = best
    return dict(train_loss=float(np.mean((policy(x) - y) ** 2)),
                validation_loss=float(np.mean((policy(val_x) - val_y) ** 2)),
                optimizer_steps=step, checkpoints=loss_history)

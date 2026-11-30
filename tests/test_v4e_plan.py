"""v4e plan-level offline diagnosis: plan definitions and selectors (no flights)."""
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
os.environ.setdefault('TARGET_RL_CONFIG', 'configs/v4e.yaml')
os.environ.setdefault('TARGET_RL_LIBRARY', 'F8D2000B')


def test_base_plan_is_the_start_rule_and_aim_bias_shifts_the_range_error():
    from target_rl import config, flight as F
    from target_rl import offline_plan as P
    from target_rl.policy import NAMES, initial_action
    st = P.plan_chain(P.BASE)[0]
    ref = dict(kind='pfb', morph=True, **config.load()['start_rule'])
    assert all(st[k] == v for k, v in ref.items())
    f = np.zeros(len(NAMES))
    f[NAMES.index('pred_range_error')] = .06          # predicted 6 km long
    f[3] = .5
    assert F.decode(initial_action(ref, f))[0] == 3   # predicted error above d1
    biased = dict(ref, aim_D_km=12.)                  # aim 12 km further: now 6 km short of the aim point
    assert F.decode(initial_action(biased, f))[0] == 1
    assert len(P.PLANS) == 16 and len({P.plan_name(k) for k in range(16)}) == 16


def test_constant_selector_honours_its_margin():
    from target_rl import offline_plan as P
    f = np.zeros(19)
    sel = dict(kind='const', plan={'0': 3}, gain={'0': .1}, margin=.05)
    assert P.select(sel, f, 0.) == 3
    assert P.select(dict(sel, margin=math.inf), f, 0.) == P.BASE
    assert P.select(dict(kind='base'), f, 300.) == P.BASE

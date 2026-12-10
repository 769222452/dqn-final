import numpy as np
import pytest

from target_rl.v4r.policy_control import fit_policy, U0


def samples():
    data, groups = [], []
    for round_index in range(2):
        for physical in range(8):
            group = f'ld_{80000 + physical}'
            name = f'r{round_index}_{group}_F'
            obs = np.zeros((2, 30))
            obs[:, 0] = physical
            obs[:, 1] = round_index
            obs[1, -6:] = U0
            plans = np.stack((U0, U0))
            data.append((name, obs, plans))
            groups.append(group)
    return data, groups


def test_repeated_scenario_visits_share_one_holdout_group():
    data, groups = samples()
    policy = fit_policy(data, {}, seed=17, scenario_groups=groups,
                        cfg=dict(steps=4, lr=1e-3, batch=8, eval_every=2,
                                 patience=2, l2=1e-5))
    assert policy['n_flights'] == 16
    assert len(policy['holdout_scenarios']) == 2
    assert all(group in set(groups) for group in policy['holdout_scenarios'])
    assert len(policy['fit_cases']) == len(set(policy['fit_cases']))


def test_group_count_mismatch_is_rejected():
    data, groups = samples()
    with pytest.raises(ValueError, match='Scenario groups'):
        fit_policy(data, {}, seed=17, scenario_groups=groups[:-1])

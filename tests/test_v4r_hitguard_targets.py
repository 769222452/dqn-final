"""Regression for the fresh scenario that exhausted target preparation draws."""

import numpy as np
import pytest

from target_rl.v4r import contracts, hitguard, pcinit_early


def test_target_sampling_continues_same_seed_after_old_budget():
    cfg = hitguard.expected_config()
    region = contracts.region(cfg)
    with pytest.raises(RuntimeError, match='seed=34042, stratum=M, draws=200000'):
        contracts._target(34042, 'M', 'target', region, pcinit_early.expected_config())

    target = contracts._target(34042, 'M', 'target', region, cfg)
    polygon = np.asarray(region['region'], float)
    rng = np.random.default_rng([34042, 23, 0, 0])
    accepted_draw = rng.uniform(polygon.min(0), polygon.max(0), size=(211207, 2))[-1]
    assert target.range_km == round(float(accepted_draw[0]), 3)
    assert target.speed_mps == round(float(accepted_draw[1]), 3)
    assert cfg['targets']['v2']['margin'] == pcinit_early.expected_config()['targets']['v2']['margin']

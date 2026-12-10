import json
import unittest
from pathlib import Path

import numpy as np

from convergence import assess
from thermal import batch_digest, rollout, scenario_batch


CFG = json.loads((Path(__file__).parent / 'protocol.json').read_text(encoding='utf-8'))


def records(costs, vals=None, diffs=None):
    vals = vals or [.1] * len(costs)
    diffs = diffs or [.01] * len(costs)
    return [dict(development_cost=c, validation_loss=v,
                 normalized_policy_difference=d)
            for c, v, d in zip(costs, vals, diffs)]


class StoppingTests(unittest.TestCase):
    def evaluate(self, rows, max_gen=30):
        return assess(rows, CFG['convergence'], 8, max_gen)['status']

    def test_sustained_improvement_does_not_stop(self):
        self.assertEqual(self.evaluate(records([2. - .03 * i for i in range(12)])), 'UNSTABLE')

    def test_oscillation_does_not_stop(self):
        self.assertEqual(self.evaluate(records([1. if i % 2 else 1.2 for i in range(12)])), 'UNSTABLE')

    def test_saturation_stops_after_minimum(self):
        self.assertEqual(self.evaluate(records([1.] * 7)), 'INSUFFICIENT_EVIDENCE')
        self.assertEqual(self.evaluate(records([1.] * 8)), 'EMPIRICALLY_STABLE')

    def test_sustained_validation_deterioration_does_not_stop(self):
        self.assertEqual(self.evaluate(records([1.] * 12, [.1 + .01*i for i in range(12)])),
                         'UNSTABLE')

    def test_maximum_is_explicit(self):
        self.assertEqual(self.evaluate(records([2. - .03*i for i in range(30)]), 30),
                         'MAX_GENERATIONS_REACHED')


class BenchmarkTests(unittest.TestCase):
    def test_full_stratification_and_reproducible_hash(self):
        a = scenario_batch(1600, 17, CFG['ranges'], 'train')
        b = scenario_batch(1600, 17, CFG['ranges'], 'train')
        np.testing.assert_array_equal(np.bincount(a['stratum'], minlength=16), np.full(16, 100))
        self.assertEqual(batch_digest(a), batch_digest(b))
        for key, (lo, hi) in CFG['ranges'].items():
            self.assertTrue(np.all((a[key] >= lo) & (a[key] <= hi)))

    def test_teacher_and_baseline_complete(self):
        a = scenario_batch(32, 19, CFG['ranges'], 'test')
        for actor in ('teacher', 'baseline'):
            result = rollout(a, actor, CFG, collect=True)
            self.assertEqual(result['cost'].shape, (32,))
            self.assertEqual(result['states'].shape, (32, 24, 12))
            self.assertTrue(np.isfinite(result['cost']).all())
            self.assertEqual(result['failures'].sum(), 0)


if __name__ == '__main__':
    unittest.main()

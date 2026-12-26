"""Real OPEN manifests and synthetic outcomes. No simulator or test cases are read."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase, skipUnless

from . import contract as t, open_design as grid, return_batch, return_panel as panel, space
from .test_runner import record


def outcomes(points, hits=(), actor='a'*64):
    return [dict(record(p, i in hits, actor), method=t.c.NET, target=p['case']['target_id'])
            for i, p in enumerate(points)]


def fail(row, category):
    row.update(failed=True, hit=False, G=-4., failure_category=category,
               physical_violation=category == 'PHYSICAL_CONSTRAINT_VIOLATION')


@skipUnless(return_batch.OPEN and space.CENTER_ONLY, 'requires OPEN center profile')
class PanelTests(TestCase):
    def setUp(self):
        self.depths = grid.depths()
        self.points = panel.sample(self.depths, 1)

    def test_stratification_and_disjoint_fields_over_the_whole_schedule(self):
        d, prior, registry = self.depths, Counter(grid.PRIOR), set()
        self.assertEqual(panel.N, 12)
        self.assertFalse(panel.SPEC['test_access'])
        for r in range(1, grid.ROUNDS+1):
            if (r-1) % grid.REPEATS == 0:
                block = Counter()
            points = panel.sample(d, r)
            self.assertEqual(points, panel.sample(deepcopy(d), r))
            self.assertEqual(len(points), panel.N)
            tiles = {p['tile'] for p in points}
            self.assertEqual(len(tiles), panel.N)
            self.assertTrue(all(p['split'] == p['case']['split'] == 'screen'
                                and grid.valid_fit(p) for p in points))
            counts = (len(tiles.intersection(d['current'])), len(tiles.intersection(grid.CENTER_TILES)),
                      len(tiles.intersection(d['past'])))
            self.assertEqual(counts, (6, 2, 4) if d['past'] else (8, 4, 0))
            block.update(tiles)
            t.claim(points, registry)
            t.claim(panel.diagnostic(d, r), registry)
            fit = grid.sample(d, r, 'fit', prior=prior)
            groups = dict.fromkeys(grid.active(d), 'existing')
            t.claim(fit + grid.sample(d, r, 'hold', prior=prior)
                    + grid.sample(d, r, 'admit', groups, prior=prior), registry)
            prior.update(p['cell'] for p in fit)
            if r % grid.REPEATS == 0:
                self.assertTrue(set(d['current'] + d['past'][-grid.WIDTH:]) <= block.keys())
                self.assertTrue(set(grid.CENTER) <= {grid.cell(k) for k in block})
                if not d['past']:
                    self.assertTrue(set(grid.CENTER_TILES) <= block.keys())
                if r < grid.ROUNDS:
                    d = grid.frontier(d, {k:dict(hits=0, n=n) for k, n in prior.items()})
        for base in panel.OFFSET.values():
            self.assertGreater(base, max(grid.OFFSET.values()) + grid.REGISTRY_LIMIT)
            self.assertGreater(base, max(s for seeds in t.c.CFG['seeds'].values() for s in seeds))
            self.assertLess(base + (grid.ROUNDS+1)*grid.REGISTRY_LIMIT, 58924101)

    def test_local_diagnostics_are_reproducible_and_do_not_reuse_screen_tasks(self):
        registry = set()
        for suite in range(2):
            cells = []
            for r in range(1, 4):
                points = panel.diagnostic(self.depths, r, suite=suite)
                self.assertEqual(len(points), 4)
                self.assertEqual(points, panel.diagnostic(self.depths, r, n=4, suite=suite))
                self.assertTrue(all(p['split'] == p['case']['split'] == 'diagnostic' for p in points))
                self.assertEqual(sum(p['cell'] in grid.CENTER for p in points), 1)
                cells.extend(p['cell'] for p in points)
                t.claim(points, registry)
                rows = outcomes(points)
                self.assertTrue(panel.assess(points, rows, rows)['passed'])
            self.assertEqual(len(set(cells)), 12)
        for r in range(1, 4):
            t.claim(panel.sample(self.depths, r), registry)
        for args in [dict(n=0), dict(n=True), dict(n=13), dict(suite=-1), dict(suite=167)]:
            with self.assertRaises(ValueError):
                panel.diagnostic(self.depths, 1, **args)
        for r in (True, 0, 5, grid.ROUNDS+1):
            with self.assertRaises(ValueError):
                panel.sample(self.depths, r)
        self.depths['current'].reverse()
        with self.assertRaises(ValueError):
            panel.sample(self.depths, 1)

    def test_rescues_cannot_hide_a_lost_parent_success(self):
        p = self.points
        before, after = outcomes(p, [0, 1]), outcomes(p, [0, 2, 3], 'b'*64)
        decision = panel.assess(p, before, after)
        self.assertFalse(decision['passed'])
        self.assertEqual(decision['reasons'], ['PARENT_HIT_LOSS'])
        self.assertEqual(decision['plan_digest'], t.digest(p))
        self.assertEqual(decision['lost_ids'], [p[1]['case']['case_id']])
        self.assertEqual(decision['rescued_ids'], [p[i]['case']['case_id'] for i in [2, 3]])
        self.assertEqual((decision['lost'], decision['rescued']), (1, 2))
        self.assertGreater(decision['candidate_metrics']['mean_G'], decision['parent_metrics']['mean_G'])
        self.assertIn('HIT_REGRESSION', panel.assess(p, after, before)['reasons'])
        self.assertTrue(panel.assess(p, before, before)['passed'])
        self.assertTrue(panel.assess(p, before, outcomes(p, [0, 1, 4]))['passed'])
        weaker = deepcopy(before)
        weaker[2]['G'] -= .01
        self.assertEqual(panel.assess(p, before, weaker)['reasons'], ['RETURN_REGRESSION'])

    def test_relocated_failure_or_refusal_is_a_new_event(self):
        p = self.points
        for category in ('PHYSICAL_CONSTRAINT_VIOLATION', 'CERTIFICATION_REJECTED',
                         'EXECUTION_REJECTED', 'AERODYNAMIC_MODEL_DOMAIN_EXIT'):
            before, after = outcomes(p), outcomes(p)
            fail(before[0], category)
            fail(after[1], category)
            decision = panel.assess(p, before, after)
            self.assertEqual(decision['candidate_metrics'], decision['parent_metrics'])
            self.assertIn('INTERRUPT_REGRESSION', decision['reasons'])
            self.assertIn('NEW_PHYSICAL_EVENT' if category == 'PHYSICAL_CONSTRAINT_VIOLATION'
                          else category, decision['reasons'])
            self.assertTrue(panel.assess(p, before, before)['passed'])
            self.assertTrue(panel.assess(p, before, outcomes(p))['passed'])
        fail(before[1], 'EXECUTION_REJECTED')
        fail(after[0], 'EXECUTION_REJECTED')
        self.assertFalse(panel.assess(p, before, after)['passed'])

    def test_strict_manifest_and_ordered_actor_binding(self):
        p, a = self.points, outcomes(self.points)
        for points, x, y in [(p, a, a[:-1]), (p[:-1], a[:-1], a[:-1]), (p, a[::-1], a),
                             (p, a, a[::-1]), (p[::-1], a[::-1], a[::-1]),
                             (p[:-1]+p[:1], a[:-1]+a[:1], a[:-1]+a[:1])]:
            with self.assertRaises(ValueError):
                panel.assess(points, x, y)
        for changes in (dict(seed=1), dict(scenario_id='wrong'), dict(target_speed_mps=0.),
                        dict(target_range_km=0.), dict(target='wrong'), dict(level='L1'),
                        dict(controller={'policy_sha256':'b'*64}), dict(method=t.c.LABEL),
                        dict(controller={'policy_sha256':'a'*64, 'teacher_sha256':'c'*64}),
                        dict(hit=1), dict(G=float('nan')), dict(failed=True), dict(physical_violation=True),
                        dict(min_margin=float('inf')), dict(n_switches=-1),
                        dict(failure_category='NUMERICAL_FAILURE', failed=True)):
            bad = [*a[:-1], dict(a[-1], **changes)]
            with self.assertRaises(ValueError):
                panel.assess(p, a, bad)
        for name in ('fit', 'hold', 'admit'):
            foreign = deepcopy(p)
            for item in foreign:
                item['split'] = item['case']['split'] = name
            with self.assertRaises(ValueError):
                panel.assess(foreign, a, a)

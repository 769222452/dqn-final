"""Synthetic fixtures only. No simulator or archived flight is imported."""
from copy import deepcopy
import unittest

from experiments.v4r.paired_review_20261215.trace import validate_trace


CFG = {
    'mission': {'duration_s': 1200., 'decision_s': 12., 'initial_state': [0., 0., 0., 0.]},
    'execution': {'update_s': 3., 'morph': {'transition_s': 8.}},
    'actions': {'cl_clip': [-.01, .12], 'cl_levels': [-.005, -.0025, 0., .0025, .005],
                'morph_levels': [0., .2, .4, .6, .8, 1.]},
    'predictor_corrector': {'cycle_s': 48., 'strong_phases_s': [400., 800.], 'r_bounds': [.3, .95]},
    'aero': {'active': 'F8D2000B', 'libraries': {'F8D2000B': {'fixed_geometry': 'F8D_01351'}}},
}
DOMAIN = 'OUT_OF_DOMAIN:DomainExit'


def sample(method='morph', reason='END', committed=400, refused=False):
    fixed = method == 'fixed'
    attempts = committed + int(refused)
    kind = 'dagger_fixed_s17' if fixed else 'mbrl_policy'
    plans = [[t, [.8]*3 + ([0.]*3 if fixed else [.1, .4, .6])] for t in range(0, 3*attempts, 48)]
    ctrl = dict(kind=kind, cycles=len(plans))
    if fixed:
        ctrl.update(morph=False, geometry='F8D_01351')
    # First request is an exact .1 tie. The lower level (zero) wins.
    # A morph flight starts one switch at t=0 even with this zero request.
    steps = []
    for i in range(attempts):
        t, end = 3*i, 3*min(i+1, committed)
        w = 0. if fixed or t < 408 else (.4 if t < 804 else .6)
        switched = not fixed and end > 0
        source = 1263 if switched and end >= 9 else 1262
        target = 1263 if switched else 1262
        minimum = 1e9 if end == 0 else .5
        steps.append([t, end, 30000., 1400., 0., 1000.*end, .04, w, source, target,
                      int(switched), minimum, None])
    steps[-1][-1] = reason
    category = {'END': 'COMPLETED_MISS', DOMAIN: 'AERODYNAMIC_MODEL_DOMAIN_EXIT',
                'NOT_CERTIFIED': 'CERTIFICATION_REJECTED', 'EXECUTION_REFUSED:test': 'EXECUTION_REJECTED',
                'TRUTH_VIOLATION': 'PHYSICAL_CONSTRAINT_VIOLATION'}[reason]
    channels = {'sample': committed} if committed else {}
    stats = dict(attempted_steps=attempts, committed_steps=committed, channels=channels.copy())
    row = dict(method=kind, controller=ctrl, reason=reason, failure_category=category, hit=False,
               failed=reason != 'END', feasible=reason == 'END', t_end=3*committed,
               channels=channels, evidence_stats=stats, h_end=steps[-1][2], V_end=steps[-1][3],
               range_km=steps[-1][5]/1000, n_switches=steps[-1][10], min_margin=steps[-1][11])
    return dict(start_index=1262, labels=[], row=row, plans=plans, steps=steps)


class WidePairTraceTests(unittest.TestCase):
    def test_quantization_phase_clock_and_no_mutation(self):
        flight = sample()
        original = deepcopy(flight)
        self.assertEqual(validate_trace(flight, 'morph', CFG),
                         dict(positive_request_s=792., zero_level_switches=1,
                              committed_steps=400, attempted_steps=400))
        self.assertEqual(flight, original)
        # The second phase starts inside the 396–408 s held request.
        flight['steps'][134][7] = .4
        with self.assertRaises(ValueError):
            validate_trace(flight, 'morph', CFG)

    def test_fixed_lock_and_actor(self):
        flight = sample('fixed')
        self.assertEqual(validate_trace(flight, 'fixed', CFG)['zero_level_switches'], 0)
        with self.assertRaises(ValueError):
            validate_trace(flight, 'morph', CFG)
        self.reject_edits(flight, 'fixed', [
            (('steps', 1, 9), 1263), (('steps', 0, 7), .2), (('plans', 0, 1, 3), .001),
            (('start_index',), 0), (('row', 'controller', 'morph'), True),
            (('row', 'controller', 'geometry'), 'other'),
        ])

    def test_uncommitted_attempt_at_cycle_boundary(self):
        # A new request and a new plan can be logged with no new state.
        for reason in ('NOT_CERTIFIED', 'EXECUTION_REFUSED:test', DOMAIN):
            with self.subTest(reason=reason):
                f = sample(reason=reason, committed=16, refused=True)
                f['plans'][1][1][3] = .2
                f['steps'][-1][7] = .2
                self.assertEqual(validate_trace(f, 'morph', CFG),
                                 dict(positive_request_s=0., zero_level_switches=1,
                                      committed_steps=16, attempted_steps=17))
                self.reject_edits(f, 'morph', [
                    (('steps', -1, 1), 51), (('steps', -1, 4), .1),
                    (('steps', -1, 9), 17), (('plans',), f['plans'][:1]),
                    (('row', 'evidence_stats', 'committed_steps'), 17),
                ])

    def test_terminal_variants(self):
        for reason, n, refused in [(DOMAIN, 0, True), (DOMAIN, 16, False), ('TRUTH_VIOLATION', 16, False)]:
            with self.subTest(reason=reason, committed=n):
                f = sample(reason=reason, committed=n, refused=refused)
                if reason == 'TRUTH_VIOLATION':
                    f['steps'][-1][11] = f['row']['min_margin'] = -.1
                self.assertEqual(validate_trace(f, 'morph', CFG)['committed_steps'], n)
        for reason, refused in [('END', False), ('NOT_CERTIFIED', False), ('TRUTH_VIOLATION', True)]:
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                validate_trace(sample(reason=reason, committed=16, refused=refused), 'morph', CFG)
        f = sample(reason='TRUTH_VIOLATION', committed=4)
        with self.assertRaises(ValueError):
            validate_trace(f, 'morph', CFG)
        f['steps'][-2][11] = f['steps'][-1][11] = f['row']['min_margin'] = -.1
        with self.assertRaises(ValueError):
            validate_trace(f, 'morph', CFG)

    def test_held_request_and_clipped_increments(self):
        f = sample(reason=DOMAIN, committed=12)
        for step in f['steps'][:4]:
            step[6] = .118
        for step in f['steps'][4:]:
            step[6] = .12
        validate_trace(f, 'morph', CFG)
        for step in f['steps'][4:8]:
            step[6] = .117
        with self.assertRaises(ValueError):
            validate_trace(f, 'morph', CFG)

    def test_corrupt_trace_and_plans(self):
        f = sample(reason=DOMAIN, committed=20)
        self.reject_edits(f, 'morph', [
            (('steps', 0, 8), .5), (('steps', 0, 9), 2091), (('steps', 1, 8), 1263),
            (('steps', 1, 9), 17), (('steps', 2, 8), 1262), (('steps', 1, 10), -1),
            (('steps', 2, 10), True), (('steps', 1, 11), .6), (('steps', 1, 12), 'END'),
            (('steps', 0, 0), False), (('steps', 1, 6), .045), (('steps', 1, 7), .2),
            (('steps', 4, 6), .14), (('steps', 4, 7), .3), (('steps', 4, 7), .4),
            (('steps', -1, 2), 0.), (('steps', -1, 5), 0.), (('steps', 8, 4), float('nan')),
            (('plans', 1, 0), 47), (('plans', 0, 1, 0), 2.), (('plans', 1, 1, 0), .70),
            (('plans', 0, 1, 5), float('inf')), (('plans', 0, 1, 5), False),
            (('row', 'h_end'), None), (('row', 'channels', 'sample'), 19),
            (('row', 'n_switches'), 2), (('row', 'controller', 'cycles'), 1),
            (('row', 't_end'), 61), (('row', 'evidence_stats', 'attempted_steps'), 19),
            (('labels',), [0]), (('plans',), None), (('steps', 0), []),
        ])

    def reject_edits(self, flight, method, edits):
        for path, value in edits:
            with self.subTest(path=path, value=value):
                changed = deepcopy(flight)
                destination = changed
                for key in path[:-1]:
                    destination = destination[key]
                destination[path[-1]] = value
                with self.assertRaises(ValueError):
                    validate_trace(changed, method, CFG)

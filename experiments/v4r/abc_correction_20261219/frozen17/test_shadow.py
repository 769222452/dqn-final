"""Secondary protocol tests without simulation."""
from copy import deepcopy
from unittest import TestCase
from . import shadow, selector, crossfit_audit


class Diagnostics(TestCase):
    def test_shadow_never_overwrites_primary(self):
        src={'thresholds':{'network':None,'ridge':None,'direction':.10},
             'model':{'weights':[3.]},'sha256':'test','gate':selector.GATE}
        reference=deepcopy(src)
        proposal={'thresholds':dict.fromkeys(selector.METHODS,0.),'parent':'test','role':'diagnostic'}
        alt=shadow.policy_for_shadow(src,proposal)
        self.assertEqual(reference,src)
        self.assertEqual(src['model'],alt['model'])
        self.assertNotEqual(alt['sha256'],src['sha256'])
        self.assertNotEqual(alt['thresholds'],src['thresholds'])
        with self.assertRaises(ValueError):
            shadow.policy_for_shadow(src,dict(proposal,parent='other'))

    def test_diagnostic_ties(self):
        self.assertEqual(crossfit_audit.concordance([(1,0),(0,0),(0,2)]),.5)
        self.assertIsNone(crossfit_audit.concordance([]))

    def test_rank_does_not_compare_different_targets(self):
        base=dict(scene=1,eligible=True,support=3,initial_hit=True,adv=0.,value=.5,loss=False,
                  risk=.1,rescue=False,top=True)
        rows=[base,dict(base,scene=2,value=1.,adv=2.)]
        self.assertEqual(crossfit_audit.stats(rows)['rank_pairs'],0)
        rows.append(dict(base,value=.1,adv=-1.,top=False,loss=True,risk=.4))
        stats=crossfit_audit.stats(rows)
        self.assertEqual(stats['rank_pairs'],1)
        self.assertEqual(stats['risk_concordance'],1.)
        self.assertEqual(stats['concordance'],1.)

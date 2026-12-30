from copy import deepcopy
import unittest
from unittest.mock import patch

import factor55 as f


class DevFactors(unittest.TestCase):
    def setUp(self):
        m={'spec':{'physics':23},'heads':{'12':[2.]},'scope':'wide','algorithm':'increment'}
        self.a={'controller':m,'spec':m['spec'],'mode':'defer','early':[]}
        self.b={'controller':dict(m,heads={'12':[1.]}),'cut':0.,'early':[]}

    def test_reconstruct_and_swap(self):
        a,b=self.a,self.b
        self.assertEqual(f.variant(a,b,'h460','light'),a)
        self.assertEqual(f.variant(a,b,'h868','later'),b)
        direct=f.variant(a,b,'h460','now')
        self.assertIsNone(direct['cut'])
        self.assertEqual(direct['controller'],a['controller'])
        direct['controller']['heads']['12'][0]=7.
        self.assertEqual(a['controller']['heads']['12'],[2.])
        self.assertEqual(f.variant(a,b,'h868','light')['controller'],b['controller'])

    def test_other_changes_forbidden(self):
        for field,val in [('scope','local'),('spec',{}),('algorithm','rule')]:
            replacement=deepcopy(self.b)
            replacement['controller'][field]=val
            with self.assertRaises(ValueError):f.variant(self.a,replacement,'h868','light')
        with self.assertRaises(ValueError):f.variant(self.a,self.b,'h123','now')
        with self.assertRaises(ValueError):f.variant(self.a,self.b,'h460','future')

    def test_no_holdout(self):
        for g in ('confirm','focus_confirm','archive','fresh_fit'):
            with self.assertRaises(ValueError):f.source(g)
            with self.assertRaises(ValueError):f.launch('uid',dict(group=g,task={},head='h460',mode='now'),{})
        with self.assertRaises(ValueError):f.slot({'seed':'1'},'h460','light')

    @patch.object(f,'actor',return_value=None)
    def test_trigger_time(self,actor):
        for arm,valid in [([('catch_later',12),('catch',12)],True),
                          ([('catch_later',13),('catch',12)],False),
                          ([('catch_later',12),('bound',12)],False)]:
            with patch.object(f.replay35,'rollout_key',side_effect=arm):
                if valid:self.assertTrue(f.trigger('h460',{}))
                else:
                    with self.assertRaises(ValueError):f.trigger('h460',{})
        with patch.object(f.replay35,'rollout_key',return_value=('soft',19)):
            self.assertFalse(f.trigger('h460',{}))

    def test_pair_validation(self):
        x=dict(seed='0',head='x',timing='now',hit=0,G=-1.,time=1200.,violation=0)
        y=dict(x,hit=1,G=1.,timing='later')
        data=[x,y,dict(y,seed='1',timing='now'),dict(x,seed='1',timing='later')]
        z=f.contrast(data,'x_now','x_later')
        self.assertEqual((z['gain'],z['loss'],z['net'],z['mean_return_gain']),(1,1,0,0))
        for v in (data[:-1],data+[y],[x,dict(y,G=float('nan'))],[]):
            with self.assertRaises(ValueError):f.contrast(v,'x_now','x_later')

import unittest
from bench import *
import tiers39,levelstudy39
from learn34 import at

class Tie(unittest.TestCase):
    def test_endpoint(self):
        w=.4-.3
        self.assertGreater(w,.1)
        self.assertEqual(tiers39.tier(w),0)
        self.assertEqual(tiers39.level(w),1)
        self.assertEqual(tiers39.tier(.1001),1)
        self.assertIsNot(tiers39.reference().__globals__,tiers39.energy35.command.__globals__)
        self.assertIs(tiers39.energy35.command.__globals__['level'],tiers39.level)
    def test_invalid_execution(self):
        q=dict(data=dict(requests=[dict(continuous_w=.4-.3,requested_w=.2)]))
        with self.assertRaises(ValueError):
            tiers39.check_row('joint',q,None,None)
    def test_no_dev_usage(self):
        for group in ('archive','confirm','focus_confirm','development','focus_dev'):
            with self.assertRaises(ValueError):levelstudy39.register(group)
    @unittest.skipUnless((D/'runs/energy_historical/seal.json').exists(),'needs energy panel')
    def test_real_tie(self):
        m=levelstudy39.auxiliary('historical')
        uid,r=verified('energy_historical')
        for k,v in sorted(r.items()):
            u=unpack(uid,k,v['sha'])
            for name,a in u['trials'].items():
                if a is None or name=='joint':continue
                old=tiers39.energy35.program(name,m)
                new=levelstudy39.replaced(name,m)
                for q in a['decisions'][17:]:
                    p=at(dict(q,action=q['base']))
                    base,evt=old([],p)
                    alt,new_evt=new([],p)
                    self.assertEqual(list(base),q['action'])
                    self.assertEqual(new_evt,evt)
                    if list(base)!=list(alt):
                        self.assertTrue(any(tiers39.tier(i)!=tiers39.level(i)
                            for i in (p.lower[5],p.upper[5],p.student[5])))
                        return
        self.fail('No recorded proposal difference found')
if __name__=='__main__':unittest.main()

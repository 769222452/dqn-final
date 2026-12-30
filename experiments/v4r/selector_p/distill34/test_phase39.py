from bench import *
import unittest, phase39, student34
from learn34 import at
from types import SimpleNamespace
from unittest.mock import patch

class Phase(unittest.TestCase):
    def test_exposure(self):
        p=SimpleNamespace(tick=3,obs=None)
        with patch.object(phase39,'variables',return_value=(60.,.70,1056.)):
            self.assertTrue(phase39.eligible(p))
        for k,a in ((60.001,.69),(55.,.7001)):
            with patch.object(phase39,'variables',return_value=(k,a,1056.)):
                self.assertFalse(phase39.eligible(p))
        with self.assertRaises(ValueError):phase39.design('development')
    def test_clock(self):
        aux=phase39.improve37.material()
        uid,db=verified('rescue_fit')
        for key in ['58122250_I','58130166_I']:
            u=unpack(uid,key,db[key]['sha'])
            for a in phase39.ARMS:
                fn=phase39.program(a,aux)
                for t in u['decisions'][1:]:
                    p=at(t);v,arm=student34.choice(fn,[],p)
                    self.assertEqual(arm,None if p.tick<3 else a)
                    if p.tick<3 or p.tick in (9,10,11) or p.tick>=12 and a.endswith('_alone'):
                        self.assertEqual(v,p.student)
                    if p.tick<9:
                        self.assertTrue(all(v[j]==p.student[j]for j in (1,2,4,5)))
                    if a.startswith('reduce')and p.tick<6:self.assertEqual(v,p.student)
    def test_overlap(self):
        for g,n in (('historical',9),('rescue_fit',39)):
            p=phase39.design(g)
            self.assertEqual(p,json.loads(enc(p)))
            self.assertEqual(len(p['tasks']),n)
            self.assertTrue(all(a==list(phase39.ARMS)for a in p['programs'].values()))
if __name__=='__main__':unittest.main()

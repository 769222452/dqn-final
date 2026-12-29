from bench import *
import unittest
import improve37 as R, coast37 as C, population
from learn34 import at
from student34 import choice

@unittest.skipUnless((D/'fit37/coast.json').is_file(),'coasting diagnostic not fitted')
class Ramp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group=R.coverage('historical')
        cls.spec=R.material()
        cls.uid,cls.db=verified('historical')
    def test_earlier_protection(self):
        self.assertEqual(len(self.group),13)
        self.assertEqual(sum(self.db[x['seed']+'_I']['hit']for x in self.group),7)
        for k in population.DEVELOP+population.TEST:
            with self.assertRaises(ValueError):R.coverage(k)
    def test_repeat(self):
        for x in self.group:
            key=x['seed']+'_I'
            u=unpack(self.uid,key,self.db[key]['sha'])
            for key in R.ARMS:
                act=R.program(key,self.spec)
                hist=[]
                for j in (11,12,13,16,17,20,23,24):
                    p=at(u['decisions'][j])
                    y,evt=choice(act,hist,p)
                    self.assertEqual(evt,None if j<12 else key)
                    self.assertEqual((y,evt),choice(act,hist,p))
                    hist.append((p,y,evt))
    def test_excluded_state(self):
        excluded=next(k for k,r in self.db.items() if k.endswith('_I') and k[:-2] not in {x['seed']for x in self.group})
        point=at(unpack(self.uid,excluded,self.db[excluded]['sha'])['decisions'][12])
        self.assertFalse(R.eligible(point))
        for k in R.ARMS:
            with self.assertRaises(ValueError):choice(R.program(k,self.spec),[],point)
    def test_kinematic_reconstruction(self):
        uid,rows=C.training()
        self.assertEqual(len(rows),23*12)
        for x in rows:
            from response34 import variables
            d,a,t=variables(x['o'])
            self.assertAlmostEqual(x['truth'][0],d+(a-x['y'][1])*t*t/2000.)
            self.assertAlmostEqual(x['truth'][1],(a-x['y'][0])*t)
            o=list(x['o'])
            for k in (4,5,11,12,13,14):o[k]+=3.2
            self.assertTrue(np.array_equal(C.vec(o),x['x']))
            self.assertTrue(np.allclose(C.base(o),x['b']))
if __name__=='__main__':unittest.main()

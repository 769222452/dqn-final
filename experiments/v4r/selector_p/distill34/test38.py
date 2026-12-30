from bench import *
from learn34 import at
from student34 import choice
import improve38 as M, bank37, unittest

class Memory(unittest.TestCase):
    def test_six_levels(self):
        for i in range(5):
            self.assertEqual(M.tier(.2*i+.1),i)
            self.assertEqual(M.tier(.2*i+.1+2.e-12),i+1)
            self.assertEqual(M.tier(.2*i+.1+2.e-13),i)
        p=type('P',(),dict(lower=(0.,)*6,upper=(1.,)*6))
        for x in np.linspace(0.,1.,1001):
            self.assertEqual(M.tier(x),M.tier(M.interior(p,x,True)))
    def test_different_legal_sets(self):
        from types import SimpleNamespace
        def point(w):return SimpleNamespace(lower=(0.,)*5+(max(0.,w-.3),),upper=(1.,)*5+(min(1.,w+.3),))
        self.assertEqual(M.tier(.08),M.tier(0.))
        self.assertEqual({k for k,v in M.options(point(0.))},{0,1})
        self.assertEqual({k for k,v in M.options(point(.08))},{0,1,2})
    @unittest.skipUnless((D/'fit35/response.json').exists(),'missing auxiliary model')
    def test_coverage(self):
        v=M.coverage('historical')
        self.assertEqual(len(v),46)
        uid,r=verified('historical')
        self.assertEqual(sum(r[x['seed']+'_I']['hit']for x in v),14)
        aux=M.material()
        for x in v:
            k=x['seed']+'_I';u=unpack(uid,k,r[k]['sha'])
            history=[]
            for j in range(14,25):
                p=at(u['decisions'][j])
                answers={}
                for arm in M.ARMS:
                    a,e=choice(M.program(arm,aux),history,p)
                    self.assertEqual(e,arm if j>=15 else None)
                    answers[arm]=a
                for i in (0,1,2,3,4):self.assertEqual(answers['centered'][i],answers['prepared'][i])
                self.assertEqual(M.tier(answers['centered'][5]),M.tier(answers['prepared'][5]))
                history.append((p,p.student,None))
        for k in ('archive','focus_dev','confirm'):
            with self.assertRaises(ValueError):M.coverage(k)
    def test_legal_lookup(self):
        self.assertEqual(bank37.where('urgent','historical'),'memory_historical')
        self.assertEqual(bank37.where('ramp','historical'),'ramp_historical')
        self.assertEqual(bank37.where('reserve','historical'),'early_historical')
        self.assertEqual(bank37.where('trim','historical'),'energy_historical')
if __name__=='__main__':unittest.main()

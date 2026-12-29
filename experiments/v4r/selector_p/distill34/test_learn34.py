import unittest
from bench import *
import learn34 as l
import screen34 as s
from student34 import first_change
from copy import deepcopy

def example(n,good):
    b=dict(seed=str(n),tile='g'+str(n%10),d=7. if good else 0.,v=0.,G=-.5 if good else 1.,hit=int(not good),time=1200.,violation=0)
    x=np.zeros(26)
    x[0]=1. if good else -1.
    x[2]=(n%10)/20.
    trial=dict(status='MEASURED',recovered=int(good),lost=int(not good),new_violation=0,violation=0,d=0. if good else 7.,v=0.,time=1200.,
               G=1. if good else -.5,hit=int(good),adv=1.5 if good else -1.5)
    return dict(seed=str(n),tile=b['tile'],run='fake',obs={17:x.tolist()},base=b,trials={'balance':trial})
class Gate(unittest.TestCase):
    def setUp(self):
        self.rows=[example(n,n%2==0)for n in range(100)]
    def test_direction(self):
        m=l.train(self.rows,['balance'])['17']
        for r in self.rows[:4]:
            y=l.scores(m,np.array(r['obs'][17]))
            self.assertEqual(l.select(y,l.settings()['return']),'balance' if int(r['seed'])%2==0 else None)
    def test_no_approximate_label(self):
        for r in self.rows[:8]:
            r['trials']['balance'].update(status='UNCHANGED',adv=None)
        self.assertEqual(len(l.train(self.rows,['balance'])['17']['X']),92)
        for r in self.rows:r['trials'].clear()
        self.assertEqual(l.train(self.rows,['balance']),{})
    def test_duplicate(self):
        with self.assertRaises(ValueError):l.train(self.rows+self.rows[:1],['balance'])
    def test_whole_grid_oof(self):
        out=s.evaluate(self.rows,['balance'],l.settings())
        self.assertEqual(len(out),len(self.rows)*4)
        for i in range(10):
            folds={r['fold']for r in out if r['tile']=='g'+str(i)}
            self.assertEqual(len(folds),1)
    def test_gt_and_teacher_outcomes_not_observations(self):
        r=self.rows[0]
        model=l.train(self.rows,['balance'])
        for row in self.rows:
            row['T']=dict(hit=0,G=-6.)
            row['base']['truth']='hidden'
        self.assertEqual(digest(l.train(self.rows,['balance'])),digest(model))
    def test_timing(self):
        uid,rs=verified('smoke')
        r=next(v for v in rs.values()if v['method']=='I')
        u=unpack(uid,r['key'],r['sha'])
        for j in range(2,25):
            baseline=l.features(l.at(u['decisions'][j]),l.at(u['decisions'][j-1]))
            self.assertEqual(baseline.shape,l.scale().shape)
        # Hidden state affects verification but cannot change the gate.
        q=deepcopy(u['decisions'][17]);p=u['decisions'][16]
        before=l.features(l.at(q),l.at(p))
        q.update(state_sha256='hidden',seed=17,future_peak=2.)
        self.assertTrue(np.array_equal(l.features(l.at(q),l.at(p)),before))
    def test_changed_state_is_distinct(self):
        uid,rs=verified('smoke')
        r=next(v for v in rs.values()if v['method']=='I')
        u=unpack(uid,r['key'],r['sha'])
        z=deepcopy(u)
        z['decisions'][19]['action'][5]+=.01
        z['data']['plans'][19][1][5]+=.01
        m=first_change(u,z)
        self.assertEqual(m['plan_s'],912)
        self.assertEqual(m['adv'],0.)
        self.assertIsNone(m['execute_s'])
if __name__=='__main__':unittest.main()

"""Guard against fold leakage, unmeasured choices and brittle acceptance."""
import unittest

from early75 import decide, eligible, evaluate, neighborhood, parent_key, status, training


def outcome(h,g=None,fail=0):
    return dict(hit=h,G=h if g is None else g,unsafe=fail,early=fail,reject=0)


def ref(points=8):
    return [dict(tile=f'cell{i}',obs=[float(i),2.],outcomes={'b':outcome(int(i<2)),'a':outcome(int(i<2))},
                 ref=outcome(0))for i in range(points)]


class Early(unittest.TestCase):
    def test_audit(self):
        with self.assertRaises(ValueError):status(outcome(1,fail=1))
        with self.assertRaises(ValueError):status(outcome(0,float('nan')))
        self.assertEqual(status(outcome(0,g=-4,fail=1))['hit'],0)

    def test_folds(self):
        self.assertEqual(parent_key(3,2),'2-3')
        self.assertEqual(parent_key(2,3),'2-3')
        self.assertEqual(parent_key(4,4),'4')
        tr={'a':dict(fold=0,tile='x'),'b':dict(fold=1,tile='y')}
        sample=dict(obs=[0.]*30,actions={str(i):outcome(1)for i in range(6)})
        arms={'a':dict(phase=sample),'b':dict(phase=sample)}
        parents={('b','0-1'):outcome(0)}
        out=training(tr,parents,arms,0,'phase')
        self.assertEqual([r['tile']for r in out],['y'])
        tr['b']['tile']='x'
        with self.assertRaises(ValueError):training(tr,parents,arms,0,'phase')

    def test_nearest(self):
        tr=ref()
        tr.append(dict(tr[0],obs=[.2,2.]))
        r=neighborhood(tr,[.2,50.])
        self.assertEqual(len(r),7)
        self.assertEqual(len({v['tile']for v in r}),7)
        self.assertEqual(r[0]['obs'],[.2,2.])
        self.assertEqual(neighborhood(ref(6),[0.,1.]),[])
        self.assertEqual(neighborhood([tr[1]]*7,[0.,1.]),[])

    def test_paired_reward(self):
        r=ref(7)
        self.assertEqual(evaluate(r,True)['arm'],'a')
        r[2]['ref']=outcome(1)
        self.assertIsNone(evaluate(r,True))
        self.assertGreater(evaluate(r,False)['estimate'],0.)
        r[2]['ref']=outcome(0)
        r[2]['outcomes']['a']=outcome(0,0.,1)
        self.assertEqual(evaluate(r,True)['arm'],'b')
        r[0]['outcomes']['b']=outcome(0)
        self.assertIsNone(evaluate(r,True))

    def test_no_future_state(self):
        bag={'phase':ref(),'advance':ref()}
        current={'phase':{'obs':[0.,2.]},'advance':{}}
        f,obj=decide(bag,current,'protected')
        self.assertEqual((f,obj['arm']),('phase','a'))
        self.assertEqual(decide(bag,{},'protected')[0],'J')
        self.assertEqual(decide(bag,{'advance':current['phase']},'local')[0],'advance')

    def test_gate(self):
        ok=dict(mode='protected',group='all',net=1,delta_G=.1,old_gained=1,old_lost=0,new_bad=0,positive_folds=2)
        self.assertTrue(eligible(ok))
        for k,v in [('mode','global'),('group','fold_0'),('net',-1),('delta_G',-.01),
                    ('old_gained',0),('old_lost',1),('new_bad',1),('positive_folds',1)]:
            self.assertFalse(eligible(dict(ok,**{k:v})))

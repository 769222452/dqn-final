import unittest,math
import lower65 as m


class CalibrationTests(unittest.TestCase):
    def test_ranks(self):
        self.assertTrue(math.isinf(m.debit(list(range(18)))))
        self.assertEqual(m.debit(list(range(19))),18)
        self.assertEqual(m.debit(list(range(99))),94)
        with self.assertRaises(ValueError):m.debit([math.nan])

    def test_partition(self):
        a=[[{'tile':str(i)}] for i in range(5)]
        tr,ca,te=m.parts(a,4)
        self.assertEqual((len(tr),ca,te),(3,a[0],a[4]))
        with self.assertRaises(ValueError):m.parts(a+[a[0]],0)

    def test_unknown_and_nontrigger(self):
        x=dict(prediction=None,M_J=.01)
        self.assertFalse(m.adjust(x,.1)['lower05'])
        x['prediction']=.09
        r=m.adjust(x,.055)
        self.assertEqual((r['mean05'],r['lower05'],r['lower00'],r['under']),(0,1,0,1))
        self.assertTrue(m.adjust(x,math.inf)['unbounded'])


if __name__=='__main__':unittest.main()

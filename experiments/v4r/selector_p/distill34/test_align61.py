import unittest
import align61 as a


def fixture():
    return dict(base=dict(hit=0,G=.1),reference={},menu={12:['catch']},criteria={12:dict(v=0.)},
        trials={'catch':dict(status='MEASURED',hit=0,G=.6,adv=.6-.1),
                'catch_later':dict(status='MEASURED',hit=1,G=1.,adv=1.-.1)})


class Alignment(unittest.TestCase):
    def test_uses_measured_dispatch_does_not_overwrite_raw(self):
        r=fixture();s=a.align(r)
        self.assertEqual(s['trials']['catch']['G'],1.)
        self.assertEqual(r['trials']['catch']['G'],.6)
        r['criteria'][12]['v']=-.00001
        self.assertIs(a.align(r),r)

    def test_noop_not_imputed(self):
        r=fixture()
        r['trials']['catch_later']=dict(status='UNCHANGED',G=.1,hit=0,adv=None)
        self.assertIsNone(a.align(r)['trials']['catch']['adv'])

    def test_invalid_reference_missing_or_wrong_outcome(self):
        for mode in ('incorrect','unobserved','reference'):
            r=fixture()
            if mode=='incorrect':r['trials']['catch_later']['adv']=0.
            if mode=='unobserved':r['trials']['catch_later']['status']='NOT_REACHED'
            if mode=='reference':r['reference'][12]='catch'
            with self.assertRaises(ValueError):a.align(r)


if __name__=='__main__':unittest.main()

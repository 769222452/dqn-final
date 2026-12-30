import unittest
import shortage68 as q

def sample():
    r=dict(seed='a',T_hit='0',I_hit='0',J_hit='0',direction='long_fast',target_mps='1500',
           class_name='none_succeeded',pair='00',physical_s='')
    for a in 'ITJ':
        for n,value in dict(reason='COMPLETED_MISS',d='-10',v='-26',time='1200',violation='0',mode='short_slow').items():
            r[a+'_'+n]=value
    return r


class Retrospective(unittest.TestCase):
    def test_breakdown(self):
        x=q.verify(sample())
        self.assertTrue(q.short(x,5,10))
        self.assertFalse(q.short(x,10,9999))
        d=q.pack('all','high',[x])
        self.assertEqual(d['still_all_missed'],1)
        self.assertEqual(d['slow_J'],1)
        self.assertEqual(d['short_J'],1)
        with self.assertRaises(ValueError):q.pack('all','all',[x,x])

    def test_early_not_end(self):
        x=sample()
        x.update(I_reason='PHYSICAL_CONSTRAINT_VIOLATION',I_time='900',I_d='-210',
                 I_mode='PHYSICAL_CONSTRAINT_VIOLATION',I_violation='1')
        self.assertFalse(q.short(q.verify(x),10,float('inf')))

    def test_contradictions(self):
        for d in (dict(J_hit='1'),dict(target_mps='1499.999'),dict(T_v='nan'),dict(I_time='1160'),
                  dict(I_mode='slow'),dict(J_d='-5'),dict(pair='10'),dict(class_name='covered')):
            with self.assertRaises(ValueError):q.verify(dict(sample(),**d))


if __name__=='__main__':unittest.main()

import unittest
import contrast53 as c

class LateEffects(unittest.TestCase):
    def fixture(self):
        return dict(seed='1',tile='A',group='historical',I=1,T=1,
               **{n:dict(arm='I',tick=0,hit=1,violation=0,reason='COMPLETED_HIT',G=1.,end=1200.)for n in c.PARENTS})

    def test_illegal_early(self):
        z=self.fixture()
        z['prior768'].update(arm='light',tick=624)
        with self.assertRaises(ValueError):c.verify(z)

    def test_invalid_late_override(self):
        z=self.fixture()
        for k in c.PARENTS:z[k].update(arm='pace',tick=768)
        z['late864'].update(arm='soft',tick=912)
        with self.assertRaises(ValueError):c.verify(z)

    def test_valid_priority(self):
        z=self.fixture()
        for k in c.PARENTS:z[k].update(arm='trim',tick=816)
        z['late768'].update(arm='pace',tick=768)
        c.verify(z)

    def test_new_loss_charge(self):
        z=self.fixture()
        z['late768'].update(arm='pace',tick=768,hit=0,violation=1,end=800.,G=-4.)
        c.verify(z)
        pair=c.compare(z,'physical','late768')
        v=c.summarize([pair])
        self.assertEqual((v['lost'],v['loss_I'],v['new_early'],v['new_unsafe'],v['missed_T']),(1,1,1,1,1))
        with self.assertRaises(ValueError):c.summarize([pair,pair])

    def test_same_action_mismatch(self):
        z=self.fixture()
        z['late864']['hit']=0
        with self.assertRaises(ValueError):c.compare(z,'physical','late864')

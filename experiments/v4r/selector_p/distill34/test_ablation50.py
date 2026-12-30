import unittest
from copy import deepcopy
from unittest.mock import patch
import ablation50 as a


class ConditionalAblation(unittest.TestCase):
    def test_only_return_head(self):
        model=dict(controller=dict(algorithm='increment',scope='wide',heads={'1':[3,2]},spec={'coef':[1]}),
                   cut='0',early=[{'v_lt':3}])
        copy=deepcopy(model)
        off=a.disable(model)
        self.assertEqual(copy,model)
        self.assertEqual(off['controller']['algorithm'],'rule')
        self.assertEqual(off['controller']['heads'],{})
        off['controller'].update(algorithm='increment',heads=model['controller']['heads'])
        self.assertEqual(off,model)
        off['cut']='changed'
        self.assertNotEqual(model['cut'],off['cut'])
        with self.assertRaises(ValueError):a.disable(a.disable(model))

    def test_lock(self):
        with self.assertRaises(ValueError):a.launch('hold460','confirm')
        with self.assertRaises(ValueError):a.contrast('timing','archive')
        with self.assertRaises(ValueError):a.launch('rule460','focus_dev')
        b={'description':dict(audit_candidates=sorted(a.SCREEN),winner='physical')}
        with patch.object(a.ev,'artifact',return_value=b):
            a.protected()
            b['description']['audit_candidates'].append('rule460')
            with self.assertRaises(ValueError):a.protected()

    def test_pair_accounting(self):
        good=dict(seed='1',I=0,T=1,off=0,on=1,recovered=1,lost=0,new_violation=0,
                  new_early=0,new_reject=0,G_diff=0.3,plan_s=576,request_s=600,execute_s=615,physical_s=615)
        bad=dict(good,seed='2',I=1,off=1,on=0,recovered=0,lost=1,G_diff=-0.4)
        data=a.count([good,bad])
        self.assertEqual([data[key] for key in ('recovered','lost','net','physical_changed')],[1,1,0,2])
        self.assertAlmostEqual(data['mean_G_diff'],-0.05)
        for rows in [[],[good,good],[dict(good,lost=1)],[dict(bad,I=3)]]:
            with self.assertRaises(ValueError):a.count(rows)


if __name__=='__main__':unittest.main()

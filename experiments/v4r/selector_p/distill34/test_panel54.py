import unittest
import sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parent/'cloud52'))
from bench import D,read,digest
import panel54,pilot54,population,verify54

class TestIndependentPanel(unittest.TestCase):
    def test_sampling_is_frozen(self):
        z=read(D/'supplement54/design.json')
        self.assertEqual(digest(z),'e881df9effac00af2eb293dff210b84dc90e8955a0ace977f1f3d1ffa2c46613')
        self.assertEqual(z['tasks'],panel54.generate())
        self.assertEqual(len(z['tasks']),544)
        self.assertEqual(len(z['roles']),6)

    def test_no_duplicate(self):
        a=panel54.generate()
        with self.assertRaises(ValueError):panel54.independent(a,[a[-1]])
        b=dict(a[-1],seed='1')
        with self.assertRaises(ValueError):panel54.independent(a,[b])

    def test_splits(self):
        q=panel54.generate()
        for group in population.TEST+population.DEVELOP+population.LEARN:
            panel54.independent(q,population.cases(group))

    def test_no_rescreen(self):
        z=read(D/'supplement54/design.json')
        z['roles'].append('timing')
        with self.assertRaisesRegex(ValueError,'supplement design'):
            pilot54.read_models(z)

    def test_integrity(self):
        z=read(D/'supplement54/design.json')
        m=pilot54.read_models(z)
        self.assertNotIn('confirm',m)
        self.assertEqual(set(m),set(panel54.ARMS))
        z['models']['physical']=z['models']['late768']
        with self.assertRaisesRegex(ValueError,'controller identity'):
            pilot54.read_models(z)

    def test_reject_arbitrary_scenario(self):
        z=read(D/'supplement54/design.json')
        z['tasks'][0]['target_speed_mps']+=1.e-7
        with self.assertRaises(ValueError):
            pilot54.read_models(z)

    def test_one_case_changes_not_six(self):
        rows=[]
        for x in panel54.generate():
            z=dict(seed=x['seed'],tile=x['tile'],pair='00')
            for m in pilot54.ROLES:
                z[m]=dict(reason='COMPLETED_MISS',hit=0,time=1200,violation=0,G=0.)
                z['wall_'+m]=1.
                z['high_'+m]=.02
            rows.append(z)
        rows[0]['late768'].update(reason='COMPLETED_HIT',hit=1,G=1.)
        scores,contrasts=verify54.score(rows)
        self.assertEqual(contrasts[0]['win'],1)
        self.assertEqual(contrasts[0]['loss'],0)
        self.assertEqual(contrasts[0]['paired_p'],1.)
        self.assertFalse(contrasts[0]['positive_evidence'])
        self.assertEqual(scores[4]['kept_00'],1)
        with self.assertRaisesRegex(ValueError,'pilot denominator'):
            verify54.score(rows[:-1]+[rows[0]])

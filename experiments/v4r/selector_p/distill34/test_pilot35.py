"""Post-run integration checks. Unittest discovery skips cleanly before the pilot has a seal."""
from bench import *
import unittest
import options34, learn34, select35, value35, replay35

@unittest.skipUnless((D/'runs/pilot/seal.json').is_file(),'finish the pilot to test real training contrasts')
class Pilot(unittest.TestCase):
    def test_diagnosis_not_reused(self):
        with self.assertRaisesRegex(ValueError,'exclude diagnostic'):learn34.rows_of('pilot',['r60'])
        rows=learn34.rows_of('pilot')
        self.assertEqual(len(rows),148)
        self.assertTrue(all(set(x['trials'])==set(options34.DEFAULT) for x in rows))
        self.assertTrue(all(set(x['obs'])=={16,17,19,21} for x in rows))
    def test_action_coverage(self):
        p=read('runs/pilot/plan.json')
        rows=value35.data('pilot',dict(family='34',arms=options34.DEFAULT,aux=p['aux']))
        status=Counter(x['trials'][a]['status']for x in rows for a in options34.DEFAULT)
        self.assertEqual(status,{'UNCHANGED':92,'MEASURED':944})
        counts=Counter((x['base']['hit'],x['teacher']['hit'])for x in rows)
        self.assertEqual(counts,{(1,1):98,(1,0):7,(0,1):16,(0,0):27})
        seen=[]
        for fold,tr,te in value35.folds(rows):
            seen.extend(x['seed']for x in te)
            self.assertFalse(set(x['tile']for x in te)&set(x['tile']for x in tr))
        self.assertEqual(sorted(seen),sorted(x['seed']for x in rows))
    def test_screening_invariance(self):
        if not (D/'reports/qpilot_v2/scores.csv').exists():self.skipTest('screen results not available')
        for name in ['scores','all','pilot']:
            v=(name+'.csv')
            self.assertEqual((D/'reports/qpilot'/v).read_bytes(),(D/'reports/qpilot_v2'/v).read_bytes())
if __name__=='__main__':unittest.main()

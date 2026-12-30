from pathlib import Path
import unittest,tempfile
import retained
from arms32 import enabled,ARMS

class Tests(unittest.TestCase):
    def test_arm(self):
        p=retained.verify_profile()
        self.assertEqual(retained.select(p),'P')
        self.assertEqual(retained.select(p,'A'),'A')
        self.assertEqual(ARMS['P'],('protect_opening',p['normalised_gap']))
        self.assertEqual(p['active_from_s'],48)
        self.assertFalse(enabled('P',45,None,None,None,None))
        self.assertTrue(enabled('P',48,None,None,None,None))
        self.assertFalse(enabled('A',48,None,None,None,None))
    def test_other_arms_are_not_defaults(self):
        p=retained.verify_profile()
        for a in ('','B010','R','T','F'):
            with self.assertRaises(ValueError):
                retained.select(p,a)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as loc:
            (Path(loc)/'retained.json').write_text('{}')
            with self.assertRaises(ValueError):
                retained.verify_profile(Path(loc))
if __name__=='__main__':unittest.main(verbosity=2)

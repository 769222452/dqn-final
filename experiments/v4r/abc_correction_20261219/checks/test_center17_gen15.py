import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import center17_gen15 as t

class TenMore(unittest.TestCase):
    def test_generations(self):
        self.assertEqual((t.g.FINAL,t.FINAL,t.FINAL-t.g.FINAL),(5,15,10))
        self.assertEqual(t.c.DESIGN['n'],[120,40,120])
    def test_no_overwrite(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            self.assertRaises(ValueError,t.run,'train',root/'v1',root/'v5',root/'v5',96)
    def test_wrong_history(self):
        with TemporaryDirectory() as folder:
            v=Path(folder)
            (v/'done.json').write_text('{}')
            self.assertRaises(ValueError,t.prior_snapshot,v)
    def test_generation_boundary(self):
        for v in range(6,16):
            k=t.c.binding('run','morph',f'round_{v-1:02}',[],{'sha256':'v'+str(v-1)})
            self.assertEqual((k['mode'],k['controller'],k['fallback']),(t.c.LABEL,'v'+str(v-1),False))
            z=t.c.binding('run','fixed',f'development_v{v:02}',[],{'sha256':'v'+str(v)})
            self.assertEqual((z['mode'],z['morph']),(t.c.NET,False))

if __name__=='__main__':unittest.main(verbosity=2)

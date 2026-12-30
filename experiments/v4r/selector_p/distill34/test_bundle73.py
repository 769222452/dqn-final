"""Offline bundle tests use a temporary synthetic zip for corruption cases."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from bundle73 import inspect,oid,sha,local_zip


class Bundle(unittest.TestCase):
    def test_known_empty(self):
        self.assertEqual(oid(b''),'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391')

    def test_offline_zip(self):
        with TemporaryDirectory()as path:
            p=Path(path)
            (p/'a').write_bytes(b'bytes')
            mf={'a':oid(b'bytes')}
            (p/'checked.zip').write_bytes(local_zip(p,'testoid',mf))
            self.assertEqual(inspect(p/'checked.zip',mf,'testoid')['files']['a']['bytes'],5)
            (p/'a').write_bytes(b'drift')
            with self.assertRaises(ValueError):local_zip(p,'testoid',mf)
            with self.assertRaises(ValueError):local_zip(p,'testoid',{'../q':oid(b'')})

    def test_file_identity(self):
        with TemporaryDirectory() as path:
            p=Path(path)/'out.zip'
            data=b'hello\n'
            manifest={'a/b':oid(data)}
            with zipfile.ZipFile(p,'x') as f:
                f.writestr('a/b',data)
                f.comment=b'test'
            out=inspect(p,manifest,'test')
            self.assertEqual(out['files']['a/b'],dict(bytes=len(data),sha256=sha(data)))
            self.assertEqual(out['sha256'],sha(p.read_bytes()))
            for m,c in ((manifest,'other'),({},'test'),({'a/b':oid(b'')},'test'),
                        ({'a/b':oid(data),'a/c':oid(data)},'test')):
                with self.assertRaises(ValueError):inspect(p,m,c)

"""Recompute the audit from sealed inputs without scheduling or simulating flights."""
import argparse
from pathlib import Path
import unittest
from zipfile import ZipFile
from . import (diagnose, risks, heldout, threshold, verify_cross,
               test_analysis, test_crossover, test_threshold)
from .crossover import SOURCE
from .archive import sha


def main(src, archive, out):
    if sha(archive.read_bytes()) != SOURCE or archive.name != 'paired48_evidence.zip':
        raise ValueError('wrong input')
    out.mkdir(parents=True, exist_ok=False)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                             for m in (test_analysis,test_crossover,test_threshold))
    with (out/'unit_tests.log').open('w',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit('unit tests failed')
    print(result.testsRun,'tests passed')
    # Only unpack the exact, hashed inputs required for inference.
    prev=out/'parents'
    dest=prev/'diagnostic'/'models'
    dest.mkdir(parents=True)
    with ZipFile(archive) as z:
        (prev/'paired_check.json.gz').write_bytes(z.read('paired_check.json.gz'))
        for h in z.namelist():
            if h.startswith('diagnostic/models/') and h.endswith('.json'):
                with (dest/Path(h).name).open('xb') as f:
                    f.write(z.read(h))
    diagnose.main(src,prev,out)
    threshold.main(src,prev,out)
    heldout.main(src,out)
    risks.main(src,out)
    verify_cross.main(src,archive.parent,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('src','archive','out'):
        p.add_argument(arg,type=Path)
    main(**vars(p.parse_args()))

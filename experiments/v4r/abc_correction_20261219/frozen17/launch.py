"""Single command for a new small-scale run or verified resume. No scheduler or final test."""
import argparse
from pathlib import Path
import os
from . import pilot, fitting, evaluate
from .pilot import ROOT, c, digest, save, CAP, check


def run(audit,prior):
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        check(os.environ.get(name)=='1','Set '+name+'=1 before running')
    pilot.require()
    study=pilot.register(audit,prior)
    identity=c.identity(dict(training=digest(study['trials'])),CAP,False)
    save(ROOT/'identity.json',identity)
    fitting.verify_study(study)
    if not (ROOT/'frozen.json').is_file():
        pilot.collect(study)
        fitting.freeze(audit,prior)
    evaluate.run(CAP)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('audit',type=Path,help='audit directory with compressed records and crossover')
    ap.add_argument('prior',type=Path,help='prior extracted paired48 archive')
    run(**vars(ap.parse_args()))

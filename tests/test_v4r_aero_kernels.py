"""Production kernels against the frozen cloud source, not prototype timings."""
import subprocess
import types
from types import MethodType

import numpy as np
import pytest

from certified_flight.aero import AeroDatabase, DomainExit
from target_rl import config

BASE = '2b8139d2b9cf0fa195fbb71805d4024ae887a8d9'


def reference_class():
    source=subprocess.run(['git','-c','safe.directory='+config.ROOT.as_posix(),
                           'show',BASE+':src/certified_flight/aero.py'],
                          cwd=config.ROOT,check=True,capture_output=True).stdout.decode('utf-8')
    module=types.ModuleType('v4r_frozen_aero_reference')
    exec(compile(source,'frozen_aero_'+BASE,'exec'),module.__dict__)
    return module.AeroDatabase


@pytest.fixture(scope='module')
def dbs():
    original=reference_class()
    path=config.ROOT/'data/geometry_f8d2000b'
    return original(path,candidate_mode='all'),AeroDatabase(path,candidate_mode='all')


def clear(db):
    for key in ('_equal_lift_cache','_fixed_alpha_cache'):
        db.__dict__.pop(key,None)


def test_curves_grid_neighbors_and_index_permissions(dbs):
    a,b=dbs;rng=np.random.default_rng(17)
    mach=list(rng.uniform(a.M[0],a.M[-1],80))+list(a.M)
    mach += [np.nextafter(m,d) for m in a.M[1:-1] for d in (-np.inf,np.inf)]
    indices=[None,np.arange(2091),[0],[2090],np.array([4,2,4,0]),np.array([],dtype=int),slice(None)]
    # Slice objects are not supported by the original at-least-1d API.
    for m in mach:
        for idx in indices[:-1]:
            x,y=a.curves(m,idx),b.curves(m,idx)
            assert np.array_equal(x.view('u8'),y.view('u8'))
            assert not np.shares_memory(y,b.c)
    for idx in ([0.0],slice(None),[2091]):
        errors=[]
        for db in (a,b):
            with pytest.raises(Exception) as e:db.curves(5.,idx)
            errors.append(type(e.value).__name__)
        assert errors[0]==errors[1]
    for m in (np.nan,np.inf,a.M[0]-.01,a.M[-1]+.01):
        for db in (a,b):
            with pytest.raises(ValueError) as e:db.curves(m)
            assert type(e.value).__name__=='DomainExit'


def test_equal_lift_and_fixed_results_all_grid_and_unreachable(dbs):
    a,b=dbs;rng=np.random.default_rng(29)
    for m in rng.uniform(a.M[0],a.M[-1],30):
        for cl in (-.5,.03,.05,.1,.5):
            aa,bb=a.equal_lift(m,cl),b.equal_lift(m,cl)
            for x,y in zip(aa,bb):assert np.array_equal(x,y,equal_nan=True)
    for m in np.concatenate([a.M,rng.uniform(a.M[0],a.M[-1],12)]):
        for k in (0,2090,1351,-1):
            a.fixed=b.fixed=k;clear(a);clear(b)
            curve=a.curves(m,[k])[0,:,0]
            for cl in (curve[0],curve[-1],(curve[0]+curve[-1])/2,
                       np.nextafter(curve[0],-np.inf),np.nextafter(curve[-1],np.inf)):
                assert a.generate(m,cl)==b.generate(m,cl)
    a.fixed=b.fixed=None


def test_morph_ties_and_subset_path_unchanged(dbs):
    a,b=dbs
    for db in (a,b):db.fixed=None;clear(db)
    for m in (4.,6.,8.):
        for cl in (.01,.03,.05):
            for level in (None,0.,.2,.6,1.):
                a.level=b.level=level
                for current in (None,0,1351):assert a.generate(m,cl,current)==b.generate(m,cl,current)
    for candidates in (np.array([0,3,9]),np.array([9,0,3]),np.array([0,3,0,9])):
        for db in (a,b):db.candidates=candidates.copy();db.fixed=3;clear(db)
        assert a.generate(6.,.05)==b.generate(6.,.05)
    for db in (a,b):db.candidates=np.arange(2091);db.fixed=None;db.level=None;clear(db)


def test_fixed_keeps_global_nonmonotone_rejection_and_unreachable_order(dbs):
    a,b=dbs
    for db in (a,b):
        original=db.curves
        def corrupt(self,m,indices=None,_original=original):
            y=_original(m,indices)
            if len(y)==2091:y[20,1,0]=y[20,0,0]-1
            return y
        db.curves=MethodType(corrupt,db);db.fixed=0;clear(db)
        try:
            assert db.generate(6.,100.)['status']=='CL_UNREACHABLE_FIXED'
            with pytest.raises(ValueError,match='Nonmonotone'):
                db.generate(6.,.05)
        finally:
            db.curves=original;db.fixed=None;clear(db)

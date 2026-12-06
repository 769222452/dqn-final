import ast
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.interpolate import PPoly
from experiments.conference_classical import core as C
from experiments.conference_ndi import controller as N
from experiments.conference_ndi.run import choose

@pytest.fixture(scope='module')
def fixture():
    p=json.loads(Path(N.__file__).with_name('PROTOCOL.json').read_text())
    w=C.make_world(p)
    ref=dict(np.load(C.ROOT/p['reference']['directory']/'reference.npz',allow_pickle=False))
    return p,w,ref,N.Tracker(w,ref,40.,1.)

def test_feedback_sign_and_nominal():
    x=np.array([40000.,2400.,-.01,0.]);xr=x.copy()
    assert N.acceleration_command(x,xr,2.,20.,1.)==2.
    x[0]+=100.
    assert N.acceleration_command(x,xr,2.,20.,1.)<2.
    x=xr.copy();x[2]+=.01
    assert N.acceleration_command(x,xr,2.,20.,1.)<2.

def test_inverse_handles_multiple_roots():
    # alpha^2 - 1 on [-2,2], represented in local coordinate alpha+2.
    p=PPoly(np.array([[1.],[-4.],[3.]]),[-2.,2.])
    assert N.select_inverse(p,0.,-2.,2.,.8)==(1.,True)
    assert N.select_inverse(p,0.,-2.,2.,-.8)==(-1.,True)

def test_unreachable_uses_internal_extremum():
    p=PPoly(np.array([[1.],[-4.],[3.]]),[-2.,2.])
    u,reachable=N.select_inverse(p,-2.,-2.,2.,1.)
    assert not reachable and abs(u)<1e-12

def test_inverse_never_extrapolates():
    p=PPoly(np.array([[1.],[0.]]),[0.,1.])
    assert N.select_inverse(p,3.,0.,1.,.2)==(1.,False)

@pytest.mark.parametrize('k',[0,12,90,180,300,450,590])
def test_inverse_and_altitude_derivative_match_unchanged_plant(fixture,k):
    _,_,ref,tracker=fixture
    x=ref['x'][k];curve=tracker.curve(x)
    for alpha in np.linspace(tracker.lo,tracker.hi,9):
        np.testing.assert_allclose(curve(alpha),tracker.hdd(x,alpha),atol=1e-10,rtol=1e-11)
    target=tracker.hdd(x,ref['alpha'][k])
    a,ok=N.select_inverse(curve,target,tracker.lo,tracker.hi,ref['alpha'][k])
    assert ok
    np.testing.assert_allclose(a,ref['alpha'][k],atol=1e-10)

def test_nominal_first_command_block(fixture):
    p,w,ref,tracker=fixture
    u,diag=tracker.block(ref['x'][0],w[0].data['initial_state']['alpha_rad'],0)
    np.testing.assert_allclose(u,ref['alpha'][:6],atol=1e-10)
    assert np.isfinite(diag).all()

def test_development_and_test_disjoint(fixture):
    p,_,_,_=fixture
    scenes=json.loads((C.ROOT/p['evaluation']['scenarios']).read_text())
    test={(s['offset_h_m'],s['offset_V_mps']) for s in scenes['test']}
    assert len(test)==40
    assert not test.intersection(map(tuple,p['tracking']['development_offsets_h_V']))

def test_calibration_keeps_failures():
    a={'cases':[{'completed':True,'G':.9},{'completed':False,'G':.1}]}
    b={'cases':[{'completed':True,'G':.3},{'completed':True,'G':.3}]}
    assert choose([a,b]) is b

def test_no_tvlqr_or_active_protection_calls():
    tree=ast.parse(Path(N.__file__).read_text())
    calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not calls.intersection({'riccati_gains','build_gains','command_block','offline_plan','certify','correct','lookahead'})

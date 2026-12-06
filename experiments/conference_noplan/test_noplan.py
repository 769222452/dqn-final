import ast
from pathlib import Path
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from experiments.conference_noplan import core as C
from experiments.conference_noplan.run import choose

@pytest.fixture(scope='module')
def world():
    p=C.load(Path(C.__file__).with_name('PROTOCOL.json'))
    return p,C.make_world(p)

def test_inversion_clips_unreachable_target():
    pc=PchipInterpolator([0.,.1,.2],[0.,.05,.12],extrapolate=False)
    assert C.invert_cl(pc,1.,0.,.2)==(.2,.12,False)
    assert C.invert_cl(pc,-1.,0.,.2)==(0.,0.,False)

def test_inverse_matches_nonlinear_curve():
    pc=PchipInterpolator([0.,.1,.2],[0.,.05,.12],extrapolate=False)
    alpha,cl,ok=C.invert_cl(pc,.08,0.,.2)
    assert ok and abs(pc(alpha)-.08)<1e-12

@pytest.mark.parametrize('state',[[40000.,2400.,-.02,0.],[35000.,2200.,-.04,100000.],
                                [30000.,2000.,-.01,200000.],[25000.,1700.,0.,400000.]])
def test_feedback_inversion_matches_exact_gamma_dynamics(world,state):
    p,w=world;c=C.Controller(w,-1.,30.);x=np.array(state)
    u,d=c.block(x,.05);alpha=d[0,4]
    rhs,q=c.plant._quantities_fn(x,float(alpha),0.,c.c,c.c)
    rhs,q=np.asarray(rhs).ravel(),np.asarray(q).ravel()
    np.testing.assert_allclose(q[4],d[0,3],atol=1e-11,rtol=1e-10)
    if d[0,6]:np.testing.assert_allclose(rhs[2],d[0,1],atol=1e-11)
    assert len(u)==6 and np.all(u>=c.lo) and np.all(u<=c.hi)
    assert np.max(abs(np.diff(np.r_[.05,u])))<=c.max_step+1e-12

def test_command_ignores_downrange_and_needs_no_time(world):
    _,w=world;c=C.Controller(w,-1.,30.)
    x=np.array([40000.,2400.,-.02,0.]);y=x.copy();y[3]=500000.
    np.testing.assert_array_equal(c.block(x,.05)[0],c.block(y,.05)[0])
    assert not hasattr(c,'reference')

def test_block_has_no_prediction_or_reference_io():
    tree=ast.parse(Path(C.__file__).read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    calls=[n.func.attr for n in ast.walk(cls) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not set(calls).intersection({'load','loadtxt','read_text','read_bytes','integrate','rk','nlpsol','predict','build_gains'})
    imports=[n.module or '' for n in tree.body if isinstance(n,ast.ImportFrom)]
    assert not any(any(x in m for x in ('surrogate','ocp','policy','conference_classical','conference_ndi')) for m in imports)

def test_select_uses_all_development_failures():
    a={'cases':[{'completed':True,'G':1.},{'completed':False,'G':.5}]}
    b={'cases':[{'completed':True,'G':.3},{'completed':True,'G':.3}]}
    assert choose([a,b]) is b

def test_development_test_disjoint(world):
    p,_=world;test=C.load(C.ROOT/p['evaluation']['scenarios'])['test']
    offsets={(s['offset_h_m'],s['offset_V_mps']) for s in test}
    assert len(offsets)==40 and not offsets.intersection(map(tuple,p['control']['development_offsets_h_V']))

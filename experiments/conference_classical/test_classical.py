import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.conference_classical import core as C
from experiments.conference_classical.run import choose_r


def test_scalar_riccati_matches_closed_form():
    A=np.ones((1,1,1)); B=A.copy(); Q=np.eye(1); R=Q.copy()
    np.testing.assert_allclose(C.riccati_gains(A,B,Q,R,Q), [[[.5]]])


def test_bounds_and_slew():
    mission=SimpleNamespace(data={"limits":{"alpha_rad":[-.02,.20],"alpha_rate_radps":.1}})
    db=SimpleNamespace(A=np.array([-.03,.21]))
    assert np.isclose(C.clipped_command(1.,.01,mission,db),.06)
    assert np.isclose(C.clipped_command(-1.,.01,mission,db),-.02)


def test_selection_uses_all_development_failures():
    a={"R":1.,"cases":[{"completed":True,"G":.4},{"completed":False,"G":.1}]}
    b={"R":10.,"cases":[{"completed":True,"G":.3},{"completed":True,"G":.3}]}
    assert choose_r([a,b]) is b


def test_no_prohibited_active_modules_imported():
    tree=ast.parse(Path(C.__file__).read_text(encoding="utf-8"))
    names=[node.module or "" for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    for forbidden in ("ocp","corrector","lookahead","certification","environment","policy"):
        assert not any(name.endswith("."+forbidden) for name in names)


def test_development_is_separate_from_test():
    protocol=json.loads(Path(C.__file__).with_name("PROTOCOL.json").read_text())
    scenarios=json.loads((C.ROOT/protocol["evaluation"]["scenarios"]).read_text())
    dev=set(map(tuple,protocol["tracking"]["development_offsets_h_V"]))
    test={(s["offset_h_m"],s["offset_V_mps"]) for s in scenarios["test"]}
    assert len(test)==40 and not test.intersection(dev)

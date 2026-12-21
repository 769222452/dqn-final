"""Small independent checks. No solver, production training or final test access."""
from collections import Counter
import json
import numpy as np
import pytest
import run
from l2support.audit import BUILD, PROBE, S, P, HERE, digest, margins
from l2support.design import (axes,bands,assign,owner,counts,box,support,scopes,
                               draw_cells,scalar_compatibility)
from l2support.review import area, regions, match_matrix, load_panels


def ref(d=2000,v=1400,seed=min(BUILD),mode="fixed",part="A"):
    return dict(D_km=d,V_mps=v,seed=seed,mode=mode,subset=part,complete=True,status="END")


def test_areas_exact_and_clipped():
    assert area([])==0
    assert area([ref(1498,1050)])==75
    assert area([ref(2705,1850)])==0
    assert area([ref(),ref(),ref(2005,1410)])==800
    assert regions([ref(),ref(2005,1410,mode='morph')])==dict(
        fixed=500,morph=500,both=200,union=800,fixed_only=300,morph_only=300)


def test_fields_or_before_counting_and_closed_boundary():
    x=ref(1498.5,1050.5)
    y=ref(1498.5,1050.5,mode="morph")
    g=support([x,x,y])
    assert g['union'][3,25]==1 and g['union'][3,26]==0 and g['union'][4,25]==0
    assert counts([x,x,y])==dict(fixed=1,morph=1,union=1)
    assert box(1503.5,1075.5,1498.5,1050.5)
    assert not box(1503.50001,1075.5,1498.5,1050.5)


def test_holdback_and_failure_exclusion():
    a=ref()
    b=ref(seed=min(PROBE))
    c=ref(part="B2")
    d=dict(a,complete=False,status="CERTIFICATION_REJECTED")
    assert scopes([a,b,c,d])==[a]
    for r in [b,c,d]:
        with pytest.raises(ValueError):
            bands([a,r])
    with pytest.raises(ValueError):
        match_matrix([a],[b],PROBE)


def test_evidence_layers_not_based_on_permission():
    a=ref()
    b=ref(seed=max(BUILD),part="B1")
    c=ref(d=2100,mode="morph")
    _,g=bands([a,b,c])
    assert g["core"][500,350] and g["edge"][600,350] and g["explore"][508,350]
    assert not g["core"][600,350] and not g["explore"][500,350]
    assert not np.any(g["core"]&g["edge"]|g["edge"]&g["explore"]|g["core"]&g["explore"])


def test_current_physics():
    mask,t=scalar_compatibility()
    assert not mask[7] and mask[8] and 1032<t['lo']<1033
    ext=dict(h_m=[20000,40000],V_mps=[1000,2000],gamma_rad=[-.3,.1],
        Mach=[3.49,7.9],q_pa=[10,80000],heat_wm2=[5,2000001],load_g=[1,2])
    a=margins(ext)
    assert len(a)==11 and a['mach_lower']<0 and a['dynamic_pressure']==0 and a['heat_flux']<0


def test_no_coordinate_or_field_leakage_on_repeated_targets():
    assert len(BUILD)==40 and len(PROBE)==20 and not BUILD&PROBE and BUILD|PROBE==set(S)
    assert digest(P)==json.loads((HERE/'SEAL.json').read_bytes())['protocol']
    seen=set()
    for role,(start,n) in P["splits"].items():
        cells,_,_=draw_cells(np.ones((100,500),bool),np.random.default_rng(130),5,role,set())
        assert all(owner(i//10,j//50)==role for i,j in cells)
        targets=[dict(D_km=1800+i,V_mps=1250+j,block=role,target_id=str(k),band='edge')
                 for k,(i,j) in enumerate(cells)]
        _,links=assign(targets,role,start,seen)
        assert set(Counter(r["seed"] for r in links).values())=={2}
        assert len(set(tuple(sorted((x['target_id'],y['target_id'])))
                       for x,y in zip(links[::2],links[1::2])))==10
        assert set(Counter((r['target_id'],r['slot']) for r in links).values())=={2}
        with pytest.raises(ValueError):
            assign(targets,role,start,seen)
    assert len(seen)==30


def test_tampered_manifest(tmp_path):
    (tmp_path/'SEAL.json').write_bytes((HERE/'SEAL.json').read_bytes().strip())
    (tmp_path/'fit.json').write_bytes(b'[]')
    with pytest.raises(ValueError,match='different manifest'):
        load_panels(tmp_path)

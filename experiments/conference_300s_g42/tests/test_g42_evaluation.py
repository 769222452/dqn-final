import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.conference_300s_g42 import policy_stage as P


@pytest.mark.parametrize('geometry,accepted',[('ladder_00000',True),('F8D_01412',False)])
def test_fixed_flight_evidence_must_actually_be_g42(tmp_path,monkeypatch,geometry,accepted):
    env=SimpleNamespace(t=300.,x=np.array([27000.,2300.,0.,700000.]),last_outcome='SUCCESS')
    monkeypatch.setattr(P,'build_flight',lambda *a,**k:(env,object()))
    monkeypatch.setattr(P,'ChainPolicy',lambda *a:SimpleNamespace(decisions=[]))
    def fly(*args):
        p=tmp_path/'run/steps.jsonl';p.parent.mkdir(parents=True)
        p.write_text(json.dumps({'info':{'source_geometry':geometry,'target_geometry':geometry,
            'transition_started':False,'channel':'TEST','execution_audit_margins':{}}})+'\n')
        return .4,'DONE',[5]
    monkeypatch.setattr(P,'logged_fly',fly)
    job=(tmp_path,{}, {'source':'g42-test'},[],{'offset_h_m':0.,'offset_V_mps':0.},'constant',None,'fixed')
    if accepted:
        result=P._evaluate_worker(job)
        assert result['fixed_geometry_verified'] and result['completed']
        assert result['initial_geometry_display']=='G42'
    else:
        with pytest.raises(RuntimeError,match='Fixed geometry identity violated'):
            P._evaluate_worker(job)
        assert (tmp_path/'error.json').is_file()

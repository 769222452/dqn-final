from collections import Counter
import pytest
import launch
from app import l2_panels as p, l2_report, cohorts, fitting, contract, batches
from app.admission import compare

def test_sealed_design():
    d=p.assemble()
    cohorts.check_disjoint([d])
    l2_report.check_groups(d["dev"])
    t=d["train"][0]
    m=d["manifest"]
    assert len(d['holdout'])==100
    assert m['plan']['roles']==['fixed','morph']
    assert all('support_band' not in c for c in t+d['dev'])
    assert [z['case_id'][:-2] in d["holdout"] for z in t]==[False]*600+[True]*200
    for morph in [False,True]:
        a=fitting.Aggregate(morph,dict(variant='balanced',design=m),d['holdout'])
        assert a.morph==morph and len(a.held)==100
    assert len({c['scenario_id'] for ar in [t,d['dev'],*d['gate']] for c in ar})==12400
    assert Counter(d['bands'][c['case_id']] for c in d['dev'])=={'core':480,'edge':240,'explore':80}
    dev_id=contract.content_hash(d['dev'])
    for i in range(30):
        meta=dict(variant='balanced',design=m)
        assert batches.expected_digest(meta,fitting.dname(i+1),contract.NET)==dev_id
        if i:
            for name in ('parent','candidate'):
                assert batches.expected_digest(meta,f'{name}_v{i+1:02d}',contract.NET)==contract.content_hash(d['gate'][i-1])
    d['dev'][0]['target']['range_km']+=0.01
    with pytest.raises(ValueError):
        cohorts.check_disjoint([d])

def test_smoke_pair_uses_neither_real_dev_nor_real_gates():
    d=p.validate(p.assemble(True))
    assert len(d['gate'])==2 and len(d['dev'])==4 and len(d['train'][0])==8
    assert all(not c['case_id'].startswith('l2d17') for cases in [d['train'][0],d['dev'],*d['gate']] for c in cases)

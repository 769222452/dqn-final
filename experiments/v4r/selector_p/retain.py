"""Create the frozen P profile once, from the original paired flight receipts."""
from pathlib import Path
import json,hashlib,sys
Q=Path(sys.argv[1]).resolve()
P=Path(__file__).resolve().parent
batch=Q/'sel32_786e3ff009c50f'
sha=lambda b:hashlib.sha256(b).hexdigest()
meta=json.loads((batch/'cloud/result/identity.json').read_bytes())
assert meta['id']=='12b7d6816a77cd4ba8fa02764b1c6f711a9dc7092b33001d6306d63ca4549aea'
assert sha((batch/'bundle.sha256').read_bytes())==meta['binding']['package']
keys={n:h for h,n in [ln.split() for ln in (batch/'bundle.sha256').read_text().splitlines()]}
def store(path,b):
    p=P/path
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists() and p.read_bytes()!=b:raise ValueError('immutable '+path)
    if not p.exists():p.write_bytes(b)
driver=['arms32.py','base30.py','design.json','policy.py','selector32.py','spec31.py','study.py','zero31.py']
binding={}
for name in driver:
    b=(Q/name).read_bytes()
    assert sha(b)==keys[name]
    store(name,b)
    binding[name]=sha(b)
key='models/'+meta['binding']['actor']+'.json'
b=(batch/'cloud/result'/key).read_bytes()
assert json.loads((batch/'cloud/result/complete.json').read_bytes())['files'][key]==sha(b)
store('study/'+key,b)
binding['study/'+key]=sha(b)
manifest=json.loads((Q/'manifest32.json').read_bytes())
for n in ('summary32.csv','paired32.csv','replay32.json','protocol32.md','pre32.json','baseline32.csv','effects32.csv','checks32.log','smoke_A.gz','smoke_P.gz'):
    b=(Q/n).read_bytes()
    assert sha(b)==manifest[n]
    store('evidence/'+n,b)
profile=dict(default='P',comparison='A',active_from_s=48,normalised_gap=.01,seed=17,
             model=meta['binding']['actor'],opening=meta['binding']['opening'],mode='morph',levels=[0.,.2,.4,.6,.8,1.],
             driver=meta['binding']['driver'],physics=meta['binding']['physics'],cfg=meta['binding']['cfg'],
             reference_job=39906489,reference_id=meta['id'],files=binding,
             source_zip_sha256=sha((Q/'selector32_evidence.zip').read_bytes()))
store('retained.json',(json.dumps(profile,sort_keys=True,indent=2)+'\n').encode())
print('locked',sha((P/'retained.json').read_bytes()))

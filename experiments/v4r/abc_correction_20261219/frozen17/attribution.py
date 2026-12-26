"""Describe realized interventions. No candidate generation, ranking or tuning."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

from audit_pair48.archive import diff
from .report import load, write, check


def auditable(f):
    return json.loads(gzip.decompress(f.read_bytes()))


def profile(root):
    panels=[(root/'eval',{'primary':load(root/'frozen.json')['sha256'],
                          'shadow':load(root/'shadow_policy.json')['sha256']})]
    if (root/'challenge').is_dir():
        panels.append((root/'challenge',{}))
    for folder,identities in panels:
        for receipt in sorted(folder.glob('*/choices.json')):
            path=receipt.parent
            ref=auditable(path/'reference.gz' if identities else path/'ref.gz')
            record=load(receipt)
            check(ref['sha256']==record['ref'],'wrong reference flight')
            if identities:
                modes=[k for k,v in identities.items() if v==record['policy']]
                check(len(modes)==1,'unknown actor')
                arms=[(modes[0],name,x['token']) for name,x in record['policies'].items()]
            else:
                arms=[('primary' if name.startswith('main_') else 'shadow',name.split('_')[1],x['key'])
                      for name,x in record['arms'].items()]
            for mode,method,token in arms:
                if token is None:
                    continue
                trial=auditable(path/(token+'.gz'))
                iv=trial['intervention']
                i=iv['index']
                q=ref['decisions'][i]
                check(q['state_sha256']==trial['decisions'][i]['state_sha256'],'wrong pre-action state')
                effect=diff(ref['data'],trial['data'])
                case=ref['case']
                changed=[a-b for a,b in zip(iv['action'],q['base'],strict=True)]
                row=dict(mode=mode,method=method,seed=case['scenario']['seed'],time=q['t'],
                         before=effect['hit'][0],after=effect['hit'][1],
                         gain=effect['G'][1]-effect['G'][0],q0=q['base'][0],q0_alt=iv['action'][0],
                         first_request=effect['action'][1],first_lift_request=effect['dcl'][1],
                         first_morph_request=effect['w'][1],first_certified_cl=effect['cl'][1],
                         first_morph_endpoints=effect['geometry'][1],
                         first_changed_state=None if effect['state'][1] is None else effect['state'][1]+3,
                         source=trial['sha256'])
                row.update({f'delta_{j}':x for j,x in enumerate(changed)})
                yield row


if __name__=='__main__':
    root=Path(sys.argv[1])
    records=list(profile(root))
    write(root/'actuation.csv',records)
    print(Counter((r['mode'],r['method'],r['time'],tuple(round(r[f'delta_{i}'],4) for i in range(6)))
                  for r in records))

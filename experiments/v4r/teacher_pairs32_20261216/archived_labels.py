"""Read-only measurement of LABEL-vs-retained-plan discrepancies, training split only."""
import json
import hashlib
import sys
from pathlib import Path
import math
import gzip
from collections import Counter


def check(b, msg):
    if not b:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def main(history,dest):
    folder=history/'results/morph'
    batch=folder/'round_09'
    policy=(folder/'policy_v09.json').read_bytes()
    check(sha(policy)=='6293399c5b0e73b9759a1cded45031cf2c3d48ea0833d5ac1271a0850b90c0c9','wrong model')
    p=json.loads(policy.decode())
    index=(batch/'index.json').read_bytes()
    check(sha(index)=='7b14ed8aa2ac5c81188f918e08437ca021f93fc51ce2344bdd8625378989c75e','wrong index')
    ix=json.loads(index.decode())
    out={}
    for r in ix['records']:
        k=r['case_id']
        blob=(batch/'records'/(k+'.json.gz')).read_bytes()
        check(sha(blob)==r['record_sha256'],'record hash')
        info=json.loads(gzip.decompress(blob).decode())
        d=info['data']
        check(sha(encode(d))==info['sha256'] and d['batch']==ix['binding'] and
              d['row']['case_id']==k and d['row']['controller']['policy_sha256']==p['sha256'],'payload')
        records=[]
        for j,(x,raw,y,grade,_) in enumerate(d['labels']):
            if grade not in ('ACCEPTED_IMPROVEMENT','FEASIBLE_HOLD'):
                continue
            if j and grade=='FEASIBLE_HOLD':
                continue
            prev=x[-6:]
            check(not j or prev==d['plans'][j-1][1], 'previous')
            scale=[2*z for z in p['delta']] if j else [b-a for a,b in zip(*p['bounds'])]
            u=d['plans'][j][1]
            a=[(v-w)/z for v,w,z in zip(y,prev,scale)]
            b=[(v-w)/z for v,w,z in zip(u,prev,scale)]
            sq=sum((v-w)**2 for v,w in zip(a,b))/6
            energy=sum(v**2 for v in a)/6
            proj=sum(v*w for v,w in zip(a,b))/6
            check(math.isfinite(sq+energy+proj) and (energy>0 or not j),'invalid data')
            item=dict(index=j,sq=sq,eq=(y==u),clipped=raw!=y,
                      energy=energy if j else None,proj=proj if j else None)
            if not j or len(records)==1:
                item.update(obs=sha(encode(x)),target=sha(encode(y)))
            records.append(item)
        check(k not in out and records and records[0]['index']==0,'wrong label count')
        out[k]=records
    check(len(out)==800,'not 800')
    with dest.open('xb') as f:
        f.write(gzip.compress(encode(out),compresslevel=3))
    print('FROZEN_R9',len(out),dest.stat().st_size,sha(dest.read_bytes()))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

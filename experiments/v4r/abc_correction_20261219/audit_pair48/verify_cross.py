"""Validate crossover receipts and reproduce per-channel divergence from full trajectories."""
import sys
import gzip
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
from .archive import diff, sha
from .diagnose import check, digest, write, pc, c, HEADS
from .crossover import SOURCE, PARENTS, validate


def main(src, prev, dest):
    cross=src/'crossover'
    meta=json.loads((cross/'manifest.json').read_bytes())
    results=json.loads((cross/'summary.json').read_bytes())
    original=prev/'paired48_evidence.zip'
    check(sha(original.read_bytes())==meta['archive_sha256']==SOURCE and
          digest(meta)==results['manifest_sha256'],'replay archive mismatch')
    check(digest(meta['configuration'])==digest(c.CFG) and meta['science']==c.PIN,'wrong configuration')
    traces,models={},{}
    with ZipFile(original) as z:
        for label,h in meta['policies'].items():
            recalled=label in PARENTS
            if recalled:
                check(PARENTS[label]==h,'wrong source')
                model=json.loads(z.read(f'diagnostic/models/{h}.json'))
            else:
                model=json.loads((cross/'models'/(h+'.json')).read_bytes())
            models[label]=pc.verify_policy(model,cfg=c.CFG)
            check(model['sha256']==h,'model hash')
            for k,case in meta['cases'].items():
                if recalled:
                    prefix=f'diagnostic/historical/{h}/'
                    key=digest(json.loads(z.read(prefix+'input.json')))
                    data=z.read(prefix+k+'.gz')
                    check(sha(data)==meta['inputs'][prefix+k+'.gz'],'source hash')
                else:
                    key=digest(meta)
                    name=f'raw/{label}/{k}.gz'
                    data=(cross/name).read_bytes()
                    check(sha(data)==results['evidence'][name],'cross hash')
                row=validate(data,key,model,case)
                check(row==results['rows'][label][k] and not row['physical_violation'],'invalid flight summary')
                traces[label,k]=json.loads(gzip.decompress(data))['data']
    check(set(models)=={'22','23','32','33'} and len(traces)==16,'coverage')
    for arm,model in models.items():
        for n,head in enumerate(HEADS):
            check(digest(model[head+'_head'])==digest(models[arm[n]*2][head+'_head']),'wrong head')
    pairs=[]
    for k in meta['cases']:
        for l,r in combinations(sorted(models),2):
            a,b=traces[l,k],traces[r,k]
            row=diff(a,b)
            check(row['full'],'incomplete crossover')
            if l[0]==r[0]:
                for channel,count in [('requests',4),('execution',16),('steps',16)]:
                    check(a[channel][:count]==b[channel][:count],'prefix changed before correction')
            pair=dict(case=k,contrast=l+'-'+r,hit_left=row['hit'][0],hit_right=row['hit'][1])
            for field in ('continuous','action','dcl','w','cl','geometry','state'):
                first=row[field][1]
                pair[field+'_first_s']=first+3 if field=='state' and first is not None else first
            pairs.append(pair)
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'crossover_first.csv',pairs)
    print("Verified 16 trajectories, 8 invariant 48 s prefixes, 24 contrasts")


if __name__=='__main__':
    main(*(Path(v) for v in sys.argv[1:]))

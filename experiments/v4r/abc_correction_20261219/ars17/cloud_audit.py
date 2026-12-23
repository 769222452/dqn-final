"""Portable verification of the *Linux* paired flights and provenance, independent of the flight engine."""
import os,json,hashlib
from pathlib import Path
from . import verify_pairs as v
from .verify_pairs import require, read, digest

def validate(root):
    panels,cfg=v.setup(root)
    frozen=read(root/'frozen.json')
    final=read(root/'policies/final.json')
    parent,delta=v.model_check(final,read(root/'search_design.json'),frozen)
    platform=read(root/'platform.json')
    pm=platform['runtime']
    key=digest(platform)
    done=read(root/'done.json')
    meta=pm['identity']
    require(meta['id']==digest({k:x for k,x in meta.items()if k!='id'}),'invalid runtime')
    require(pm['os']=='Linux' and pm['training_protocol']==v.SEAL and pm['search']==v.SEARCH and
            pm['workers']==meta['workers']==96 and len(platform['allowed'])>=96 and
            platform['freeze']==digest(frozen) and pm['test_used'] is False,'wrong run')
    require(digest(meta['config'])==digest(cfg) and meta['panels']==digest(panels)
            and meta['physics']['sha256']==read(root/'protocol.json')['archived_physics']
            and meta['source']['commit']==read(root/'protocol.json')['core'] and meta['source']['source_clean'],
            'physics identity drift')
    require(platform['policies']=={'v15':v.V15,'final':final['sha256'],'reload':final['sha256']},'policy drift')
    require(done['protocol']==key and done['n']==563,'incomplete cloud result')
    allrows=[];results=[]
    for split,cohort in [(s,panels[s]) for s in ('fit','hold','dev')]:
        receipt=read(root/(split+'_receipt.json'))
        require(receipt['protocol']==key,'receipt')
        expected={(role,x['scenario']['seed'])for role in ('v15','final') for x in cohort}
        if split=='fit':expected.update(('reload',x['scenario']['seed'])for x in cohort[:3])
        rows=receipt['rows']
        require(len(rows)==len(expected) and {(r[0],r[1])for r in rows}==expected,'duplicate/missing')
        for role,k,hit,reward,cat,sec,pid,filehash in rows:
            f=root/'flights'/role/f'{k}.json.gz'
            require(hashlib.sha256(f.read_bytes()).hexdigest()==filehash,'file hash mismatch')
            z=read(f)['data']['row']
            require((z['hit'],z['G'],z['failure_category'],z['wall_s'])==(hit,reward,cat,sec),'receipt outcome drift')
        allrows.extend(rows)
        results.append(v.audit(root,split,cohort,(parent,final),cfg,key))
    require(len(allrows)==done['n']==len(list((root/'flights').glob('*/*.gz'))) and
            digest(allrows)==done['results'] and len(set(r[-2]for r in allrows))==done['workers'],'cloud inventory')
    for case in panels['fit'][:3]:
        a,b=[v.flight(root,role,case,final,cfg,key)[0] for role in ('final','reload')]
        require(all(a[k]==b[k]for k in ('steps','requests','plans','execution','certified_cl_values')),'reload drift')
    return dict(verified=True,protocol=key,v15=v.V15,final=final['sha256'],offset=delta,results=results,
                workers=done['workers'],job=platform['slurm'],elapsed=done['elapsed'])
if __name__=='__main__':
    print(json.dumps(validate(Path(os.environ['ARS17_ROOT']).resolve()),allow_nan=False))

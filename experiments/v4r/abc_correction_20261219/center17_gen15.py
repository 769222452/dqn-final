"""Ten paired generations continuing the sealed 39763049 v5 experiment."""
import argparse
from pathlib import Path
import center17_gen5 as g
from center17_gen5 import c, read, check, digest, file_sha256, emit, progress
FINAL = 15
PRIOR_ID = 'bf72bf1432865a89377b1e0c84710e488a5f80a25e3205bfd5b889bb724a7782'
PRIOR_RECEIPT = '84723b3167798101d9be6baf178002f56f16b18cedad6a5780e3897ffcc82768'

def prior_snapshot(prior):
    check(file_sha256(prior/'done.json') == PRIOR_RECEIPT, 'wrong generation five seal')
    receipt=read(prior/'done.json')
    check(receipt['identity']==PRIOR_ID and not receipt['test_access'] and
          receipt['parent']['id']==g.PARENT and receipt['flights']==2800, 'wrong history')
    for name, h in receipt['files'].items():
        check(file_sha256(prior/name)==h, 'damaged v5 artifact '+name)
    base=read(prior/'identity.json')
    summary=read(prior/'summary.json')
    check(base['id']==summary['identity']==PRIOR_ID and not summary['test_access'] and
          len(summary['generations'])==g.FINAL, 'incorrect history')
    for v in range(2,g.FINAL+1):
        check(summary['generations'][v-1]==read(prior/f'generation_{v:02}.json'), 'generation mismatch')
    return prior,base,summary

def specification(base,resume):
    prior,prev,summary=resume
    for key in ('panels','workers','runtime','python','design','source','physics','seed',
                'parent','config','teacher','training','hidden','lock','actor_source','test_access','smoke'):
        check(base[key]==prev[key],'v5 mismatch '+key)
    info=dict(base)
    info.pop('id')
    info['schema']='v4r-center-paired-no-solver/3'
    info['code']=dict(info['code'],**{'center17_gen15.py':file_sha256(Path(__file__))})
    info['anchor_v5']=dict(id=PRIOR_ID,receipt=PRIOR_RECEIPT,policies=summary['generations'][-1]['policies'])
    info['design']=dict(base['design'],new_generation_count=FINAL-g.FINAL,final_version=FINAL,
        stages=[s for v in range(g.FINAL+1,FINAL+1) for s in [f'round_{v-1:02}',f'development_v{v:02}']])
    return dict(info,id=digest(info))

def run(mode,old,prior,root,workers):
    check(workers==96,'worker count')
    for path in (old,prior,c.ROOT,c.BASE):
        check(not(root==path or root in path.parents or path in root.parents),'unsafe output')
    check(mode=='verify' or not (root/'done.json').exists(), 'already finished')
    parts=c.cohort(False)
    base,orig,models,report=g.contract(old,c.identity(parts,workers,False),parts,False)
    resume=prior_snapshot(prior)
    meta=specification(base,resume)
    verify=mode=='verify'
    emit(root/'identity.json',meta,verify)
    emit(root/'cohorts.json',parts,verify)
    c.emit_bytes(root/'targets.csv',c.table(parts),verify)
    if mode=='prepare':
        print('GEN15_PREPARED',meta['id'],meta['panels'],file_sha256(root/'targets.csv'),flush=True)
        return
    records,tracked=g.stages(old,root,meta,orig,models,report,parts,verify,resume=resume)
    check(len(records)==FINAL and file_sha256(old/'done.json')==g.SEAL and
          file_sha256(prior/'done.json')==PRIOR_RECEIPT, 'prior run changed')
    n=2*sum(map(len,parts.values()))
    info=dict(identity=meta['id'],parent=meta['parent'],anchor_v5=meta['anchor_v5'],
              flights=FINAL*n,new_flights=(FINAL-g.FINAL)*n,test_access=False)
    emit(root/'summary.json',dict(info,generations=records,seed=c.SEED),verify)
    tracked+=['summary.json','identity.json','cohorts.json','targets.csv']
    emit(root/'done.json',dict(info,files={p:file_sha256(root/p) for p in tracked}),verify)
    if verify:
        print('VERIFIED_GEN15',meta['id'],info['new_flights'],flush=True)
    else:
        progress(root,'complete',versions=FINAL,flights=FINAL*n,new_flights=info['new_flights'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','train','verify'])
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=96)
    a=p.parse_args()
    run(a.mode,a.parent.resolve(),a.prior.resolve(),a.out.resolve(),a.workers)

"""Matched core trials with pinned historical inputs and separate output identities."""
from pathlib import Path
import argparse
import launch
from app import core_pilot as p, batches as b
from app.contract import check,file_sha256,runtime,read
from target_rl.plan_identity import _store_initialization_lock

def main():
    a=argparse.ArgumentParser()
    a.add_argument('command',choices=['prepare','train','verify'])
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--parent',type=Path,required=True)
    a.add_argument('--workers',type=int,required=True)
    args=a.parse_args()
    old,root=args.parent.resolve(),args.out.resolve()
    for d in (old,launch.BASE,launch.SRC):
        check(not(root.is_relative_to(d) or d.is_relative_to(root)),'output isolation')
    meta,co,models=p.spec(old,args.workers)
    with _store_initialization_lock(root):
        if args.command=='prepare':
            check(not (root/'identity.json').exists(),'wrong preflight path')
            b.save(root/'prepared.json',meta)
            b.save(root/'cohorts.json',co)
            print('CORE_PREFLIGHT_OK',meta['id'],file_sha256(root/'cohorts.json'),flush=True)
            return
        verify=args.command=='verify'
        if verify or (root.exists() and any(root.iterdir())):
            check(read(root/'identity.json')==meta and read(root/'cohorts.json')==co,'changed input')
        else:
            b.save(root/'identity.json',meta)
            b.save(root/'cohorts.json',co)
        b.check_stop(root)
        runtime()
        res=p.compute(old,root,meta,co,models,verify)
        if verify:
            check(p.spec(old,args.workers)[:2]==(meta,co),'inputs changed')
            files={f:file_sha256(root/f) for f in ('receipts.json','summary.json','identity.json','cohorts.json',
                'witness_summary.json','training.json','cold/policy_v02.json','warm/policy_v02.json')}
            b.save(root/'done.json',dict(experiment=meta['id'],files=files,new_flights=res['new_flights'],
                decision=res['decision'],test_access=False))
            print('CORE_VERIFIED',meta['id'],file_sha256(root/'done.json'),flush=True)
        else:b.progress(root,'fit_and_evaluation_complete',decision=res['decision'])
if __name__=='__main__':main()

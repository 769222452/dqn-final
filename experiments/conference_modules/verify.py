"""Replay stored integration and frozen decisions; verify every new trajectory."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import json
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from experiments.conference_modules.run import OUT, INPUTS, SEEDS, load, sha256, write_json, source_hashes, paired_configs
from experiments.conference_300s_g42.policy_stage import object_sha
from experiments.conference_300s_g42.common import allowed_ids
from certified_flight.aero import AeroDatabase
from certified_flight.mission import Mission
from certified_flight.plant import CompiledPlant
from certified_flight.integrity import verify as verify_assets
from rollout_improvement.policy import ChainPolicy

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=SEEDS);args=parser.parse_args()
    source=load(OUT/'RUN_IDENTITY.json')
    assert source['source_files']==source_hashes()
    original_assets=verify_assets(ROOT)
    for rel,digest in load(INPUTS/'MANIFEST.json').items(): assert sha256(INPUTS/rel)==digest
    m=Mission(ROOT,'configs/mission_300s.yaml')
    db=AeroDatabase(ROOT/'data/geometry_f8d2000b',allowed_ids=allowed_ids());plant=CompiledPlant(m,db)
    count=0;steps=0;max_error=0.;requested=0;min_margin=1.
    configs=paired_configs(INPUTS/'surrogate/controller.npz')
    for seed in ([args.seed] if args.seed is not None else SEEDS):
        chain=load(INPUTS/f'frozen/morph_s{seed}.json')['chain']
        for label in ['full','ablated']:
            folder=OUT/label/f's{seed}';r=load(folder/'summary.json');receipt=load(folder/'COMPLETE.json')
            ident=load(folder/'identity.json')
            assert receipt['identity_sha256']==object_sha(ident)
            assert ident['runtime']==configs[label]
            assert ident['source_files']==source['source_files']
            assert ident['policy_sha256']==sha256(INPUTS/f'frozen/morph_s{seed}.json')
            assert receipt['summary_sha256']==sha256(folder/'summary.json')
            assert receipt['steps_sha256']==sha256(folder/'run/steps.jsonl')
            rows=[json.loads(x) for x in (folder/'run/steps.jsonl').read_text(encoding='utf-8').splitlines()]
            env=SimpleNamespace();policy=ChainPolicy(chain,env)
            previous=None
            for i,row in enumerate(rows):
                info=row['info'];ctx=info['pre_context'];env.x=np.array(ctx['x']);env.alpha=ctx['alpha_prev'];env.t=ctx['t']
                env.previous_cl_raw=previous;env.history_valid=i>0
                assert policy.decide()==row['requested_action'];requested+=1
                previous=info['CL_raw']
                assert info['source_geometry'] not in ['F8D_01351','F8D_00081']
                assert info['target_geometry'] not in ['F8D_01351','F8D_00081']
                if info['transition_locked']: assert not info['transition_started']
                assert abs(info['fraction_end']-min(1.,info['fraction_start']+3*info['post_context']['rate']))<1e-10
                source_id,target_id=(db.index[info[k]] for k in ['source_geometry','target_geometry'])
                alpha=info['plant']['alpha'];post=info['post_context']
                actual=plant.integrate(ctx['x'],alpha,np.arange(7)*.5,source_id,target_id,post['fraction'],post['rate'],.5)
                error=float(np.max(abs(actual['x']-np.array(info['plant']['x']))));assert error<1e-9
                max_error=max(max_error,error)
                audit=plant.integrate(ctx['x'],alpha,np.arange(7)*.5,source_id,target_id,post['fraction'],post['rate'],.1)
                assert audit['valid'];assert abs(audit['min_margin']-info['execution_audit_min_margin'])<1e-9
                min_margin=min(min_margin,float(audit['min_margin']));steps+=1
            assert policy.decisions==[tuple(x) for x in r['schedule']]
            assert abs(rows[-1]['state_end'][3]/1000-r['range_km'])<1e-10
            assert rows[-1]['t_end_s']==r['t_end_s']
            if r['completed']: assert r['t_end_s']==300
            count+=1
    result={'status':'VERIFIED','new_flights':count,'executed_3s_blocks_reintegrated':steps,
        'frozen_RL_decisions_checked_at_every_step':requested,'max_RK4_state_error':max_error,
        'min_independent_audit_margin':min_margin,'original_asset_hashes_checked':original_assets,
        'all_frozen_input_hashes_unchanged':True,'all_execution_source_hashes_unchanged':True,
        'morph_lock_verified':True,'actual_aero_domain_M':db.M[[0,-1]].tolist()}
    name='VERIFIED.json' if args.seed is None else f'VERIFIED_s{args.seed}.json'
    write_json(OUT/name,result);print(json.dumps(result))

if __name__=='__main__':main()

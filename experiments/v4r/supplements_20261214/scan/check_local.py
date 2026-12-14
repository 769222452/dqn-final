"""Isolated local diagnostics, never included in the 5000 records."""
from pathlib import Path
import sys,os,time,json
os.environ['REACH_SRC']=str(Path(sys.argv[1]).resolve())
os.chdir(os.environ['REACH_SRC'])
from design import *
from flights import identity,check_runtime,new_env,tick,check_record,fly,reduced
from target_rl.region import _chain_job

def main():
    plans=load();meta=identity(plans); print('config and dependencies verified',meta['source']['commit'],flush=True)
    rt=check_runtime()
    print('runtime',len(rt.db.candidates),rt.db.ids[rt.start],rt.oracle_enabled,rt.lookahead_guard is None,flush=True)
    for mode in ['fixed','morph']:
        p=dict(case_id='local_diagnostic_'+mode,pair_id='local_diagnostic',mode=mode,ij=[0,0],cl=[.04,.06],w=[0.,0.])
        rec=fly(p,'local-diagnostic')
        row=reduced(rec);print('DIAGNOSTIC',json.dumps(row),flush=True)
        require(row['complete'],'a diagnostic flight did not complete')
        check_record(json.loads(canonical(rec)),p,'local-diagnostic')
        from copy import deepcopy
        bad=deepcopy(rec);bad['steps'][-1][2]=.12
        try:check_record(bad,p,'local-diagnostic')
        except RuntimeError:pass
        else:raise RuntimeError('tampering undetected')
        original=_chain_job(dict(cl=p['cl'],w=p['w']),mode=='morph')
        require(original['feasible'] and original['range_km']==row['D_km'] and original['V_end']==row['V_mps'] and original['channels']==rec['raw']['channels'],'reference mismatch')
        print('REFERENCE_AGREES',mode,flush=True)
    p=next(p for p in plans if p['mode']=='morph' and p['w'][0]>.2)
    env=new_env(p); tick(env,p)
    require(env.ledger and env.ledger[0][3]==p['w'][0],'nonzero w')
    print('NONZERO_W_CHECK',env.t,env.n_switches,flush=True)
if __name__=='__main__':main()

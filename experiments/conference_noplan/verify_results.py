"""Validate frozen no-planning policy, preserved physical identity and all evidence."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from collections import Counter
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.conference_noplan import core as C
from experiments.conference_noplan.run import choose

def main():
    out=ROOT/'runs/g42_noplan_20261206';p=C.load(Path(__file__).with_name('PROTOCOL.json'))
    frozen=C.load(out/'FROZEN.json');fh=C.sha(out/'FROZEN.json')
    for field,name in [('controller_sha256','frozen_controller.json'),('development_sha256','DEVELOPMENT.json'),('identity_sha256','identity.json')]:
        assert frozen[field]==C.sha(out/name),field
    for path,digest in C.load(out/'identity.json')['files'].items():assert C.sha(ROOT/path)==digest,path
    fc=C.load(out/'frozen_controller.json')
    assert fc['reference_trajectory'] is None and fc['protocol_sha256']==C.sha(Path(__file__).with_name('PROTOCOL.json'))
    assert C.load(out/'EVALUATE_STARTED.json')['time_unix']>frozen['freeze_time_unix']
    selected=choose(C.load(out/'DEVELOPMENT.json'))
    assert (selected['gamma_set_deg'],selected['T_s'])==(frozen['gamma_set_deg'],frozen['T_s'])
    world=C.make_world(p);mission,db,plant,k=world
    checked=0;max_actual_error=0.;max_command_error=0.;failures=Counter();controllers={}
    for path in sorted((out/'development').glob('*/*/summary.json'))+sorted((out/'evaluation').glob('*/summary.json')):
        r=C.load(path);tp=path.with_name('trajectory.npz');assert C.sha(tp)==r['trajectory_sha256']
        z=dict(np.load(tp,allow_pickle=False));n=len(z['alpha'])
        assert z['x'].shape==(n+1,4) and z['feedback_diagnostics'].shape==(n,8) and len(z['t'])==n+1 and n%6==0
        x0=np.array(mission.data['initial_state']['x_h_V_gamma_s'],float)
        x0[:2]+=[r['scenario']['offset_h_m'],r['scenario']['offset_V_mps']]
        np.testing.assert_array_equal(x0,z['x'][0]);assert r['geometry']==p['geometry']
        for name in ['geometry_changes','offline_planning_calls','reference_trajectory_reads','online_OCP_calls','RL_calls','TVLQR_calls',
                     'future_prediction_calls','lookahead_calls','certifier_calls','corrector_calls','emergency_takeovers']:assert r[name]==0
        key=r['gamma_set_deg'],r['T_s']
        if key not in controllers:controllers[key]=C.Controller(world,*key)
        controller=controllers[key];a=z['alpha']
        assert a.min()>=controller.lo-1e-12 and a.max()<=controller.hi+1e-12
        assert abs(np.diff(np.r_[mission.data['initial_state']['alpha_rad'],a])).max()<=controller.max_step+1e-12
        for slot in sorted({0,n-6}):
            replay=plant.integrate(z['x'][slot],a[slot:slot+6],np.arange(7)*.5,k,k,0.,0.,.5)
            error=float(abs(replay['x']-z['x'][slot+1:slot+7]).max());assert error<1e-9
            max_actual_error=max(error,max_actual_error)
            previous=mission.data['initial_state']['alpha_rad'] if slot==0 else a[slot-1]
            commands,_=controller.block(z['x'][slot],previous)
            error=float(abs(commands-a[slot:slot+6]).max());assert error<1e-12
            max_command_error=max(error,max_command_error)
        margin=min(float(z['dense_margins'].min()),float(z['actual_margins'].min()))
        assert abs(margin-r['min_margin'])<1e-12
        assert abs(r['range_km']-(z['x'][-1,3]-x0[3])/1000)<1e-10
        if r['completed']:assert z['t'][-1]==300 and margin>=-1e-7
        else:
            assert r['failure'] is not None
            if r['scenario']['split']=='test':failures.update(r['failure']['violations'])
        checked+=1
    assert checked==149 and fh==C.sha(out/'FROZEN.json')
    result={'status':'VERIFIED','cases_checked':checked,'max_actual_replay_error':max_actual_error,
      'max_command_replay_error':max_command_error,'frozen_before_test':True,'physical_identity_unchanged':True,
      'test_failure_constraints':dict(failures),'aero_mach_domain':db.M[[0,-1]].tolist(),
      'no_planned_reference':True,'frozen_sha256':fh}
    C.write(out/'NUMERICAL_VERIFICATION.json',result);print(result)

if __name__=='__main__':main()

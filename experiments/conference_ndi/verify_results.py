"""Recheck frozen identities and raw flight evidence without tuning the controller."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from collections import Counter
from pathlib import Path
import sys
import hashlib
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.conference_ndi.run import load,choose
from experiments.conference_ndi import controller as N
from experiments.conference_classical import core as C

def main():
    out=ROOT/'runs/g42_ndi_20261206';p=load(Path(__file__).with_name('PROTOCOL.json'))
    frozen=load(out/'FROZEN.json');fh=C.sha(out/'FROZEN.json')
    for field,path in [('tracker_sha256',out/'frozen_tracker.npz'),('development_sha256',out/'DEVELOPMENT.json'),
      ('identity_sha256',out/'identity.json'),('protocol_sha256',Path(__file__).with_name('PROTOCOL.json'))]:
        assert frozen[field]==C.sha(path),field
    identity=load(out/'identity.json');postprocessing_changes={}
    for rel,digest in identity['files'].items():
        current=C.sha(ROOT/rel)
        if current!=digest and (ROOT/rel).resolve()==Path(__file__).resolve():
            # Preserve the execution identity. Only this post-run verifier was
            # corrected (receipt filename); validate its exact recorded version.
            original=subprocess.check_output(['git','show',identity['git_head']+':'+Path(rel).as_posix()],cwd=ROOT)
            assert hashlib.sha256(original).hexdigest()==digest
            postprocessing_changes[rel]={'run_version_sha256':digest,'verification_version_sha256':current,
                                         'reason':'correct EVALUATION_STARTED to EVALUATE_STARTED; no flight code or data changes'}
        else:assert current==digest,rel
    assert C.sha(out/'plan/reference.npz')==p['reference']['sha256']
    assert load(out/'EVALUATE_STARTED.json')['time_unix']>frozen['freeze_time_unix']
    chosen=choose(load(out/'DEVELOPMENT.json'))
    assert (chosen['T_s'],chosen['zeta'])==(frozen['T_s'],frozen['zeta'])
    world=C.make_world(p);mission,db,plant,geometry,_,_=world
    ref=dict(np.load(out/'frozen_tracker.npz',allow_pickle=False));trackers={}
    checked=0;max_replay_error=0.;max_control_error=0.;failures=Counter()
    for path in sorted((out/'development').glob('*/*/summary.json'))+sorted((out/'evaluation').glob('*/summary.json')):
        r=load(path);tp=path.with_name('trajectory.npz');assert C.sha(tp)==r['trajectory_sha256']
        z=dict(np.load(tp,allow_pickle=False));n=len(z['alpha'])
        assert len(z['t'])==n+1 and z['x'].shape==(n+1,4) and n%6==0
        assert z['feedback_diagnostics'].shape==(n,7)
        x0=np.array(mission.data['initial_state']['x_h_V_gamma_s'],float)
        x0[:2]+=[r['scenario']['offset_h_m'],r['scenario']['offset_V_mps']]
        np.testing.assert_array_equal(z['x'][0],x0)
        assert r['geometry']==p['geometry']
        for field in ['geometry_changes','RL_calls','TVLQR_calls','online_OCP_calls','lookahead_calls','corrector_calls','certifier_calls','emergency_takeovers']:assert r[field]==0
        lim=mission.data['limits'];alpha=z['alpha']
        assert alpha.min()>=max(db.A[0],lim['alpha_rad'][0])-1e-12
        assert alpha.max()<=min(db.A[-1],lim['alpha_rad'][1])+1e-12
        assert abs(np.diff(np.r_[mission.data['initial_state']['alpha_rad'],alpha])).max()<=lim['alpha_rate_radps']*.5+1e-10
        key=(r['T_s'],r['zeta'])
        if key not in trackers:trackers[key]=N.Tracker(world,ref,*key)
        for k in sorted({0,n-6}):
            replay=plant.integrate(z['x'][k],alpha[k:k+6],np.arange(7)*.5,geometry,geometry,0.,0.,.5)
            err=float(abs(replay['x']-z['x'][k+1:k+7]).max());max_replay_error=max(max_replay_error,err)
            assert err<1e-9
            prev=mission.data['initial_state']['alpha_rad'] if k==0 else alpha[k-1]
            command,_=trackers[key].block(z['x'][k],prev,k)
            err=float(abs(command-alpha[k:k+6]).max());max_control_error=max(max_control_error,err)
            assert err<1e-12
        margin=min(float(z['dense_margins'].min()),float(z['actual_margins'].min()))
        assert abs(margin-r['min_margin'])<1e-12
        assert abs(r['range_km']-(z['x'][-1,3]-x0[3])/1000)<1e-10
        if r['completed']:assert z['t'][-1]==300 and margin>=-1e-7
        else:
            assert r['failure'] is not None
            if r['scenario']['split']=='test':failures.update(r['failure']['violations'])
        checked+=1
    assert checked==149
    nominal=dict(np.load(out/'evaluation/nominal/trajectory.npz',allow_pickle=False))
    np.testing.assert_allclose(nominal['x'],ref['x'],atol=1e-6,rtol=1e-11)
    assert fh==C.sha(out/'FROZEN.json')
    result={'status':'VERIFIED','cases_checked':checked,'maximum_actual_replay_error':max_replay_error,
      'maximum_control_replay_error':max_control_error,'nominal_reference_recovered':True,
      'test_violation_counts':dict(failures),'frozen_before_test':True,'source_assets_unchanged':True,
      'aero_mach_domain':[float(db.M[0]),float(db.M[-1])],'frozen_sha256':fh,
      'postprocessing_only_changes':postprocessing_changes}
    C.write(out/'NUMERICAL_VERIFICATION.json',result);print(result)

if __name__=='__main__':main()

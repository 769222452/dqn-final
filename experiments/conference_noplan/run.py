"""No-planning calibration and frozen evaluation, separated by data split."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.conference_noplan import core as C

def choose(trials):
    return max(trials,key=lambda r:(sum(c['completed'] for c in r['cases']),np.mean([c['G'] for c in r['cases']])))

def identity(p):
    # Only execution files enter resume identity; postprocessing is separately versioned.
    paths=[Path(__file__),Path(C.__file__),Path(__file__).with_name('PROTOCOL.json')]
    paths+=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*'))
    paths+=[ROOT/p['snapshot']/'manifest.json',ROOT/p['snapshot']/'aerodynamics/p2_grid.npz',ROOT/p['evaluation']['scenarios']]
    return {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      'files':{f.relative_to(ROOT).as_posix():C.sha(f) for f in sorted(set(paths)) if f.is_file()},
      'python':platform.python_version(),'numpy':np.__version__}

def calibrate(world,p,out):
    dev=p['control']['development_offsets_h_V'];tests=C.load(ROOT/p['evaluation']['scenarios'])['test']
    assert not set(map(tuple,dev)).intersection((s['offset_h_m'],s['offset_V_mps']) for s in tests)
    trials=[]
    for gamma in p['control']['gamma_candidates_deg']:
        for T in p['control']['T_candidates_s']:
            controller=C.Controller(world,gamma,T);trial={'gamma_set_deg':gamma,'T_s':T,'cases':[]}
            for i,(dh,dv) in enumerate(dev):
                s={'scenario_id':'dev_%02d'%i,'offset_h_m':dh,'offset_V_mps':dv,'split':'development'}
                r=C.fly(world,p,controller,s,out/'development'/('gamma_%g_T_%g'%(gamma,T))/s['scenario_id'])
                trial['cases'].append(r)
            trials.append(trial);C.write(out/'DEVELOPMENT_PARTIAL.json',trials)
            print('development gamma=%g T=%g completed=%d/9 mean_G=%.9f'%(gamma,T,sum(r['completed'] for r in trial['cases']),np.mean([r['G'] for r in trial['cases']])),flush=True)
    selected=choose(trials);C.write(out/'DEVELOPMENT.json',trials)
    C.write(out/'frozen_controller.json',{'type':p['control']['type'],'gamma_set_deg':selected['gamma_set_deg'],
       'T_s':selected['T_s'],'geometry':p['geometry'],'observation_period_s':3.,'reference_trajectory':None,
       'protocol_sha256':C.sha(Path(__file__).with_name('PROTOCOL.json'))})
    C.write(out/'FROZEN.json',{'freeze_time_unix':time.time(),'gamma_set_deg':selected['gamma_set_deg'],
       'T_s':selected['T_s'],'test_results_used':False,'controller_sha256':C.sha(out/'frozen_controller.json'),
       'development_sha256':C.sha(out/'DEVELOPMENT.json'),'identity_sha256':C.sha(out/'identity.json')})
    print('Frozen gamma=%g T=%g'%(selected['gamma_set_deg'],selected['T_s']),flush=True)

def evaluate(world,p,out):
    f=C.load(out/'FROZEN.json');assert C.sha(out/'frozen_controller.json')==f['controller_sha256']
    controller=C.Controller(world,f['gamma_set_deg'],f['T_s']);scenes=C.load(ROOT/p['evaluation']['scenarios']);cases=[]
    for split,group in [('nominal',[scenes['nominal']]),('test',scenes['test'])]:
        for s in group:
            r=C.fly(world,p,controller,dict(s,split=split),out/'evaluation'/s['scenario_id']);cases.append(r)
            print('evaluation %d/41 %s %s %.6f km'%(len(cases),s['scenario_id'],r['outcome'],r['range_km']),flush=True)
    C.write(out/'EVALUATION.json',{'frozen_sha256':C.sha(out/'FROZEN.json'),'expected':41,'cases':cases})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['calibrate','evaluate','all'])
    ap.add_argument('--out',type=Path,default=ROOT/'runs/g42_noplan_20261206');a=ap.parse_args();out=a.out
    p=C.load(Path(__file__).with_name('PROTOCOL.json'));out.mkdir(parents=True,exist_ok=True);ident=identity(p)
    if (out/'identity.json').exists():assert C.load(out/'identity.json')==ident,'Identity changed'
    else:C.write(out/'identity.json',ident)
    start=time.perf_counter();world=C.make_world(p)
    for stage in (['calibrate','evaluate'] if a.stage=='all' else [a.stage]):
        marker=out/(stage.upper()+'_STARTED.json');done=out/(stage.upper()+'_COMPLETE.json')
        if done.exists():continue
        if marker.exists():raise RuntimeError('Review prior partial stage before retry: '+stage)
        tick=time.perf_counter();C.write(marker,{'time_unix':time.time(),'identity_sha256':C.sha(out/'identity.json')})
        try:
            if stage=='calibrate':calibrate(world,p,out)
            else:evaluate(world,p,out)
        except BaseException:
            C.write(out/(stage.upper()+'_ERROR.json'),{'traceback':traceback.format_exc(),'wall_s':time.perf_counter()-tick});raise
        C.write(done,{'wall_s':time.perf_counter()-tick,'time_unix':time.time()})
    C.write(out/'RUN_COMPLETE.json',{'wall_s':time.perf_counter()-start,'time_unix':time.time()})
    print('No-planning stages complete',flush=True)

if __name__=='__main__':main()

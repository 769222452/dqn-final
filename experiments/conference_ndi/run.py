"""Development-only calibration, freezing, then all 40 existing test states."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import scipy
import casadi
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.conference_classical import core as C
from experiments.conference_ndi import controller as N

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def choose(results):
    return max(results,key=lambda t:(sum(r['completed'] for r in t['cases']),np.mean([r['G'] for r in t['cases']])))

def identity(protocol):
    files=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).with_name('PROTOCOL.json'),Path(C.__file__)]
    files+=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*'))
    files+=[ROOT/protocol['snapshot']/'manifest.json',ROOT/protocol['snapshot']/'aerodynamics/p2_grid.npz',
            ROOT/protocol['evaluation']['scenarios'],ROOT/protocol['reference']['directory']/'reference.npz']
    return {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      'files':{str(f.relative_to(ROOT)):C.sha(f) for f in sorted(set(files)) if f.is_file()},
      'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'casadi':casadi.__version__}

def reference(protocol,out):
    src=ROOT/protocol['reference']['directory']
    if C.sha(src/'reference.npz')!=protocol['reference']['sha256']:raise RuntimeError('Reference identity mismatch')
    if load(src/'PLAN.json')['status']!='VALID':raise RuntimeError('Invalid offline reference')
    (out/'plan').mkdir(exist_ok=True)
    for name in ('PLAN.json','reference.npz'):shutil.copyfile(src/name,out/'plan'/name)
    C.write(out/'REFERENCE.json',{'reused':True,'source':str(src.relative_to(ROOT)),
                                'reference_sha256':C.sha(out/'plan/reference.npz'),'new_planning_wall_s':0.})

def calibrate(world,p,out):
    ref=dict(np.load(out/'plan/reference.npz',allow_pickle=False))
    test=load(ROOT/p['evaluation']['scenarios'])['test']
    dev=p['tracking']['development_offsets_h_V']
    assert not {(r['offset_h_m'],r['offset_V_mps']) for r in test}.intersection(map(tuple,dev))
    results=[]
    for T in p['tracking']['T_candidates_s']:
        for zeta in p['tracking']['zeta_candidates']:
            tracker=N.Tracker(world,ref,T,zeta)
            trial={'T_s':T,'zeta':zeta,'cases':[]}
            dest=out/'development'/('T_%g_zeta_%g'%(T,zeta))
            for i,(dh,dv) in enumerate(dev):
                scenario={'scenario_id':'dev_%02d'%i,'offset_h_m':dh,'offset_V_mps':dv,'split':'development'}
                r=N.fly(world,p,tracker,scenario,dest/scenario['scenario_id']);trial['cases'].append(r)
            results.append(trial)
            C.write(out/'DEVELOPMENT_PARTIAL.json',results)
            print('development T=%g zeta=%g completed=%d/9 mean_G=%.9f'%(T,zeta,sum(r['completed'] for r in trial['cases']),np.mean([r['G'] for r in trial['cases']])),flush=True)
    selected=choose(results)
    np.savez_compressed(out/'frozen_tracker.npz',T_s=selected['T_s'],zeta=selected['zeta'],**ref)
    C.write(out/'DEVELOPMENT.json',results)
    C.write(out/'FROZEN.json',{'T_s':selected['T_s'],'zeta':selected['zeta'],'test_results_used':False,
      'freeze_time_unix':time.time(),'tracker_sha256':C.sha(out/'frozen_tracker.npz'),
      'protocol_sha256':C.sha(Path(__file__).with_name('PROTOCOL.json')),
      'development_sha256':C.sha(out/'DEVELOPMENT.json'),'identity_sha256':C.sha(out/'identity.json')})
    print('FROZEN '+json.dumps(load(out/'FROZEN.json')),flush=True)

def evaluate(world,p,out):
    frozen=load(out/'FROZEN.json')
    assert C.sha(out/'frozen_tracker.npz')==frozen['tracker_sha256']
    ref=dict(np.load(out/'frozen_tracker.npz',allow_pickle=False))
    tracker=N.Tracker(world,ref,frozen['T_s'],frozen['zeta'])
    scenes=load(ROOT/p['evaluation']['scenarios']);cases=[]
    for split,group in [('nominal',[scenes['nominal']]),('test',scenes['test'])]:
        for s in group:
            scenario=dict(s,split=split)
            r=N.fly(world,p,tracker,scenario,out/'evaluation'/s['scenario_id']);cases.append(r)
            print('evaluation %d/41 %s %s %.6f km'%(len(cases),s['scenario_id'],r['outcome'],r['range_km']),flush=True)
    C.write(out/'EVALUATION.json',{'frozen_sha256':C.sha(out/'FROZEN.json'),'expected':41,'cases':cases})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['reference','calibrate','evaluate','all'])
    ap.add_argument('--out',type=Path,default=ROOT/'runs/g42_ndi_20261206');args=ap.parse_args()
    p=load(Path(__file__).with_name('PROTOCOL.json'));out=args.out;out.mkdir(parents=True,exist_ok=True)
    current=identity(p)
    if (out/'identity.json').exists():assert load(out/'identity.json')==current,'Experiment identity changed'
    else:C.write(out/'identity.json',current)
    start=time.perf_counter();world=C.make_world(p)
    for stage in (['reference','calibrate','evaluate'] if args.stage=='all' else [args.stage]):
        complete=out/(stage.upper()+'_COMPLETE.json');marker=out/(stage.upper()+'_STARTED.json')
        if complete.exists():continue
        if marker.exists():raise RuntimeError('Review partial stage before rerun: '+stage)
        tick=time.perf_counter();C.write(marker,{'time_unix':time.time(),'identity_sha256':C.sha(out/'identity.json')})
        try:
            if stage=='reference':reference(p,out)
            elif stage=='calibrate':calibrate(world,p,out)
            else:evaluate(world,p,out)
        except BaseException:
            C.write(out/(stage.upper()+'_ERROR.json'),{'traceback':traceback.format_exc(),'wall_s':time.perf_counter()-tick});raise
        C.write(complete,{'wall_s':time.perf_counter()-tick,'time_unix':time.time()})
    C.write(out/'RUN_COMPLETE.json',{'wall_s':time.perf_counter()-start,'time_unix':time.time()})
    print('NDI requested stages complete',flush=True)

if __name__=='__main__':main()

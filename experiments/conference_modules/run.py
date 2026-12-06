"""Run only the missing, paired frozen-policy execution-layer ablation."""
from __future__ import annotations
import argparse
from copy import deepcopy
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from experiments.conference_300s_g42.common import runtime, sha256, canonical_hash, write_json
from experiments.conference_300s_g42.policy_stage import _evaluate_worker, bind, load, SEEDS, FEATURE_DEFINITION

EVIDENCE=ROOT/'evidence/conference/20261206_module_studies'
OUT=ROOT/'runs/conference_modules_20261206'
INPUTS=EVIDENCE/'inputs'

def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()

def source_hashes():
    result={p.relative_to(ROOT).as_posix():sha256(p) for directory in
            ['src','configs','experiments/conference_300s_g42']
            for p in sorted((ROOT/directory).rglob('*')) if p.is_file() and
            p.suffix in ('.py','.json','.yaml','.yml') and '__pycache__' not in p.parts}
    for name in ['run.py','PROTOCOL.json','__init__.py']:
        p=Path(__file__).with_name(name);result[p.relative_to(ROOT).as_posix()]=sha256(p)
    return result

def copy_identical(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if sha256(src)!=sha256(dst): raise ValueError('Different existing input: '+str(dst))
    else: shutil.copyfile(src,dst)

def prepare(source):
    source=Path(source)
    frozen=load(source/'FROZEN.json')
    for item in frozen['policies']:
        p=source/item['path']
        if sha256(p)!=item['sha256']: raise ValueError('Frozen policy SHA mismatch')
        copy_identical(p,INPUTS/item['path'])
    for p in (source/'surrogate').rglob('*'):
        if p.is_file() and (p.name.startswith('controller.') and 'pending' not in p.name or 'qualification' in p.parts):
            copy_identical(p,INPUTS/p.relative_to(source))
    copy_identical(source/'FROZEN.json',INPUTS/'FROZEN.json')
    if sha256(INPUTS/'surrogate/controller.npz')!=frozen['model_sha256']: raise ValueError('Model SHA mismatch')
    bind(INPUTS/'MANIFEST.json',{p.relative_to(INPUTS).as_posix():sha256(p) for p in sorted(INPUTS.rglob('*'))
                                 if p.is_file() and p.name!='MANIFEST.json'})

def paired_configs(model):
    full=runtime(model,False,'surrogate')
    ablated=runtime(model,False,'physics_baseline')
    check=deepcopy(ablated);check['physical']['primary_controller']='surrogate'
    if check!=full: raise ValueError('Ablation altered more than the primary controller')
    return {'full':full,'ablated':ablated}

def jobs():
    frozen=load(INPUTS/'FROZEN.json')
    for rel,digest in load(INPUTS/'MANIFEST.json').items():
        if sha256(INPUTS/rel)!=digest: raise ValueError('Input changed: '+rel)
    scenario=load(ROOT/'experiments/conference_300s_g42/scenarios.json')['nominal']
    configs=paired_configs(INPUTS/'surrogate/controller.npz')
    env={'python':platform.python_version(),'platform':platform.platform(),
         'packages':{n:importlib.metadata.version(n) for n in ['numpy','scipy','casadi']},
         'threads':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}}
    base={'source_commit':revision(),'source_files':source_hashes(),'environment':env,
          'input_manifest_sha256':sha256(INPUTS/'MANIFEST.json'),
          'protocol_sha256':sha256(Path(__file__).with_name('PROTOCOL.json')),
          'aero_sha256':sha256(ROOT/'data/geometry_f8d2000b/aerodynamics/p2_grid.npz')}
    run_identity=OUT/'RUN_IDENTITY.json'
    if run_identity.exists():
        prior=load(run_identity)
        base['source_commit']=prior['source_commit']
        if base!=prior: raise ValueError('Run identity mismatch; preserve existing results')
    else: bind(run_identity,base)
    result=[]
    for seed in SEEDS:
        path=INPUTS/f'frozen/morph_s{seed}.json';bundle=load(path)
        item=next(x for x in frozen['policies'] if x['mode']=='morph' and x['seed']==seed)
        if sha256(path)!=item['sha256'] or bundle['features']!=FEATURE_DEFINITION: raise ValueError('Policy identity mismatch')
        for label,cfg in configs.items():
            ident={**base,'runtime':cfg,'policy_sha256':sha256(path),'seed':seed,'scenario':scenario,
                   'primary_controller':cfg['physical']['primary_controller']}
            result.append((str(OUT/label/f's{seed}'),cfg,ident,bundle['chain'],scenario,label,seed,'morph'))
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--source');parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int);args=parser.parse_args()
    if args.command=='prepare':prepare(args.source);return
    selected=[j for j in jobs() if args.seed is None or j[6]==args.seed]
    OUT.mkdir(parents=True,exist_ok=True)
    before=time.perf_counter();results=[]
    with mp.get_context('spawn').Pool(min(args.workers,len(selected))) as pool:
        for r in pool.imap_unordered(_evaluate_worker,selected,chunksize=1):
            results.append(r)
            print(json.dumps({'method':r['method'],'seed':r['seed'],'completed':r['completed'],
                'range_km':r['range_km'],'wall_s':r['wall_s'],'progress':len(results),'total':len(selected)}),flush=True)
    name='SMOKE' if args.seed is not None else 'COMPLETE'
    write_json(OUT/(name+'.json'),{'source_commit':revision(),'wall_s':time.perf_counter()-before,
                                 'expected':len(selected),'cases':results})

if __name__=='__main__':main()

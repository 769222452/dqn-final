"""Frozen I/R03 morphing research entry. One process per worker, P by default."""
from pathlib import Path
import argparse, gzip, hashlib, json, os, sys
from functools import lru_cache

HERE = Path(__file__).resolve().parent
LOCK = 'ff07fadfdf038d7f02c4f5302bb34ffc943ec7c502dd723f60459304e37f784d'

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def check(ok, why):
    if not ok:
        raise ValueError(why)

def verify_profile(root=HERE):
    raw = (root/'retained.json').read_bytes()
    check(sha(raw) == LOCK, 'unexpected selector profile')
    p = json.loads(raw)
    for name, expected in p['files'].items():
        check(sha((root/name).read_bytes()) == expected, 'selector drift: '+name)
    return p

def select(profile, arm=None):
    arm = profile['default'] if arm is None else arm
    check(arm in ('P','A'), 'only retained P or explicit reference A')
    return arm

@lru_cache(maxsize=1)
def runtime():
    # Use the same local native adapter as the verified V4R experiment.
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
    ops=HERE.parents[3]/'curriculum_ops/paired_open_maps_20261226/matched48/teach29'
    check((ops/'backend.py').is_file(), 'requires the V4R local runtime at '+str(ops))
    sys.path.insert(0,str(ops))
    import common,backend
    common.HERE=HERE
    saved=Path.cwd()
    try:
        f,native,identity=backend.start()
        import base30 as engine
        import selector32
        import study
        pin=json.loads((ops/'paired17/design.json').read_bytes())
        check(identity==pin['backend'] and f.MORPH and f.PAIRED,'wrong runtime')
        p=verify_profile()
        check(pin['driver']==p['driver'] and f.c.PIN==p['physics'] and f.digest(f.c.CFG)==p['cfg'],'driver or physics')
        check(engine.H==p['model']==f.model(engine.H)['sha256'] and
              p['opening']==study.digest(engine.D['opening']) and
              f.c.CFG['actions']['morph_levels']==p['levels'],'model or level table')
        return engine,selector32,native,identity
    finally:
        os.chdir(saved)

def run(x,arm=None):
    """Accept a V4R fit-stream L2 row, never an old ablation-panel label as a switch."""
    p=verify_profile()
    tag=select(p,arm)
    check(x['split']=='fit' and str(x['seed']).isdecimal(),'expected a fit-stream L2 task')
    v,m,native,backend=runtime()
    case=v.case_of(x)
    u=m.run(case,tag)
    native.assert_clean()
    result=v.verify(u,x,'I',None)
    m.check_map(u['data'],'six',v.c.CFG['actions'])
    binding=dict(profile=LOCK,arm=tag,case=case,backend=backend,entry=sha(Path(__file__).read_bytes()),
                 model=p['model'],opening=p['opening'],opening_applied=v.pol.applies(v.D,u['decisions'][0]['obs']))
    return dict(id=v.digest(binding),binding=binding,record=u)

def smoke(arm):
    p=verify_profile()
    tag=select(p,arm)
    expected=json.loads(gzip.decompress((HERE/'evidence'/('smoke_'+tag+'.gz')).read_bytes()))
    seed=str(expected['data']['row']['seed'])
    tasks=json.loads((HERE/'evidence/pre32.json').read_bytes())['cases']
    x=next(q for q in tasks if q['seed']==seed)
    u=run(x,arm)
    a,b=u['record'],expected
    check(a['decisions']==b['decisions'],'student or state snapshot drift')
    for key in ('requests','plans','execution','steps'):
        check(a['data'][key]==b['data'][key],key)
    r=a['data']['row']
    for key in ('hit','G','n_switches','min_margin','dD_km','dV_mps'):
        check(r[key]==b['data']['row'][key],key)
    print(json.dumps(dict(arm=tag,id=u['id'],seed=seed,steps=len(a['data']['execution']),
                          switches=r['n_switches'],hit=r['hit'],exact_local_replay=True)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('A','P'))
    parser.add_argument('--smoke',action='store_true')
    options=parser.parse_args()
    if options.smoke:
        smoke(options.arm)
    else:
        print('profile verified',LOCK,'selected',select(verify_profile(),options.arm))

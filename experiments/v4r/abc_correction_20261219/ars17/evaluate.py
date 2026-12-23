"""Matched complete episodes after final parameter freeze. Never pick a round on hold/dev."""
import csv
import io
import math
from .search import *

SPLITS=('fit','hold','dev')
NREP=20000

def eval_design():
    return dict(run=experiment(),script=file_sha256(Path(__file__)),n_boot=NREP,seed=SPEC['bootstrap_seed'],
                panels=list(SPLITS),gate=SPEC['gate'],unit='same target and L2 field; paired final minus v15',
                replay='first three fit IDs after restoring final weights from disk',official_test=False)

def paired(a,b,index):
    n=len(a)
    check(n==len(b)>0 and [r['case_id'] for r in a]==[r['case_id'] for r in b],'not paired')
    check(len(set(r['seed'] for r in a))==n,'duplicate disturbance')
    check([(r['target_range_km'],r['target_speed_mps'],r['seed']) for r in a]==
          [(r['target_range_km'],r['target_speed_mps'],r['seed']) for r in b],'cohort drift')
    d=np.asarray([[int(y['hit'])-int(x['hit']),y['G']-x['G']] for x,y in zip(a,b,strict=True)])
    change=d.mean(axis=0)
    rng=np.random.default_rng([SPEC['bootstrap_seed'],index])
    samples=d[rng.integers(0,n,(NREP,n))].mean(axis=1)
    ci=np.quantile(samples,[.025,.975],axis=0)
    gain=[r['seed'] for r,h in zip(a,d[:,0]) if h>0]
    loss=[r['seed'] for r,h in zip(a,d[:,0]) if h<0]
    miss=[r['seed'] for r,t in zip(a,b) if not (r['hit'] or t['hit'])]
    bad=[t['seed'] for r,t in zip(a,b) if t['failed'] and not r['failed']]
    physical=[t['seed'] for r,t in zip(a,b) if t['physical_violation'] and not r['physical_violation']]
    m=len(gain)+len(loss)
    pv=min(1.,2.*sum(math.comb(m,i) for i in range(min(len(gain),len(loss))+1))/2**m)
    return dict(n=n,gained=len(gain),lost=len(loss),both_hit=n-m-len(miss),both_miss=len(miss),
                gained_seeds=gain,lost_seeds=loss,both_miss_seeds=miss,new_failures=bad,new_violations=physical,
                hit_delta=float(change[0]),hit_delta_ci95=ci[:,0].tolist(),mcnemar_exact_two_sided=pv,
                mean_delta_G=float(change[1]),mean_delta_G_ci95=ci[:,1].tolist(),
                G_up=int(sum(d[:,1]>0)),G_same=int(sum(d[:,1]==0)),G_down=int(sum(d[:,1]<0)),
                gate=bool(change[0]>0 and change[1]>0 and not bad and not physical))

def metrics(data):
    rows=[x['row']for x in data]
    summary=c.summary(rows)
    summary.update(physical=sum(r['physical_violation'] for r in rows),failed=sum(r['failed'] for r in rows),
                   inference_ms_per_plan=1000*sum(r['controller']['inference_wall_s']for r in rows)/
                                         sum(r['controller']['cycles']for r in rows),
                   worst_margin=min(r['min_margin']for r in rows if r['min_margin'] is not None),
                   episodes_by_miss_reason=dict(Counter(miss_reason(r) for r in rows if not r['hit'])))
    return summary

def miss_reason(r):
    if r['failed']:return r['failure_category']
    if r['hit']:return 'HIT'
    if abs(r['dD_km'])>5 and abs(r['dV_mps'])>25:return 'BOTH'
    return 'RANGE' if abs(r['dD_km'])>5 else 'SPEED'

def differences(a,b):
    def first(x,y,keys):
        for i,(r,t) in enumerate(zip(x,y)):
            if any(r[k]!=t[k] for k in keys):return r['t']
        if len(x)!=len(y):return (x if len(x)>len(y) else y)[min(len(x),len(y))]['t']
        return None
    u,v=a['requests'],b['requests']
    s,t=a['execution'],b['execution']
    return dict(first_plan_change_s=next((x[0]for x,y in zip(a['plans'],b['plans'])if x!=y),None),
                first_request_change_s=first(u,v,['action']),first_w_change_s=first(u,v,['requested_w']),
                first_cl_change_s=first(u,v,['delta_cl']),
                first_execution_change_s=first(s,t,['certified_cl','source','target','committed']),
                first_geometry_change_s=first(s,t,['source','target']),same_path=a['steps']==b['steps'])

def table(split,k,u,v,fit):
    a,b=u['row'],v['row']
    row=dict(split=split,case_id=a['case_id'],seed=k,used_in_search=k in fit,
             target_range_km=a['target_range_km'],target_speed_mps=a['target_speed_mps'],
             delta_hit=int(b['hit'])-int(a['hit']),delta_G=b['G']-a['G'],**differences(u,v))
    for role,r in zip(('v15','final'),(a,b)):
        row[role+'_reason']=miss_reason(r)
        for name in ('hit','G','dD_km','dV_mps','range_km','V_end','t_end','min_margin','n_switches',
                     'failed','physical_violation','failure_category','wall_s'):
            row[role+'_'+name]=r[name]
        row[role+'_file_sha256']=file_sha256(path(role,k))
    return row

def report(split,frozen,execute):
    p=get_model('final')
    keys=ids(split)
    used=set(frozen['fit_used'])
    check(used<=set(ids('fit')) and len(used)==48,'training cases')
    a=[get_data('v15',k,parent())for k in keys]
    b=[get_data('final',k,p)for k in keys]
    output=[table(split,k,x,y,used) for k,x,y in zip(keys,a,b,strict=True)]
    for x,y in zip(a,b):
        check(x['plans'][0]==y['plans'][0] and x['steps'][:16]==y['steps'][:16] and
              x['requests'][:4]==y['requests'][:4] and x['execution'][:16]==y['execution'][:16],
              'initial 48 s drift')
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(output[0]),lineterminator='\n')
    w.writeheader();w.writerows(output)
    target=OUT/(split+'_pairs.csv')
    buf=stream.getvalue().encode('utf-8-sig')
    if execute:c.atom(target,buf)
    check(target.read_bytes()==buf,'pair table drift')
    r=dict(split=split,protocol=digest(eval_design()),freeze=digest(frozen),table=file_sha256(target),
           v15=metrics(a),final=metrics(b),
           pair=paired([u['row'] for u in a],[u['row']for u in b],SPLITS.index(split)),
           changed={name:sum(x[name] is not None for x in output)for name in output[0]if name.startswith('first_')},
           same_path=sum(x['same_path']for x in output))
    if split=='fit':
        r['strata']={}
        for i,(name,flag) in enumerate([('searched',True),('unused_by_ars',False)]):
            g,h=[[z['row'] for z in panel if (z['row']['seed'] in used)==flag]for panel in (a,b)]
            r['strata'][name]=dict(v15=c.summary(g),final=c.summary(h),pair=paired(g,h,3+i))
    target=OUT/(split+'_report.json')
    if execute:save(target,r)
    check(load(target)==r,'report drift')
    print('MATCHED',split,r['v15']['hit'],r['final']['hit'],r['pair']['gained'],r['pair']['lost'],r['pair']['mean_delta_G'],flush=True)
    return r

def evaluate(execute):
    check(load(OUT/'eval_design.json')==eval_design(),'evaluation code or design changed')
    rec=search(False)
    check(get_model('final')==policy(rec['theta']) and rec['policy']==get_model('final')['sha256'],'policy changed')
    results={}
    for split in SPLITS:
        keys=ids(split)
        if execute:
            if split!='fit':run([('v15',k)for k in keys])
            run([('final',k)for k in keys])
        results[split]=report(split,rec,execute)
    smoke=ids('fit')[:3]
    if execute:
        save(OUT/'policies/reload.json',get_model('final'))
        run([('reload',k)for k in smoke])
    check(get_model('reload')==get_model('final'),'reload')
    for k in smoke:equivalent(get_data('reload',k,get_model('reload')),get_data('final',k,get_model('final')))
    for role in ('v15','final','reload'):
        expected={path(role,k) for k in (smoke if role=='reload' else CASES)}
        check(expected==set(path(role,0).parent.glob('*.gz')),'extra rows')
    ok=all(results[split]['pair']['gate'] for split in ('hold','dev'))
    release=dict(policy=rec['policy'],protocol=digest(eval_design()),reload_match=smoke,passes_screen=ok,
                 results={s:digest(r)for s,r in results.items()},replaced_parent=False,official_test_used=False)
    if execute:save(OUT/'release.json',release)
    check(load(OUT/'release.json')==release,'release drift')
    print('SCREEN',ok,flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(OUT/'eval_design.json',eval_design())
        print('EVALUATION',digest(eval_design()))
    elif mode in ('run','verify'):evaluate(mode=='run')
    else:raise ValueError(mode)

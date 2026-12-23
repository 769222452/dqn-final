"""Freeze an initial routing rule, then check it on previously unobserved paired cases."""
from .run import *
TEST=dict(seed=2026122327,first=45596000,targets=120,L2_per_target=2,
          rule='At t=0 calculate original legacy forecast with unchanged lift. For predicted range overshoot >5 km use guard throughout, else w2 throughout. No subsequent change of branch.',
          comparisons='zero vs route, paired hit count primary, G, safety, switch cost. Also execute w2 separately if route selects guard. Else its trajectory is already present. Guard if inactive equals zero.',
          sampling='independent U[2225,2275] km x U[1400,1500] m/s; shared target within each adjacent pair',
          formal_test=False,training=False,previous='d5601a2cd9f4afc4a569569a4a98e02b3ae083c02829434298ef281aff19c211')
def cohort():
    rng=np.random.default_rng(TEST['seed']);out={}
    for j in range(TEST['targets']):
        s,v=float(rng.uniform(2225,2275)),float(rng.uniform(1400,1500))
        for i in range(2):
            k=TEST['first']+j*2+i;name=f'center17_confirm_{k}_0'
            out[k]=dict(case_id=name,target_id=name,scenario_id=f'L2_{k}',scenario=c.asdict(c.scenario('L2',k,c.CFG)),
                slot=0,split='confirm',stream=17,target=dict(name=name,range_km=s,speed_mps=v))
    other=[*CASES.values(),*old.CASES.values()]
    distinct=lambda a:{(x['target']['range_km'],x['target']['speed_mps'])for x in a}
    check(len(out)==240 and len(distinct(out.values()))==120 and not distinct(out.values())&distinct(other)
          and not set(out)&{x['scenario']['seed']for x in other},'overlap')
    return out
CO=cohort()
def source():
    return {n:file_sha256(SRC/n)for n in ('confirm.py','confirm.sh','confirm.sbatch')}
def prep():
    hist=prepare()
    check(hist['design']=='c314be7174e5aae9b8a6074bcffb55a58852f06b665ced91130e086e91dfc51f','frozen design')
    return dict(schema='confirm17/1',design=TEST,files=source(),prior=hist,cases=digest(list(CO.values())),
                revision=(SRC/'confirm_commit.txt').read_text().strip())
def initial(case,p):
    c.clear()
    env=ca.Flight(case,True)
    if not env.pred_valid:return None
    actor=ca.Student(env,p)
    obs=pc.observe(env,actor.learned,pc.U0)
    u=actor.plan(env)
    return [obs.tolist(),u.tolist(),forecast(model()['legacy']['heads']['0'],0,obs,u)]
def branch(record):
    if record is not None:
        x,u,y=record
        check(np.allclose(forecast(model()['legacy']['heads']['0'],0,x,u),y,atol=1e-10,rtol=0),'forecast')
    return 'guard' if record is not None and record[2][0]>5. else 'w2'
def worker(arm,k,p,key,out):
    case=CO[k];CASES[k]=case
    try:
        pre=initial(case,p)if arm=='route'else None
        select=branch(pre)if arm=='route'else 'zero'
        roles=[(arm,select)]+([('w2','w2')]if select=='guard'else[])
        rows=[]
        for name,role in roles:
            path=out/'flights'/name/f'{k}.json.gz'
            check(not path.exists()and not(out/'STOP').exists(),'duplicate or stopped')
            d=run_flight(p,role,k);validate(d,p,role,k)
            if role=='guard':
                check(d['gate']['guard']==pre[:2]and d['gate']['lift'][4]==.5 and d['gate']['lift'][3]==pre[2],'route guard')
            if role=='w2'and pre is not None:check(d['trace'][0][1:]==pre[:2],'original launch')
            z=dict(key=key,case=case,arm=name,mode=role,pre=pre,data=d,digest=digest(d))
            save(path,z);check(load(path)==z,'write')
            rows.append(dict(arm=name,mode=role,**summary(k,d,file_sha256(path))))
        return rows,os.getpid()
    finally:del CASES[k]
def go(item):
    return worker(*item,MEM['p'],MEM['key'],ROOT)
def main():
    spec=prep()
    if sys.argv[1]=='preflight':
        save(c.BASE/'preflight_confirm.json',spec);print('READY',digest(spec));return
    check(sys.argv[1]=='run' and int(os.environ['SLURM_CPUS_PER_TASK'])==96 and len(os.sched_getaffinity(0))>=96,'allocation')
    check(not ROOT.exists() and spec==load(c.BASE/'preflight_confirm.json'),'occupied or drift')
    key=digest(spec);job=os.environ['SLURM_JOB_ID']
    save(ROOT/'protocol.json',spec);save(ROOT/'cohorts.json',list(CO.values()))
    save(ROOT/f'allocation_{job}.json',dict(job=job,protocol=key,affinity=sorted(os.sched_getaffinity(0))))
    items=[(m,k)for k in CO for m in ('zero','route')];save(ROOT/'queues'/'confirm.json',[list(x)for x in items])
    records={m:{}for m in ('zero','route','w2')};pids=set();i=0;start=time.perf_counter()
    print('START confirm',len(items),flush=True)
    with ProcessPoolExecutor(max_workers=96,mp_context=get_context('spawn'),initializer=init,initargs=(key,))as pool:
        fs=[pool.submit(go,x)for x in items]
        try:
            for j,f in enumerate(as_completed(fs),1):
                q,pid=f.result();pids.add(pid)
                for r in q:
                    m=r['arm'];k=r['seed'];check(k not in records[m],'duplicate')
                    records[m][k]=r;i+=1
                    print('FLIGHT confirm',j,len(items),i,m,k,int(r['hit']),r['category'],pid,round(r['seconds'],2),round(time.perf_counter()-start,2),flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
    check(set(records['zero'])==set(records['route'])==set(CO)and set(records['w2'])=={k for k,v in records['route'].items()if v['mode']=='guard'},'missing')
    check(i==len(list((ROOT/'flights').glob('*/*.json.gz'))),'physical count')
    save(ROOT/'receipts'/'confirm.json',dict(tag='confirm',protocol=key,records={m:[a[k]for k in sorted(a)]for m,a in records.items()}))
    for m,a in records.items():print('END confirm',m,sum(r['hit']for r in a.values()),len(a),sum(r['failed']for r in a.values()),flush=True)
    save(ROOT/'complete.json',dict(job=job,protocol=key,workers=len(pids),flights=i,elapsed=time.perf_counter()-start,accessed_test=False))
    print('COMPLETE',i,len(pids),flush=True)
if __name__=='__main__':main()

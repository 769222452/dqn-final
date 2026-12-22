"""Secondary external-panel comparison: apply the frozen median, no new control law."""
from .protocol import *
from . import consensus as median, replication as rp
from .rollouts import run_list
from .panels import compare_selected
from .evaluate import compare
from .verify_trials import verify_outcome
def design():
    return dict(secondary=True,reason='Both methods tied on original development; compare without fitting.',
                cohort=rp.binding(),median=median.sealed(),parent=PARENT_SHA,
                code=file_sha256(Path(__file__)),comparison=file_sha256(HERE/'panels.py'),
                selection=False,training=False,test_access=False,
                outcomes=['paired hit change','mean G change','failures'],rng=RULE['bootstrap'])
@lru_cache(None)
def sealed():
    check(digest(design())==digest(read(ROOT/'secondary_design.json')),'changed design')
    return digest(design())
def fly(k):
    c.clear();case=rp.panel()[k];tic=time.perf_counter()
    env=ca.Flight(case,True);cl0=env.cl_t;actor=median.Robust(env);plans=[]
    while not env.done:env.step(original.step(actor,env,plans))
    f=original.finish(env,actor,plans,case,'diagnostic_consensus',tic)
    f.update(cl0=cl0,policy=PARENT_SHA)
    return dict(k=k,identity=sealed(),flight=f,heads=actor.history)
def verify(k,z):
    check(k in rp.SEEDS and z['k']==k and z['identity']==sealed(),'supplemental identity')
    f=z['flight'];original.validate(f,rp.panel()[k]);verify_outcome(f)
    check(f['policy']==PARENT_SHA and f['row']['method']=='diagnostic_consensus','wrong method')
    check(len(z['heads'])==len(f['plans'])-1,'missing replans')
    for j,r in enumerate(z['heads'],1):
        t,u=f['plans'][j];prev=np.array(f['plans'][j-1][1])
        h=median.outputs(np.array(r['obs']),prev)
        check(t==48*j==r['t'] and r['heads']==h.tolist() and
              r['median']==u==np.median(h,axis=0).tolist(),'consensus drift')
    return f
def path(k):return ROOT/'secondary'/f'{k}.json.gz'
def job(k):
    sealed()
    if not path(k).exists():
        z=fly(k);verify(k,z);save(path(k),z)
    f=verify(k,unpack(path(k)))
    return k,f['row']['hit']
def report():
    prior=read(ROOT/'replication_report.json')
    check(prior['binding']==rp.binding(),'original replication changed')
    check(set((ROOT/'secondary').glob('*.json.gz'))=={path(k) for k in rp.SEEDS},'wrong denominator')
    a,b,d,rows,hashes={},{},{},[],{}
    for k in rp.SEEDS:
        check(prior['files'][str(k)]==file_sha256(rp.path(k)),'invalid v15 or direct')
        doc=unpack(rp.path(k))
        p=doc['baseline']['flight'];q=verify(k,unpack(path(k)));hashes[str(k)]=file_sha256(path(k))
        check(p['case']==q['case']==rp.panel()[k] and p['plans'][0]==q['plans'][0] and p['steps'][:16]==q['steps'][:16] and
              p['requests'][:4]==q['requests'][:4] and p['execution'][:16]==q['execution'][:16],'different prefix')
        a[k]=p['row'];b[k]=q['row'];d[k]=doc['direct']['flight']['row']
        rows.append(dict(k=k,base=a[k]['hit'],direct=d[k]['hit'],median=b[k]['hit'],
            base_G=a[k]['G'],direct_G=d[k]['G'],median_G=b[k]['G'],category=b[k]['failure_category'],
            margin=b[k]['min_margin'],dD=b[k]['dD_km'],dV=b[k]['dV_mps'],switches=b[k]['n_switches']))
    s=compare(a,b,rp.SEEDS);diff=compare_selected(a,b)
    check(s['gains']==diff['gains'] and s['losses']==diff['losses'] and s['before']==prior['before'],'difference mismatch')
    s.update(identity=sealed(),base=c.summary(list(a.values())),candidate=c.summary(list(b.values())),
              ci95=diff['ci'],mcnemar_exact=diff['p'],median_minus_direct=compare_selected(d,b),
              recovered=[k for k in rp.SEEDS if not a[k]['hit'] and b[k]['hit']],
              lost=[k for k in rp.SEEDS if a[k]['hit'] and not b[k]['hit']],
              diagnostic_only=True,test_access=False,files=hashes)
    write_table('secondary_pairs.csv',rows);save(ROOT/'secondary_report.json',s)
    print({k:v for k,v in s.items()if k not in ('files','base','candidate')},flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(ROOT/'secondary_design.json',design());print(sealed())
    elif mode in ('run','verify'):
        if mode=='run':run_list(list(rp.SEEDS),job)
        report()
    else:raise ValueError(mode)

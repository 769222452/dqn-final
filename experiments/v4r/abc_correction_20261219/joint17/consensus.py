"""Robustness check for generation drift. No new fitting, no test access and no promotion."""
from .protocol import *
from .rollouts import run_list
from .evaluate import baseline,compare
from math import comb
VERSIONS=tuple(range(11,16))

def definition():
    v15=model(15)
    for v in VERSIONS:
        x=model(v)
        for key in ('delta','bounds','phases','certifier_q_margin','drag_model','seed'):
            check(x[key]==v15[key],'actors incompatible: '+key)
    return dict(run=identity(),script=file_sha256(Path(__file__)),models=[(v,model(v)['sha256'])for v in VERSIONS],
                initial=15,correction='componentwise median of the last five bounded outputs, same state and plan',
                diagnostic_only=True,training=False,test_access=False,
                splits={p:keys(p) for p in ('hold','dev')})
@lru_cache(None)
def sealed():
    data=read(ROOT/'consensus_design_v2.json')
    check(digest(data)==digest(definition()),'changed setup')
    return digest(data)
@lru_cache(None)
def networks():
    sealed()
    return tuple((*pc.feature_scale(model(i),initial=False),
                  [np.asarray(q,float) for q in model(i)['correction_head']])for i in VERSIONS)
def outputs(obs,prev):
    params=model(15)
    d=np.asarray(params['delta'],float);lo,hi=np.asarray(params['bounds'],float)
    check(np.isfinite(obs).all(),'invalid observation')
    patches=np.asarray([pc.squash(pc.forward(net,((obs-mu)/sigma)[None,:])[0][0],-d,d)
                     for mu,sigma,net in networks()])
    return np.clip(prev+patches,lo,hi)
class Robust(ca.Student):
    def __init__(self,env):
        super().__init__(env,model(15));self.history=[]
    def plan(self,env):
        if self.u is None:return super().plan(env)
        check(env.morph and self.morph,'wrong mode')
        obs=pc.observe(env,self.learned,self.u)
        predictions=outputs(obs,self.u)
        target=np.median(predictions,axis=0)
        check(np.all(np.abs(target-self.u)<=self.delta+1e-12),'delta limit')
        self.history.append(dict(t=int(env.t),obs=obs.tolist(),heads=predictions.tolist(),median=target.tolist()))
        return ca._plan(target,True)
def fly(k):
    c.clear();tic=time.perf_counter()
    env=ca.Flight(CASES[k],True);cl0=env.cl_t;actor=Robust(env);plans=[]
    while not env.done:
        a=original.step(actor,env,plans)
        env.step(a)
    z=close(env,actor,plans,k,'diagnostic_consensus',tic,cl0)
    return dict(identity=sealed(),k=k,flight=z,heads=actor.history)
def verify(k,z):
    check(z['identity']==sealed() and z['k']==k and k in keys('hold')+keys('dev'),'invalid trial')
    d=z['flight'];verify_roll(d,k)
    check(len(z['heads'])==len(d['plans'])-1,'unverified plans')
    diff=[];boundary=[]
    for j,r in enumerate(z['heads'],1):
        t,actual=d['plans'][j]
        check(t==r['t']==48*j,'cycle mismatch')
        u=np.asarray(d['plans'][j-1][1])
        h=outputs(np.array(r['obs']),u);median=np.median(h,axis=0)
        check(h.tolist()==r['heads'] and median.tolist()==r['median']==actual,'median mismatch')
        idx=phase(t)+3
        v=h[-1,idx]
        if nearest_index(W,v)!=nearest_index(W,median[idx]):
            diff.append(t)
            if min(abs(v-mid) for mid in (.1,.3,.5,.7,.9))<=.02+1e-12:boundary.append(t)
    return diff,boundary
def path(k):
    return ROOT/('consensus_'+CASES[k]['split'])/f'{k}.json.gz'
def job(k):
    p=path(k)
    if not p.exists():
        z=fly(k);verify(k,z);save(p,z)
    z=unpack(p)
    a,b=verify(k,z)
    return k,z['flight']['row']['hit'],len(a),len(b)
def report(split):
    prev=baseline(split);ids=keys(split)
    check({path(k) for k in ids}==set((ROOT/('consensus_'+split)).glob('*.json.gz')),'denominator')
    new={};ref={};rows=[];files={}
    for k in ids:
        z=unpack(path(k));files[str(k)]=file_sha256(path(k))
        flips,close_edges=verify(k,z)
        d=z['flight'];a=prev[k]
        check(a['plans'][0][0]==d['plans'][0][0]==0 and
              np.allclose(a['plans'][0][1],d['plans'][0][1],rtol=0,atol=1e-12),'initial network drift')
        for col in ('action','requested_w','delta_cl'):
            check([r[col] for r in d['requests'][:4]]==[r[col] for r in a['requests'][:4]],'early command drift')
        for col in ('target','source','certified_index','channel'):
            check([r[col] for r in d['execution'][:16]]==[r[col] for r in a['execution'][:16]],'early execution drift')
        check(np.max(np.abs(np.asarray([r[2:8] for r in d['steps'][:16]])-
                            np.asarray([r[2:8] for r in a['steps'][:16]])))<1e-5,'initial trajectory mismatch')
        p=a['row'];q=d['row'];new[k]=q;ref[k]=p
        diff=[int(x['t']) for x,y in zip(d['requests'],a['requests']) if x['action']!=y['action']]
        rows.append(dict(k=k,base=p['hit'],new=q['hit'],delta_hit=int(q['hit'])-int(p['hit']),
                  G0=p['G'],G1=q['G'],delta_G=q['G']-p['G'],category0=p['failure_category'],category1=q['failure_category'],
                  dD0=p['dD_km'],dD1=q['dD_km'],dV0=p['dV_mps'],dV1=q['dV_mps'],margin0=p['min_margin'],margin1=q['min_margin'],
                  switches0=p['n_switches'],switches1=q['n_switches'],live_bin_changes=len(flips),boundary=len(close_edges),
                  cycles=len(z['heads']),first_change=diff[0] if diff else None,n_changed=len(diff),seconds=q['wall_s']))
    write_table('consensus_'+split+'_pairs.csv',rows)
    s=compare(ref,new,ids)
    deltas=np.asarray([[r['delta_hit'],r['delta_G']] for r in rows])
    draws=np.random.default_rng(RULE['bootstrap']).integers(0,len(ids),(20000,len(ids)))
    ci=np.quantile(deltas[draws].mean(axis=1),[.025,.975],axis=0).T.tolist()
    n=s['gains']+s['losses']
    s.update(frozen=sealed(),files=files,base=c.summary(list(ref.values())),candidate=c.summary(list(new.values())),ci95=ci,
             mcnemar_exact=min(1.,sum(comb(n,j)for j in range(min(s['gains'],s['losses'])+1))*2./(2**n)),
             recovered=[r['k']for r in rows if r['delta_hit']>0],lost=[r['k']for r in rows if r['delta_hit']<0],
             interventions=sum(r['n_changed']>0 for r in rows),diagnostic_only=True,test_access=False,
             changes=sum(r['live_bin_changes']for r in rows),near=sum(r['boundary']for r in rows),cycles=sum(r['cycles'] for r in rows))
    save(ROOT/('consensus_'+split+'_report.json'),s)
    print(split,{k:v for k,v in s.items() if k not in ['files','base','candidate']},flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(ROOT/'consensus_design_v2.json',definition());print(sealed())
    elif mode in ('run','verify'):
        for split in ('hold','dev'):
            if mode=='run':run_list(keys(split),job)
            report(split)
    else:raise ValueError(mode)

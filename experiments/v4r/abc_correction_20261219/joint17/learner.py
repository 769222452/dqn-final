"""Training-only one-intervention improvement. No model/cutoff selection on either evaluation panel."""
from .protocol import *
from .rollouts import validate, paths, done, ref
from collections import Counter,defaultdict
from math import asinh
import platform

FEATURE_NAMES=("height","velocity","gamma","remaining_km","current_minus_target_V",
    "rho","q","lift_estimate","drag_estimate","pred_range","pred_speed","valid_pred",
    "cl_target","last_w","request_w","w_rounding","cl_increment","tracking_gap",
    "ratio","ratio_margin","terminal_ratio","terminal_w","delta_ratio","drag_scale",
    "phase_progress","transition","change_r","abs_r","change_w","abs_w","joint",
    "initial_cl_diff","cl_gap_diff","duration","near_floor","relative_drag",
    "r_vs_range","r_vs_speed","w_vs_range","w_vs_speed","r_vs_time","w_vs_time",
    "w_vs_prior","r_vs_q","allowable_r","r_at_cap")+tuple('t'+str(t) for t in TIMES)
HP=dict(schema='joint17/decision-1',seeds=RULE['committee'],hidden=24,steps=350,
        lr=.004,l2=.006,rank=.4,ridge=30.,mix=.25,min_support=5,thresholds=[.02,.08,.15],
        risk_cut=[.15,.4],beta=1.,default=[.08,.4],outputs=['G_alt_minus_parent','miss_parent',
        'hit_change','asinh_D_difference','asinh_V_difference'],fold_seed=2317,feature_order=FEATURE_NAMES,
        scaling='standardize by checkpoint from current fold only, floor .05 and clip to 4 sd; one-hot unscaled',
        objective='G regression + within-state relative G + auxiliary miss, hit change and signed endpoint deltas',
        selection='earliest eligible opportunity, best conservative score; default thresholds if no OOF improvement',
        tune='OOF hits then delta G then fewer switches, no net hit loss or new early or physical failures, positive net hits and G',
        accept='OOF rule qualified, both hold/dev paired hit and G strict gain, no new early failures or physical violations',
        evaluation='hold, then dev diagnostic once even if rejected. No independent test access.')
def fingerprint():
    source=c.source_identity(c.ROOT)
    check(source['source_clean'] and source['commit']==c.PIN,'physics changed')
    dependencies={str(p.relative_to(c.ROOT)):file_sha256(p) for p in
          [c.ROOT/'experiments/v4r/paired_admission_20261216'/q for q in ['actors.py','contract.py']]}
    return dict(run=identity(),code=file_sha256(Path(__file__)),fit=HP,physics=dependencies,
                numpy=np.__version__,python=platform.python_version(),raw_physics=c.PIN)
def seal():
    save(ROOT/'training_design.json',fingerprint())
def features(obs,act):
    """No G, endpoint, target id, scenario key, truth field or hidden plant parameters."""
    b=obs['onboard'];t=obs['t']
    rchange=(act['r']-obs['r'])/.06
    dw=act['dw']
    dr=(act['initial_cap']-obs['r_cap'])/.06
    cdelta=(CL[act['initial_action']//6]-obs['delta'])/.0025
    dcl=(act['initial_cont_cl']-obs['raw_cl'])/.0025
    dist=float(np.clip(b[13],-3,3));speed=float(np.clip(b[14],-3,3))
    gap=(obs['raw_cl']-obs['cl_target'])/.005
    x=[b[0],b[1],b[2],b[4],b[5],b[6],b[7],b[8],b[9],dist,speed,b[18],
       b[16],b[15],obs['requested_w'],(obs['raw_w']-obs['requested_w'])*10,
       obs['delta']/.005,np.clip(gap,-4,4),obs['r'],obs['r']-obs['r_cap'],
       obs['plan'][2],obs['plan'][5],(obs['r']-obs['prev_r'])/.08,obs['estimate_scale'],
       b[17],float(obs['under_transition']),rchange,abs(rchange),dw,abs(dw),dw*rchange,cdelta,
       np.clip(dcl,-4,4),(act['end']-t)/48,float(obs['level']==0),obs['raw_w'],
       rchange*dist,rchange*speed,dw*dist,dw*speed,rchange*(1-b[3]),dw*(1-b[3]),
       dw*(obs['requested_w']-b[15]),rchange*b[7],dr,float(abs(dr)<1e-9 and abs(rchange)>0)]
    x.extend(float(t==u)for u in TIMES)
    check(len(x)==len(FEATURE_NAMES) and np.isfinite(x).all(),'feature shape')
    return np.array(x,dtype=float)
def train_record(k,e,a,base,alt):
    check(k in keys('fit') and base['seed']==alt['seed']==k,'fit only')
    o=e['obs']
    hit=int(alt['hit'])-int(base['hit'])
    dD=alt['dD_km']-base['dD_km'];dV=alt['dV_mps']-base['dV_mps']
    g=alt['G']-base['G']
    # Auxiliary endpoint changes are undefined if the mission stopped early; do not suppress failure G.
    valid=int(base['t_end']==1200 and alt['t_end']==1200 and not base['failed'] and not alt['failed'])
    y=[g,1-int(base['hit']),hit,asinh(dD/5) if valid else 0.,asinh(dV/25) if valid else 0.]
    return dict(k=k,t=o['t'],tag=a['tag'],x=features(o,a).tolist(),y=y,endpoint_valid=valid,
          base_hit=base['hit'],new_hit=alt['hit'],bad=bool((not base['failed'] and alt['failed']) or
          (not base['physical_violation'] and alt['physical_violation'])),dD=dD,dV=dV)
def dataset():
    ids=keys("fit")
    check(set((ROOT/'resolved').glob('*.json'))=={done(k) for k in ids},'incomplete cohort')
    data=[];ledger={}; tails=set()
    for k in ids:
        f=done(k)
        z=read(f);b=unpack(paths(k));base=b['base']
        check(z['run']==b['run']==identity() and b['k']==z['k']==k and file_sha256(paths(k))==z['parent'],'source')
        original.equivalence(ref(k),base)
        verify_roll(base,k)
        check([e['obs']['t']for e in b['events']]==list(TIMES),'missing checkpoint')
        ks=set()
        for e in b['events']:
            t=e['obs']['t'];check(len(set(a['tag']for a in e['actions']))==len(e['actions']),'duplicate option')
            plans=list(e['actions'])
            if {45312078:96,45312000:804,45312020:1104}.get(k)==t:plans.append(None)
            for a in plans:
                n=task_code(k,t,a['tag']if a else 'noop')+'.json.gz'
                path=ROOT/'tails'/n
                check(n not in tails and path.exists() and file_sha256(path)==z['files'][n],'missing / altered branch '+n)
                ks.add(n);tails.add(n)
                r=unpack(path)
                validate(r,b,e,a)
                if a is not None:data.append(train_record(k,e,a,base['row'],r['flight']['row']))
        check(set(z['files'])==ks,'incomplete manifest')
        ledger[str(k)]=file_sha256(f)
    check({p.name for p in (ROOT/'tails').glob('*.json.gz')}==tails,'unlisted trials')
    check(set(r['k']for r in data)==set(ids),'training coverage')
    audit=read(ROOT/'pair_audit.json')
    check(audit['run']==identity() and audit['receipts']==digest(ledger) and audit['sealed']==120
          and len(audit['noops'])==3 and audit['files']==len(tails)==3367 and len(data)==3364,'unverified training data')
    save(ROOT/'training_ledger.json',ledger)
    save(ROOT/'training_matrix.json.gz',data)
    return data,ledger
def group_info(data):
    # Equalize the influence of scenarios, then observed times, then evaluated actions.
    ind={};groups=[]
    for r in data:
        key=(r['k'],r['t'])
        groups.append(ind.setdefault(key,len(ind)))
    sizes=Counter(k for k,t in ind)
    counts=np.bincount(groups)
    w=np.array([1/(len(sizes)*sizes[r['k']]*counts[i])for r,i in zip(data,groups)])
    check(abs(sum(w)-1.)<1e-9,'weights')
    return np.array(groups),counts,w
def scale_fit(data):
    times=np.asarray([r['t'] for r in data])
    X=np.array([r['x']for r in data])
    norm={}
    last=len(TIMES)
    for t in TIMES:
        a=X[times==t]
        if len(a)==0:continue
        mu=a.mean(0);std=np.maximum(.05,a.std(0))
        mu[-last:]=0.;std[-last:]=1.
        norm[str(t)]=[mu.tolist(),std.tolist()]
    return norm
def transform(norm,t,x):
    mu,sd=norm[str(t)]
    return np.clip((np.asarray(x)-mu)/sd,-4.,4.)
def fit_net(x,y,g,n,w,valid,seed,aux=True,steps=None):
    rng=np.random.default_rng(seed)
    params=pc.init(rng,[x.shape[1],HP['hidden'],5])
    params[-2][:]=0.;params[-1][:]=w@y
    a=[np.zeros_like(q) for q in params];b=[q.copy()for q in a];history=[]
    # Weighted least squares for the original return target. Auxiliary targets never change the scored reward.
    lossweight=np.tile([1.,HP['mix'],HP['mix'],.08,.08],(len(x),1))
    if not aux:lossweight[:,1:]=0
    lossweight[:,3:]*=valid[:,None]
    for epoch in range(1,(steps or HP['steps'])+1):
        pred,h=pc.forward(params,x)
        res=pred-y
        relative=res[:,0]-(np.bincount(g,weights=res[:,0],minlength=len(n))/n)[g]
        if epoch==1 or epoch%25==0:
            history.append([epoch,float(w@(res[:,0]**2)),float(w@(relative**2))])
        grad=lossweight*res
        grad[:,0]+=HP['rank']*relative
        for i,v in enumerate(pc.backward(params,h,2*w[:,None]*grad)):
            dl=v+HP['l2']*params[i] if i%2==0 else v
            a[i]=.9*a[i]+.1*dl;b[i]=.999*b[i]+.001*dl*dl
            params[i]-=HP['lr']*(a[i]/(1-.9**epoch))/(np.sqrt(b[i]/(1.-.999**epoch))+1e-8)
    check(all(np.isfinite(q).all() for q in params),'network divergence')
    return dict(seed=seed,p=[q.tolist()for q in params],loss=history)
def fit(rows,steps=None):
    scale=scale_fit(rows)
    x=np.array([transform(scale,r['t'],r['x'])for r in rows]);y=np.array([r['y'] for r in rows])
    g,n,w=group_info(rows)
    valid=np.array([r['endpoint_valid']for r in rows])
    intercept=w@y
    weighted=x.T*(w*len(rows))
    ridge=np.linalg.solve(weighted@x+HP['ridge']*np.eye(x.shape[1]),weighted@(y-intercept))
    return dict(scale=scale,support=dict(Counter(f"{r['t']}/{r['tag']}"for r in rows)),training=sorted({r['k'] for r in rows}),
            nets=[fit_net(x,y,g,n,w,valid,seed,steps=steps)for seed in HP['seeds']],
            control=[fit_net(x,y,g,n,w,valid,seed,aux=False,steps=steps)for seed in HP['seeds']],
            ridge=ridge.tolist(),offset=intercept.tolist())
class Predict:
    def __init__(self,obj):
        self.norm=obj['scale'];self.count=obj['support']
        self.p={f:[[np.array(q)for q in m['p']]for m in obj[f]]for f in ('nets','control')}
        self.beta=np.asarray(obj['ridge']);self.offset=np.asarray(obj['offset'])
    def scores(self,t,tag,x):
        count=self.count.get(f'{t}/{tag}',0)
        if count<HP['min_support']:return dict(supported=False,count=count)
        z=transform(self.norm,t,x)
        ans=dict(supported=True,count=count)
        for f,h in self.p.items():
            y=np.array([pc.forward(p,z[None,:])[0][0]for p in h])
            check(np.isfinite(y).all(),'prediction')
            u=y.mean(0);sd=float(y[:,0].std())
            ans[f]=dict(mu=float(u[0]),sd=sd,risk=float(np.clip(u[1],0,1)),score=float(u[0]-sd*HP['beta']),
                      delta_hit=float(u[2]),aux_end=u[3:].tolist(),members=y[:,0].tolist())
        alt=z@self.beta+self.offset
        ans['ridge']=dict(mu=float(alt[0]),sd=0.,risk=float(np.clip(alt[1],0,1)),score=float(alt[0]))
        return ans

def decide(scores,method,rule):
    threshold,risk=rule
    eligible=[]
    for tag,p in scores.items():
        if not p['supported']:continue
        q=p[method]
        if q['score']>threshold and (method=='control' or q['risk']>=risk):
            eligible.append((q['score'],-WO.index(tag),tag))
    return max(eligible)[2] if eligible else None

def collect_oof(rows):
    ids=np.array(sorted(set(r['k']for r in rows)))
    splits=np.array_split(np.random.default_rng(HP['fold_seed']).permutation(ids),5)
    scored=[];used=set()
    for j,f in enumerate(splits):
        test=set(f.tolist())
        tr=[r for r in rows if r['k'] not in test]
        fitpart=fit(tr)
        check(not set(fitpart['training'])&test and not used&test,'scenario leak')
        used|=test
        save(ROOT/f'fold{j}.json.gz',dict(train=fitpart,excluded=sorted(test),split=j,design=digest(fingerprint())))
        predict=Predict(fitpart)
        for r in rows:
            if r['k'] in test:
                p=predict.scores(r['t'],r['tag'],r['x'])
                scored.append(dict(k=r['k'],t=r['t'],tag=r['tag'],fold=j,scores=p))
        print('OOF',j,len(tr),len(scored),flush=True)
    check(set(ids.tolist())==used and len(scored)==len(rows),'incomplete crossfit')
    return scored

def panel(rows,scored,method,rule):
    grid=defaultdict(dict);lookup={}
    for r in rows:lookup[(r['k'],r['t'],r['tag'])]=r
    for p in scored:grid[p['k'],p['t']][p['tag']]=p['scores']
    selected=[];decisions=[]
    for k in sorted({r['k']for r in rows}):
        for t in TIMES:
            tag=decide(grid[k,t],method,rule)
            if tag is not None:
                event=lookup[k,t,tag];selected.append(event)
                decisions.append([k,t,tag]);break
    return dict(method=method,rule=rule,selected=len(selected),new=sum(r['y'][2]>0 for r in selected),
       lost=sum(r['y'][2]<0 for r in selected),net=sum(r['y'][2]for r in selected),
       bad=sum(r['bad'] for r in selected),G=sum(r['y'][0]for r in selected)/len(set(r['k']for r in rows)),
       positive=sum(r['y'][0]>0 for r in selected),negative=sum(r['y'][0]<0 for r in selected),decisions=decisions)
def calibrate(rows,scored,method):
    options=[panel(rows,scored,method,[cut,risk]) for cut in HP['thresholds']
             for risk in ([0.] if method=='control' else HP['risk_cut'])]
    ok=[p for p in options if p['net']>0 and p['G']>0 and p['bad']==0]
    if ok:best=max(ok,key=lambda p:(p['net'],p['G'],-p['selected'],p['rule']))
    else:best=next(p for p in options if p['rule']==(HP['default'] if method!='control' else [.08,0.]))
    return dict(selected=best,qualified=bool(ok),grid=options)
def train():
    spec=fingerprint()
    check(digest(read(ROOT/'training_design.json'))==digest(spec),'design changed')
    data,ledger=dataset()
    print('verified',len(data),'paired actions',flush=True)
    scored=collect_oof(data)
    save(ROOT/'oof_rows.json.gz',scored)
    reports={m:calibrate(data,scored,m)for m in ('nets','ridge','control')}
    save(ROOT/'calibration.json',reports)
    for m,z in reports.items():print(m,z['qualified'],{k:v for k,v in z['selected'].items()if k!='decisions'},flush=True)
    final=fit(data)
    rule=reports['nets']['selected']['rule']
    frozen=dict(train=final,design=read(ROOT/'training_design.json'),ledger=digest(ledger),calibration=digest(reports),
            parent=PARENT_SHA,rule=rule,qualified=reports['nets']['qualified'],final_test=False)
    save(ROOT/'candidate.json',dict(artifact=frozen,sha256=digest(frozen)))
    print('frozen',reload_model()[0],flush=True)

@lru_cache(None)
def reload_model():
    frozen=read(ROOT/'candidate.json');d=frozen['artifact']
    check(frozen['sha256']==digest(d) and digest(d['design'])==digest(fingerprint()) and
        d['parent']==PARENT_SHA and d['ledger']==digest(read(ROOT/'training_ledger.json')) and
        d['calibration']==digest(read(ROOT/'calibration.json')) and not d['final_test']
        and set(d['train']['training'])==set(keys('fit')),'wrong release')
    return frozen['sha256'],Predict(d['train']),d['rule'],d['qualified']
if __name__=='__main__':
    if sys.argv[1:] == ['seal']:seal()
    elif len(sys.argv)==1:train()
    else:raise ValueError(sys.argv)

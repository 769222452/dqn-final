"""Pilot with mirrored Gaussian directions, complete returns and a frozen final iterate."""
from .engine import *
from collections import Counter

SPEC=dict(version="ars17-1",algorithm="scaled antithetic augmented random search, top two directions",
          algorithm_seed=172323,scenario_seed=172324,rounds=4,directions=4,elite=2,
          scale=[.08,.08,.045,.095,.07,.055],sigma=[1.,.85,.70,.55],
          alpha=[.22,.20,.18,.16],sd_floor=.02,radius=1.,trial_radius=2.5,
          group_names=["hit","miss_short_gt10","other_miss"],batch_counts=[8,2,2],
          sampling="disjoint stratified by v15 outcome on fit only; inverse sampling weights",
          update="mean of elite direction times weighted signed return contrast / std of elite returns; no update if all tied",
          metric="unchanged scalar G of complete individual task including original failures",
          selection="only last iterate is evaluated as the final policy regardless of pilot scores",
          evaluation="fit 120 then hold 40 then dev 120; both external panels are historical, no official test",
          gate="strict hit and mean G increase in hold AND dev, no new failed or physically violating case in either",
          deployment="diagnostic only, do not overwrite v15",bootstrap_seed=172325,
          full_flights=True,counterfactual_labels=False,template="v15.correction_head[-1]",
          permission="morph",test_access=False)
def design():
    return dict(spec=SPEC,simulator=seal(),script=file_sha256(Path(__file__)),parent=PARENT,
                run_id=ARCHIVE,base_counts=parent()['fit_counts'],cohorts=digest(PANELS))
@lru_cache(None)
def experiment():
    d=design()
    check(digest(d)==digest(load(OUT/'search_design.json')),'search or configuration drift')
    return digest(d)
def sample_plan():
    b=load(OUT/'fit_baseline.json')
    check(b['seal']==seal() and set(b['flights'])=={str(k)for k in ids('fit')},'baseline identity')
    groups=[[],[],[]]
    for k in ids('fit'):
        check(b['flights'][str(k)]==file_sha256(path('v15',k)),'v15 trajectory changed')
        r=get_data('v15',k,parent())['row']
        groups[0 if r['hit'] else (1 if not r['failed'] and r['dD_km']< -10. else 2)].append(k)
    check(len(groups[0])==b['hits'],'baseline drift')
    n=SPEC['rounds'];counts=SPEC['batch_counts']
    check(all(len(g)>=n*h for g,h in zip(groups,counts)),'insufficient strata, stop without resampling')
    rng=np.random.default_rng(SPEC['scenario_seed'])
    for group in groups:rng.shuffle(group)
    gauss=np.random.default_rng(SPEC['algorithm_seed'])
    records=[]
    for i in range(n):
        cohort=[];weights=[];strata=[]
        for label,g,h in zip(SPEC['group_names'],groups,counts):
            cohort.extend(g[i*h:(i+1)*h])
            strata.extend([label]*h)
            weights.extend([len(g)/len(ids('fit'))/h]*h)
        z=gauss.normal(size=(SPEC['directions'],6))
        check(abs(sum(weights)-1)<1.e-12 and len(set(cohort))==len(cohort),'batch')
        records.append(dict(number=i+1,ids=cohort,weights=weights,groups=strata,z=z.tolist()))
    all_ids=sum([d['ids']for d in records],[])
    check(len(set(all_ids))==len(all_ids) and set(all_ids)<=set(ids('fit')),'sample overlap')
    return dict(search=experiment(),baseline=digest(b),population=list(map(len,groups)),batches=records)
def offsets(theta):
    return np.asarray(theta,float)*np.asarray(SPEC['scale'])
def policy(theta):
    return shifted(offsets(theta),experiment())
def roles(batch,theta):
    i=batch['number'];names={};q=np.array(theta,float)
    for j,z in enumerate(batch['z']):
        for sign,suffix in [(1,'p'),(-1,'m')]:
            u=np.clip(q+sign*SPEC['sigma'][i-1]*np.asarray(z),-SPEC['trial_radius'],SPEC['trial_radius'])
            names[f'g{i:02}d{j+1}{suffix}']=u.tolist()
    return names
def write_policy(role,theta):
    p=policy(theta)
    f=OUT/'policies'/(role+'.json')
    save(f,p)
    check(get_model(role)==p,'wrong candidate')
    return p
def measure(role,batch,p):
    d=[get_data(role,k,p)['row']for k in batch['ids']]
    weights=np.asarray(batch['weights'])
    reward=np.array([r['G']for r in d])
    check(np.isfinite(reward).all(),'nonfinite reward')
    return dict(policy=p['sha256'],hits=sum(r['hit']for r in d),weighted_G=float(weights@reward),
                mean_G=float(reward.mean()),physical=sum(r['physical_violation']for r in d),
                failed=sum(r['failed']for r in d),case_G=reward.tolist(),
                files=[file_sha256(path(role,k)) for k in batch['ids']])
def update(batch,theta,scores):
    n=batch['number']
    pair=np.array([[scores[f'g{n:02}d{j+1}{sign}']['weighted_G'] for sign in ('p','m')]
                   for j in range(SPEC['directions'])])
    order=sorted(range(len(pair)),key=lambda j:(-float(max(pair[j])),j))
    top=order[:SPEC['elite']]
    diff=pair[top,0]-pair[top,1]
    sd=float(np.std(pair[top].ravel()))
    unit=np.mean(diff[:,None]*np.asarray(batch['z'])[top],axis=0)/max(SPEC['sd_floor'],sd)
    theta=np.asarray(theta)+SPEC['alpha'][n-1]*unit
    nxt=np.clip(theta,-SPEC['radius'],SPEC['radius'])
    check(np.isfinite(nxt).all(),'invalid step')
    return dict(theta=nxt.tolist(),offset=offsets(nxt).tolist(),elite=[j+1 for j in top],
                signed=diff.tolist(),sd=sd)
def step(batch,theta,execute):
    n=batch['number'];opts=roles(batch,theta)
    role=f'update{n:02}'
    if execute:
        for code,u in opts.items():write_policy(code,u)
        run([(code,k) for k in batch['ids'] for code in opts])
    scores={name:measure(name,batch,policy(u)) for name,u in opts.items()}
    base=measure('v15',batch,parent())
    proposal=update(batch,theta,scores)
    if execute:
        write_policy(role,proposal['theta'])
        run([(role,k) for k in batch['ids']])
    actual=measure(role,batch,policy(proposal['theta']))
    for code,v in {**opts,role:proposal['theta']}.items():
        check(get_model(code)==policy(v),'tampered weights')
        check({path(code,k) for k in batch['ids']}==set(path(code,0).parent.glob('*.gz')),'trial count')
    d=dict(batch=batch,source=experiment(),theta0=theta,probes=opts,scores=scores,base=base,
           proposal=proposal,updated=actual)
    dest=OUT/f'round{n:02}.json'
    if execute:save(dest,d)
    check(load(dest)==d,'round audit')
    print('ROUND',n,'v15',base['hits'],'update',actual['hits'],'delta G',actual['weighted_G']-base['weighted_G'],
          'offset',np.round(proposal['offset'],6),flush=True)
    return proposal['theta']
def search(execute):
    plan=sample_plan()
    if execute:save(OUT/'batches.json',plan)
    check(plan==load(OUT/'batches.json'),'batch identity')
    x=[0.]*6
    for b in plan['batches']:
        x=step(b,x,execute)
    if execute:write_policy('final',x)
    f=policy(x)
    check(f==get_model('final'),'wrong final')
    record=dict(search=experiment(),source=PARENT,theta=x,bias_shift=offsets(x).tolist(),
                original=parent()['correction_head'][-1],final=f['correction_head'][-1],
                policy=f['sha256'],plan=digest(plan),test_access=False,selected='round04',
                fit_used=sorted(sum((b['ids'] for b in plan['batches']),[])),
                trials=[file_sha256(OUT/f'round{j+1:02}.json') for j in range(SPEC['rounds'])])
    if execute:save(OUT/'frozen.json',record)
    check(load(OUT/'frozen.json')==record,'wrong freeze')
    print('FROZEN',record['policy'],flush=True)
    return record
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(OUT/'search_design.json',design())
        print('sealed',experiment())
    elif mode in ('run','verify'):search(mode=='run')
    else:raise ValueError(mode)

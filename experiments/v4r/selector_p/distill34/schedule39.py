"""Fit a small stopping policy on measured returns, including the value of delaying.

The 576 and 624 actions are chosen jointly during training. At runtime the
second decision is evaluated only after waiting; no future observation is
encoded in the first decision. A previous low-deceleration flag prevents
inadmissible use of the 624 actions outside the comparison stratum.
"""
from bench import *
from learn34 import at
import argparse, clock39 as crossed, advance39 as lead, bank37 as bank
import sparse39 as sp, prelude39 as pre, evaluate34, select35, value35, population
import improve36, improve37
SOURCES=pre.SOURCES+crossed.SOURCES+('schedule39',)
KEYS=('physical','paired','staged','pioneer','assisted')
def fixed():
    # Observable comparison: wait if the projected speed is high, then only
    # request the lighter correction when projected excess is within tolerance.
    return dict(sp.fixed(),**{'13':sp.node('light',v_lt=25.),'15':sp.node('nominal')})

def grids():
    first=[sp.fixed()['12']];second=[fixed()['13']]
    for a in ('catch','bound','catch_later','light_now'):
        for k,limits in (
              ('a_lt',[.45,.475,.50,.525,.55]),('d_lt',[-5.,0.,5.,10.,15.,20.]),
              ('v_lt',[-25.,-15.,-5.,0.,10.,25.])):
            for m in limits:
                n=sp.node(a,**{k:m})
                if n not in first:first.append(n)
        first.append(sp.node(a))
    for a in ('light','reserve','speed','steady','wait1','coast'):
        for k,limits in (('d_lt',[0.,5.,10.,20.]),('v_lt',[-15.,0.,10.,25.,40.])):
            for m in limits:
                n=sp.node(a,**{k:m})
                if n not in second:second.append(n)
        second.append(sp.node(a))
    return [None]+first,[None]+second

def attach(groups):
    spec,rows,ids=pre.attach(groups)
    data={r['seed']:r for r in rows}
    for g in groups:
        kind='clock_'+g;plan=read(D/'runs'/kind/'plan.json')
        check(plan==crossed.design(g) and plan['aux']==spec['ramp'],'clock binding')
        extra=verified(kind,True)
        ids[kind]=extra[0]
        check({x['seed']+'_B'for x in plan['tasks']}==set(extra[1]),'timing denominator')
        uid,rs=verified(g,True)
        for x in population.cases(g):
            s=x['seed'];q=data[s];key=s+'_I'
            ok=12 in q['menu']
            check(ok==(s+'_B'in extra[1]),'timing support')
            if ok:
                u=unpack(uid,key,rs[key]['sha'])
                bank.verify_extra(x,u,s+'_B',q,extra,crossed)
                q['menu'][12]=tuple(q['menu'][12])+crossed.ARMS
            if not ok:q['menu'].pop(13,None)
            elif 13 in q['menu']:
                # A measured but outside-exposure alternative is excluded.
                aa=tuple(a for a in q['menu'][13] if a in improve36.ARMS)
                if aa:q['menu'][13]=aa
                else:q['menu'].pop(13)
    return spec,rows,ids

def decide(rule,j,x,arms):
    choice=rule.get(str(j))
    if choice and choice['arm'] in arms and sp.applies(x,choice['limits']):return choice['arm']
    return None

def offline(model,row):
    first=pre.apply_rules(model['early'],row['lead'])
    if first:return first
    for j,aa in sorted(row['menu'].items()):
        a=decide(model['schedule'],j,row['criteria'][j],aa)
        if a:return a
    return None

def actor(m):
    spec=m['spec'];programs=bank.program_table(spec);hours=bank.clock(spec)
    for a in crossed.ARMS:
        programs[a]=crossed.program(a,spec['ramp'])
        hours[a]=12
    for a in lead.ARMS:
        programs[a]=lead.program(a,spec['ramp'])
    co=np.asarray(spec['coast']['coef'])
    check(all(hours[n['arm']]==int(i) for i,n in m['schedule'].items()),'invalid dispatch clock')
    check(all(n['arm']in lead.ARMS and n['arm']!='lead_plain'for n in m['early']),'lead arm')
    def act(hist,p):
        chosen=next((a for _,_,a in hist if a),None)
        if chosen:return programs[chosen](hist,p)
        j=p.tick
        if j==lead.START and m['early'] and lead.eligible(p):
            a=pre.apply_rules(m['early'],sp.point(p,hist[-1][0],co))
            if a:return programs[a](hist,p)
        n=m['schedule'].get(str(j))
        if not n:return p.student,None
        if j==12 and not improve37.eligible(p):return p.student,None
        if j==13 and not (improve37.eligible(hist[12][0]) and improve36.eligible(p)):return p.student,None
        a=n['arm']
        if a not in crossed.ARMS and not bank.enabled(a,p):return p.student,None
        if not sp.applies(sp.point(p,hist[-1][0],co),n['limits']):return p.student,None
        return programs[a](hist,p)
    return act

def solve(rows,late):
    # Precompute the actual return obtained after waiting. The action codes
    # for observations at 624 must be zero if 576 was outside the opening.
    a,b=grids()
    table_rows=[dict(r,menu={j:v for j,v in r['menu'].items() if j>13})for r in rows]
    wait=[sp.predict(dict(rules=[late],votes=1),r) for r in table_rows]
    names=sorted({x for r in rows for j,aa in r['menu'].items() if j in (12,13)for x in aa}|{x for x in wait if x})
    codes={x:i+1 for i,x in enumerate(names)}
    grid=np.zeros((len(names)+1,len(rows),4))
    base=np.asarray([codes.get(x,0) for x in wait],int)
    for i,r in enumerate(rows):
        for j in (12,13):
            for arm in r['menu'].get(j,()):grid[codes[arm],i]=sp.delta(r,arm)
        if base[i]:grid[base[i],i]=sp.delta(r,wait[i])
    def masks(j,nodes):
        return np.array([[codes[n['arm']] if n and n['arm']in r['menu'].get(j,()) and
                          sp.applies(r['criteria'][j],n['limits'])else 0 for r in rows] for n in nodes],int)
    first=masks(12,a);second=masks(13,b)
    later=np.where(second,second,base)
    keys=sorted({r['tile']for r in rows})
    tile=np.array([[float(r['tile']==k) for k in keys]for r in rows])
    tile/=np.sqrt(tile.sum(axis=0));tile*=len(rows)/tile.sum()
    score=-np.inf;selected=None
    for i,early in enumerate(first):
        acts=np.where(early,early,later)
        s,returns,w,l,h,nt=sp.assess(acts,grid,tile,True,True)
        k=int(np.argmax(s))
        if s[k]>score+1.e-9:
            score=float(s[k])
            selected=dict(late)
            if a[i]:selected['12']=a[i]
            if b[k]:selected['13']=b[k]
            info=dict(index=[i,k],tried=len(a)*len(b),objective=score,G=float(returns[k]),
                      gain=int(w[k]),lost=int(l[k]),unsafe=int(h[k]),positive_tiles=int(nt[k]))
    check(selected is not None,'a safe null alternative is required')
    m=dict(schedule=selected,early=[])
    z=np.asarray([sp.delta(r,offline(m,r))for r in rows])
    check(abs(info['G']-z[:,0].sum())<1.e-7 and info['gain']==int((z[:,1]>0).sum())
         and not np.any(z[:,1]<0) and not np.any(z[:,2]),'runtime policy differs from selection')
    return selected,info

def train(rows):
    check(len(rows)==len({r['seed']for r in rows}),'rows')
    restricted=[dict(r,menu={j:a for j,a in r['menu'].items() if j>13})for r in rows]
    late,steps=sp.fit(restricted,True)
    schedule,trace=solve(rows,late)
    scheduled=dict(schedule=schedule,early=[])
    physical=dict(schedule=fixed(),early=[])
    def learn(m):
        return pre.fit_rules(rows,pre.paired(rows,lambda r:offline(m,r)))
    more,rec=learn(scheduled)
    conservative,baseline_log=learn(physical)
    return {'physical':physical,'paired':scheduled,
         'staged':dict(schedule=schedule,early=more['protect']),
         'pioneer':dict(schedule=schedule,early=more['adaptive']),
         'assisted':dict(schedule=fixed(),early=conservative['protect'])},dict(
              late=steps,mid=trace,early=rec,physical_early=baseline_log)

def run(name,groups,freeze=None):
    check(name.isidentifier() and name!='confirm','identity')
    spec,rows,ids=attach(groups)
    full,trace=train(rows)
    if freeze:
        m=dict(**full[freeze],spec=spec)
        b=evaluate34.freeze(name,m,'schedule39',SOURCES,ids,dict(algorithm=freeze,groups=groups,n=len(rows),
                reward_fit=freeze!='physical',trace=trace if freeze!='physical'else None))
        print(name,b['policy_sha'])
        return
    samples=[];folds=[]
    for fold,trainset,test in value35.folds(rows):
        check(not {r['tile']for r in trainset}&{r['tile']for r in test},'split')
        models,log=train(trainset)
        for r in test:
            for k,m in models.items():
                a=offline(m,r)
                samples.append(select35.score(r,k,a,fold))
        folds.append(dict(fold=fold,models=models,log=log))
    output=D/'reports'/name
    table(output/'crossfit.csv',samples)
    stats=select35.summarize(samples)
    table(output/'scores.csv',stats)
    for g in groups:table(output/(g+'.csv'),select35.summarize([x for x in samples if x['run']=='energy_'+g]))
    save(output/'definition.json',dict(code=evaluate34.codebook(SOURCES),source=ids,groups=groups,
        models=full,trace=trace,folds=folds,scope='development of options from training groups only'))
    for r in stats:
        print(*(r[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe')))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('groups',nargs='+',choices=population.LEARN)
    parser.add_argument('--freeze',choices=KEYS)
    args=parser.parse_args()
    run(args.name,args.groups,args.freeze)

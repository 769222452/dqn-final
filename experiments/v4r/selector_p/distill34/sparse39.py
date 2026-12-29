"""Small policy class trained on entire paired closed-loop option returns.

Only the first selected program is ever run. If the rule waits, the student
follows its own plan, and the next comparison is made on its new observation.
Outcome tables are strictly separated from the online feature path.
"""
from bench import *
from collections import Counter
from learn34 import at
import argparse
import bank37 as bank, coast37, select35, value35, evaluate34, population
from response34 import variables
SOURCES=bank.SOURCES+('sparse39',)
TICKS=(12,13,15,16,17,19,21)
METHODS=('forecast','locked','trade','council','unanimous')
REJECT=('CERTIFICATION_REJECTED','EXECUTION_REJECTED')

def point(p,prev,coef):
    check(prev.tick+1==p.tick,'history boundary')
    k,a,t=variables(p.obs)
    d,v,_,_=coast37.demands(p.obs,coef)
    dec=(prev.obs[1]-p.obs[1])*800./48.
    k1=k+.5*(a-dec)*t*48./1000.
    return dict(a=a,k=k,r=p.student[1],d=d,v=v,next=k1)

def node(arm,**limits):
    return dict(arm=arm,limits=limits)

def applies(t,l):
    # The case-sensitive suffix sets the exact half-space. Included endpoints
    # are specified for the physical r threshold only.
    for key,u in l.items():
        name,op=key.split('_')
        if op=='gt' and not t[name]>u:return False
        if op=='lt' and not t[name]<u:return False
        if op=='ge' and not t[name]>=u:return False
        if op=='abs' and not abs(t[name])>u:return False
        if op=='or' and not (abs(t[name])>u or t['a']>1.20):return False
        check(op in ('gt','lt','ge','abs','or'),'unexpected cut')
    return True

def fixed():
    # Physics comparator without a terminal return selector. All active
    # actions are also required to pass their respective exposure tests.
    return {'12':node('catch',v_lt=0.),
            '15':node('nominal',k_lt=-12.,r_ge=.90),
            '16':node('pace',a_gt=.90,next_lt=-2.),
            '17':node('trim',a_gt=.90,k_or=1.5)}

def space():
    cut={j:[] for j in TICKS}
    for a in ('catch','bound'):
        cut[12].extend(node(a,v_lt=c) for c in (-25.,-15.,-5.,0.,10.,25.))
        cut[12].extend(node(a,d_lt=c) for c in (0.,5.,10.,15.))
        cut[12].extend(node(a,a_lt=c) for c in (.45,.48,.50,.52,.54,.56))
        cut[12].append(node(a))
    for a in ('coast','wait1','light','reserve','speed','steady'):
        cut[13].extend(node(a,v_lt=c) for c in (-25.,-10.,0.,15.))
        cut[13].extend(node(a,d_lt=c) for c in (0.,5.,10.))
    for a in ('centered','prepared','rising','ample','nominal','urgent'):
        for r in (.0,.85,.90):
            cut[15].extend(node(a,r_ge=r,k_lt=k) for k in (-20.,-12.,-8.,-5.))
    for j,a in ((13,'earlier'),(15,'release'),(16,'pace')):
        for c in (.8,.9,1.,1.15):
            for bound in (-15.,-8.,-4.,-2.,0.,4.):
                cut[j].append(node(a,a_gt=c,next_lt=bound))
    for j,a in ((17,'trim'),(17,'joint'),(17,'sustain'),(19,'soft'),(21,'late_trim')):
        for c in (.75,.90,1.,1.10):
            for k in (0.,1.5,3.,6.,10.):
                cut[j].append(node(a,a_gt=c,k_or=k))
            for k in (-5.,-2.,0.,2.):
                cut[j].append(node(a,a_gt=c,k_lt=k))
    for j,r in fixed().items():check(r in cut[int(j)],'missing comparator')
    return cut

def attach(groups):
    spec,rows,ids=bank.build(groups,True,True)
    coef=np.asarray(spec['coast']['coef'])
    data={r['seed']:r for r in rows}
    check(len(data)==len(rows),'duplicate seed')
    for g in groups:
        check(g in population.LEARN,'training partition only')
        uid,rs=verified(g,True)
        for x in population.cases(g):
            r=data[x['seed']];key=x['seed']+'_I'
            seq=unpack(uid,key,rs[key]['sha'])['decisions']
            r['criteria']={j:point(at(seq[j]),at(seq[j-1]),coef) for j in r['menu']}
    return spec,rows,ids

def first(model,j,t,arms):
    votes=Counter()
    for rule in model['rules']:
        n=rule.get(str(j))
        if n and n['arm'] in arms and applies(t,n['limits']):
            votes[n['arm']]+=1
    return next((a for a,count in votes.items() if count>=model['votes']),None)

def predict(model,r):
    for j in sorted(r['menu']):
        a=first(model,j,r['criteria'][j],r['menu'][j])
        if a:return a
    return None

def actor(m):
    spec=m['spec'];programs=bank.program_table(spec);clock=bank.clock(spec)
    check(len(m['rules'])/2<m['votes']<=len(m['rules']),'ambiguous voting')
    coef=np.asarray(spec['coast']['coef'])
    def act(hist,p):
        selected=next((a for _,_,a in hist if a),None)
        if selected:return programs[selected](hist,p)
        j=p.tick
        if j not in TICKS:return p.student,None
        arms=[a for a,h in clock.items() if h==j and bank.enabled(a,p)]
        if not arms:return p.student,None
        t=point(p,hist[-1][0],coef)
        a=first(m,j,t,arms)
        if not a:return p.student,None
        ans,event=programs[a](hist,p)
        check(event==a and a in arms,'nonlocal program')
        return ans,a
    return act

def outcome(r,a):
    # An unchanged execution can be used to evaluate a *policy* but is never
    # counted as a measured action advantage or as support for an improvement.
    b=r['base']
    if not a:return b
    z=r['trials'][a]
    if z['status']=='UNCHANGED':
        check(z['adv'] is None and (z['hit'],z['G'])==(b['hit'],b['G']),'no-op integrity')
        return b
    check(z['status']=='MEASURED' and z['adv']==z['G']-b['G'],'missing outcome')
    return z

def delta(r,a):
    b=r['base'];z=outcome(r,a)
    danger=(z['violation']>b['violation'] or z['time']<1200<=b['time'] or
            (z['reason'] in REJECT and b['reason'] not in REJECT))
    return (z['G']-b['G'],z['hit']-b['hit'],float(danger),int(a is not None))

def matrix(rows):
    # Every array entry is an actual continuation, or the identical original
    # response. Off-support entries are never used as gains.
    arms=sorted({a for r in rows for aa in r['menu'].values() for a in aa})
    codes={a:i+1 for i,a in enumerate(arms)}
    grid=np.zeros((len(arms)+1,len(rows),4),float)
    rules=space();masks={}
    for q,r in enumerate(rows):
        for j,aa in r['menu'].items():
            for a in aa:grid[codes[a],q]=delta(r,a)
    for j in TICKS:
        masks[j]=np.array([[codes[v['arm']] if v['arm'] in r['menu'].get(j,())
                and applies(r['criteria'][j],v['limits']) else 0 for r in rows]for v in rules[j]],int)
    return rules,masks,grid

def assess(actions,grid,tiles,locked,raw=False):
    check(actions.ndim==2 and grid.shape[1]==len(tiles)==actions.shape[1],'paired rows')
    out=grid[actions,np.arange(len(tiles))]
    gain,diff,harm,used=(out[:,:,i] for i in range(4))
    win=(diff>0).sum(axis=1);loss=(diff<0).sum(axis=1)
    g=(gain@tiles)
    pos=(g>1.e-8).sum(axis=1)
    # Stability cost measures concentration across task tiles. It is a
    # training regularizer, not a confidence interval or a new flight score.
    merit=g.sum(axis=1)-.40*np.linalg.norm(g,axis=1)-2.*loss-.010*used.sum(axis=1)
    allow=(harm.sum(axis=1)==0)&(win>loss)&(pos>=2)&(merit>0)
    allow&=(loss==0) if locked else (win>=12*loss)
    idle=(used.sum(axis=1)==0)
    score=np.where(allow|idle,merit,-np.inf)
    if raw:return score,gain.sum(axis=1),win,loss,harm.sum(axis=1),pos
    return score

def fit(rows,locked=True):
    check(len(rows)>0 and len(rows)==len({r['seed'] for r in rows}),'training keys')
    keys=sorted({r['tile'] for r in rows})
    tiles=np.array([[float(r['tile']==k) for k in keys] for r in rows])
    rules,masks,grid=matrix(rows)
    # A tile occurring 10 times has collectively sqrt(10) times the weight
    # of a singleton, with the mean scenario weight fixed to one.
    tiles/=np.sqrt(tiles.sum(axis=0))
    tiles*=len(rows)/tiles.sum()
    path={j:np.zeros(len(rows),int)for j in TICKS}
    chosen={};trace=[];score=0.
    for sweep in range(4):
        improved=False
        for j in (TICKS[::-1] if sweep%2==0 else TICKS):
            before=np.zeros(len(rows),int);after=before.copy()
            for tick in TICKS[::-1]:
                if tick==j:continue
                v=before if tick<j else after
                v[:]=np.where(path[tick],path[tick],v)
            opts=np.vstack((np.zeros(len(rows),int),masks[j]))
            active=np.where(before,before,np.where(opts,opts,after))
            z,g,w,l,h,p=assess(active,grid,tiles,locked,True)
            index=int(np.argmax(z));m=float(z[index])
            if m<=score+1.e-9:continue
            score=m;improved=True;path[j]=opts[index].copy()
            if index:
                chosen[str(j)]=rules[j][index-1]
            else:chosen.pop(str(j),None)
            trace.append(dict(sweep=sweep,tick=j,action=chosen.get(str(j)),objective=m,
               G=float(g[index]),gain=int(w[index]),loss=int(l[index]),harm=int(h[index]),tiles=int(p[index])))
        if not improved:break
    model=dict(rules=[chosen],votes=1)
    a=np.asarray([delta(r,predict(model,r)) for r in rows])
    check(not np.any(a[:,2]) and (not locked or not np.any(a[:,1]<0)),'empirical protection')
    if trace:
        t=trace[-1]
        check(abs(t['G']-sum(a[:,0]))<1.e-7 and t['gain']==sum(a[:,1]>0)and t['loss']==sum(a[:,1]<0),
              'table and executable policy disagree')
    return chosen,trace

def family(rows):
    tight,trace=fit(rows,True);loose,trail=fit(rows,False)
    # Split by whole task cells. A vote is on today's action, never on the
    # best completed trajectory or another model's future decisions.
    sub=[fit(train,True)[0]for i,train,test in value35.folds(rows)]
    return dict(forecast=dict(rules=[fixed()],votes=1),locked=dict(rules=[tight],votes=1),
                trade=dict(rules=[loose],votes=1),council=dict(rules=sub,votes=3),
                unanimous=dict(rules=sub,votes=5)),dict(locked=trace,trade=trail)

def run(name,groups,freeze=None):
    check(name!='confirm' and name.isidentifier(),'reserved name')
    spec,rows,ids=attach(groups)
    full,trace=family(rows)
    if freeze:
        m=dict(spec=spec,**full[freeze])
        b=evaluate34.freeze(name,m,'sparse39',SOURCES,ids,dict(algorithm=freeze,n=len(rows),groups=groups,
            signed_return_fit=freeze!='forecast',trace=trace.get(freeze)))
        print(name,b['policy_sha'])
        return
    scores=[];parts=[]
    for i,tr,te in value35.folds(rows):
        check(not {r['tile'] for r in tr}&{r['tile'] for r in te},'outer tiles')
        models,trace_i=family(tr)
        for r in te:
            for key in METHODS:
                a=predict(models[key],r)
                scores.append(select35.score(r,key,a,i))
        parts.append(dict(index=i,policies=models,trace=trace_i))
    root=D/'reports'/name
    table(root/'crossfit.csv',scores)
    table(root/'scores.csv',select35.summarize(scores))
    for g in groups:
        table(root/(g+'.csv'),select35.summarize([p for p in scores if p['run']=='energy_'+g]))
    save(root/'definition.json',dict(code=evaluate34.codebook(SOURCES),ids=ids,spec=spec,
        groups=groups,policy=full,trace=trace,folds=parts,scope='training diagnostic, shared auxiliary responses'))
    for item in select35.summarize(scores):
        print(*(item[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe')))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('groups',nargs='+',choices=population.LEARN)
    cli.add_argument('--freeze',choices=METHODS)
    args=cli.parse_args()
    run(args.name,args.groups,args.freeze)

"""Paired, return-based choice among closed-loop continuation policies.

A gate at each observation may either retain the base learner for another
interval, or commit to one of the measured continuation programs. Teacher
success may be used as a training stratum, never a feature or a live query.
"""
from bench import *
from learn34 import at,features,scale
import population,options34,energy35
from response34 import variables
from dataclasses import dataclass
from collections import defaultdict

SOURCES=('student34','value35','response34','response35','options34','energy35','learn34')
def library(spec):
    check(spec['family']in ('34','35'),'library')
    return options34 if spec['family']=='34' else energy35
def choice_clock(spec):
    if spec['family']=='34':return options34.clocks(spec['arms'])
    if spec['family']=='36':
        import improve36
        return {k:(improve36.clock(k) if k in improve36.ARMS else energy35.clock(k)) for k in spec['arms']}
    check(spec['family']=='35','unsupported family')
    return {k:energy35.clock(k)for k in spec['arms']}

def representation(p,prior):
    z=features(p,prior)*scale()
    o=p.obs
    k,a,t=variables(o)
    w=p.student[5]
    r=min(p.student[2],.95*(1.+o[6]*.1))
    # Residual to steady slowing and a measured one-cycle trend.
    g=1000*k/(t*t)
    dv=800.*(prior.obs[1]-o[1])/48.
    b=[np.arcsinh(k/2.5)*.65,np.tanh(k/5.)*.75,np.tanh((a-.55)*6.)*.55,
       np.tanh((a-1.15)*6.)*.55,(a-dv+4*g)*.6,(a-.52-1.25*w)*1.4,
       np.tanh((a-.45+4*g)*3.)*.55,np.tanh((a-1.40+4*g)*3.)*.55,
       (r-(.9+o[7]*.1))*1.4]
    return np.clip(np.r_[z,b],-3.5,3.5)

def data(k,spec):
    p=read(D/'runs'/k/'plan.json')
    check(p['group'] in population.LEARN and digest(p['aux'])==digest(spec['aux']),'not training data or wrong model')
    uid,r=verified(k,True)
    qid,q=verified(p['group'])
    check(qid==p['reference'],'wrong anchor')
    if spec['family']=='35':
        import sweep35
        check(p['module']=='energy35' and p['files']==sweep35.signature(p['module']),'program drift')
    else:
        import branch34
        check(p['binding']==branch34.binding(),'program drift')
    clock=choice_clock(spec)
    rows=[]
    for x in p['tasks']:
        s=x['seed'];v=r[s+'_B']
        check(all(a in v['trials'] for a in spec['arms']),'incomplete exposure')
        u=unpack(uid,v['key'],v['sha'])
        base=q[s+'_I'];teacher=q[s+'_T']
        check(all(v[z]==val for z,val in row(u).items()) and all(base[z]==val for z,val in row(u).items()),'anchor integrity')
        seq=u['decisions']
        X={}
        for arm,j in clock.items():
            z=v['trials'][arm]
            if z['status']=='NOT_REACHED':
                check(j>=len(seq) and z['adv'] is None and u['trials'][arm] is None,'unobserved arm')
                continue
            check(j<len(seq) and z['status'] in ('MEASURED','UNCHANGED'),'unknown status')
            check(all(z[t]==val for t,val in row(u['trials'][arm]).items()),'trial row')
            if z['status']=='MEASURED':
                check(z['adv']==z['G']-v['G'] and z['plan_s']>=j*48,'invalid advantage')
            else:
                check(z['adv'] is None and z['G']==v['G'] and z['hit']==v['hit'],'no-op drift')
            if j not in X:X[j]=representation(at(seq[j]),at(seq[j-1]))
        rows.append(dict(seed=s,tile=x['tile'],group=k,x=X,base=base,teacher=teacher,trials=v['trials']))
    return rows

def folds(rows,n=5):
    tile=sorted(set(r['tile'] for r in rows),key=lambda x:sha(('v35-folds-'+x).encode()))
    check(len(tile)>=n,'too few tiles')
    mapping={k:j%n for j,k in enumerate(tile)}
    for i in range(n):
        tr,te=[],[]
        for r in rows:(te if mapping[r['tile']]==i else tr).append(r)
        yield i,tr,te

def gram(x,y):
    d=np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)-2*x@y.T)
    return .6*np.exp(-d/5.)+.4*np.exp(-d/24.)

def score_outcomes(r,arm,wait):
    obs=r['trials'][arm];base=r['base'];T=r['teacher']
    check(obs['status']=='MEASURED' and obs['adv'] is not None,'missing return label')
    z=r['trials'][wait] if wait else base
    check(z.get('status')!='NOT_REACHED','inconsistent future choice')
    lost=int(base['hit']>obs['hit']);gain=int(obs['hit']>base['hit'])
    hard=int(obs['violation']>base['violation'] or obs['time']<1200<=base['time'])
    # Signed differences are never inferred from nominal rollouts or isolated actions.
    return [obs['G']-z['G'], obs['hit']-z['hit'], obs['adv'], gain, lost, hard,
            gain*T['hit'], lost*T['hit'], base['hit'],obs['hit'],
            np.arcsinh(base['d']/5.), np.arcsinh(base['v']/25.),
            np.arcsinh(obs['d']/5.),np.arcsinh(obs['v']/25.)]

def fit_heads(rows,spec,wait=None):
    check(len(rows)==len(set(r['seed'] for r in rows)),'duplicate field')
    clk=choice_clock(spec)
    out={}
    for j in sorted(set(clk.values())):
        arms=sorted(k for k in clk if clk[k]==j)
        subset=[r for r in rows if j in r['x']]
        if not subset:continue
        x=np.asarray([r['x'][j]for r in subset])
        block={}
        K=gram(x,x)
        for a in arms:
            exposed=[i for i,r in enumerate(subset) if a not in r.get('disabled',())]
            idx=[i for i in exposed if subset[i]['trials'][a]['status']=='MEASURED']
            if len(idx)<10:continue
            Y=np.array([score_outcomes(subset[i],a,wait.get((subset[i]['seed'],j))if wait else None) for i in idx])
            mat=K[idx][:,idx]+.25*np.eye(len(idx))
            A=np.linalg.solve(mat,Y)
            check(np.isfinite(A).all(),'invalid fitted returns')
            block[a]=dict(idx=idx,alpha=A.tolist(),neighbor=Y[:,[2,3,4,5]].tolist())
        out[str(j)]=dict(x=x.tolist(),block=block)
    return out

def evaluate_head(head,x):
    K=gram(np.asarray(x)[None,:],np.asarray(head['x']))[0]
    out={}
    for a,w in head['block'].items():
        l=K[w['idx']]
        top=np.argsort(-l,kind='stable')[:18]
        neighbor=np.asarray(w['neighbor'])[top]
        ww=l[top]**2
        local=(ww@neighbor)/(ww.sum()+1.e-9)
        response=l@np.asarray(w['alpha'])
        out[a]=(response,local,float(max(l)),int(neighbor[:,1].sum()),int(neighbor[:,3].sum()))
    return out

def choose(vals,setting):
    selected=None
    best=setting['cut']
    for a,(resp,local,similarity,support,violations) in sorted(vals.items()):
        if similarity<setting['support'] or support<setting['wins']:continue
        dG,dh,adv,gain,lost,unsafe,winT,lostT,hit0,hit1,bD,bV,aD,aV=resp
        if adv<=setting['min_adv']:continue
        # Regression outputs are rankings, not calibrated probabilities.
        dist0=max(abs(bD),abs(bV));dist1=max(abs(aD),abs(aV))
        if dist0<setting['risk']:continue
        retention=max(0.,lost)+local[2]+.5*max(0.,lostT)
        value=(dG+setting['hit']*dh+setting['teacher']*winT-
               setting['loss']*retention-4.*(max(0.,unsafe)+local[3])+
               setting['trend']*local[0]+setting['err']*np.clip(dist0-dist1,-1.,1.))
        if value>best:selected,best=a,value
    return selected

def settings():
    labels=('cut','support','wins','risk','min_adv','hit','teacher','loss','trend','err')
    return {name:dict(zip(labels,v))for name,v in [
        ('reward',(.13,.15,0,0.,.05,0.,0.,0.,0.,0.)),
        ('mixed',(.17,.27,1,.50,.01,.50,.35,.85,.3,.20)),
        ('protect',(.20,.31,1,.68,.03,.65,.40,1.40,.45,.30)),
        ('strict',(.30,.38,2,.78,.065,.7,.50,2.,.40,.35))]}

def infer(rows,heads):
    out={}
    for r in rows:
        choices={}
        for j,v in sorted(r['x'].items()):
            if str(j) in heads:
                p=evaluate_head(heads[str(j)],v)
                choices[j]={a:y for a,y in p.items() if a not in r.get('disabled',())}
        out[r['seed']]=choices
    return out

def wait_map(rows,values,setting):
    waits={}
    for r in rows:
        future=None
        for j in sorted(r['x'],reverse=True):
            waits[(r['seed'],j)]=future
            selected=choose(values[r['seed']].get(j,{}),setting)
            if selected is not None:future=selected
    return waits

def improve(rows,spec,setting):
    # A first, strictly out-of-fold continuation policy chooses the future action.
    # For an earlier state, waiting now is evaluated by the measured return under that choice.
    waits={}
    for i,tr,te in folds(rows):
        init=fit_heads(tr,spec)
        waits.update(wait_map(te,infer(te,init),setting))
    return fit_heads(rows,spec,waits),waits

def first(vals,setting):
    for j,options in sorted(vals.items()):
        a=choose(options,setting)
        if a is not None:return a
    return None

def actor(model):
    spec=model['spec']
    check(spec['family'] in ('34','35'),'use the proper deployment module')
    clock=choice_clock(spec)
    policies={a:(options34.fixed(a,spec['aux']) if spec['family']=='34'
               else energy35.program(a,spec['aux'])) for a in clock}
    heads=model.get('heads',{})
    def act(history,p):
        committed=next((evt for q,a,evt in history if evt),None)
        if committed is not None:return policies[committed](history,p)
        if 'constant'in model:
            key=model['constant']
            if p.tick<clock[key]:return p.student,None
        else:
            h=heads.get(str(p.tick))
            if h is None:return p.student,None
            key=choose(evaluate_head(h,representation(p,history[-1][0])),model['setting'])
            if key is None:return p.student,None
        check(p.tick==clock[key],'commit clock')
        a,evt=policies[key](history,p)
        check(evt==key,'missing commitment')
        return a,key
    return act

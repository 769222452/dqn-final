"""Learn whether to delay the *same* controller for one interval.

The action is decided at 576 s. Only its application is deferred. Training uses
the matched returns of the two observed alternatives; no estimated counterfactual
outcomes or labels from unvisited states enter the policy selection criterion.
"""
from bench import *
import argparse
import population, prelude39 as pre, bridge39 as bridge, bank37 as bank
import clock39,advance39,coast37,improve37,transfer39
import evaluate34 as ev,select35,value35,return37 as kernel

SOURCES=transfer39.SOURCES+('timed39',)
MODES=('now','later','surplus','learned')
LIMITS=(-25.,-12.5,0.,12.5,25.)

def data(groups):
    spec,rows,ids=pre.attach(groups)
    by={r['seed']:r for r in rows}
    for g in groups:
        name='clock_'+g
        p=read(D/'runs'/name/'plan.json')
        check(p==clock39.design(g) and p['aux']==spec['ramp'],'wrong paired timing protocol')
        extra=verified(name,True)
        check(set(extra[1])=={x['seed']+'_B' for x in p['tasks']},'incomplete crossed arms')
        ids[name]=extra[0]
        uid,rs=verified(g,True)
        for x in population.cases(g):
            s=x['seed'];k=s+'_I';r=by[s]
            ok=12 in r['menu']
            check(ok==(s+'_B'in extra[1]),'time contrast missing')
            if ok:
                orig=unpack(uid,k,rs[k]['sha'])
                bank.verify_extra(x,orig,s+'_B',r,extra,clock39)
                check('catch'in r['menu'][12] and 'catch_later' not in r['menu'][12],'base menu')
    return spec,rows,ids

def contrast(r):
    if 12 not in r['menu']:return None
    t,u=[pre.sp.outcome(r,a)for a in ('catch','catch_later')]
    return dict(v=r['criteria'][12]['v'],tile=r['tile'],change=u['G']-t['G'],
        gain=u['hit']>t['hit'],lost=u['hit']<t['hit'],
        risk=u['violation']>t['violation'] or u['time']<1200<=t['time'] or
        (u['reason'] in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED') and
        t['reason'] not in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED')))

def calibrate(examples):
    check(all(math.isfinite(v[k])for v in examples for k in ('v','change')),'nonfinite training contrast')
    table=[]
    for limit in LIMITS:
        a=[q for q in examples if q['v']>=limit]
        cells=len({q['tile']for q in a if q['gain']})
        d=math.fsum(q['change']for q in a)
        lost=sum(q['lost']for q in a);risk=sum(q['risk']for q in a)
        ok=len(a)>=8 and cells>=2 and lost==risk==0 and d>0
        table.append(dict(threshold=limit,n=len(a),tiles_gained=cells,gain=sum(q['gain']for q in a),
                       lost=lost,risk=risk,return_change=d,eligible=ok))
    best=max((x for x in table if x['eligible']),default=None,
             key=lambda x:(x['return_change'],-x['n'],x['threshold']))
    return (None if best is None else best['threshold']),table

def rule(rows,mode):
    check(mode in MODES,'timing choice')
    if mode=='learned':
        return calibrate([q for r in rows if (q:=contrast(r))is not None])
    return {'now':None,'later':'always','surplus':0.}[mode],[]

def replace(a,cut,v):
    if a!='catch'or cut is None:return a
    check(cut=='always' or cut in LIMITS,'unknown timing cutoff')
    check(math.isfinite(v),'invalid observed forecast')
    return 'catch_later' if cut=='always'or v>=cut else a

def offline(r,raw,cut):
    if raw!='catch':return raw
    a=replace(raw,cut,r['criteria'][12]['v'])
    check(r['trials'][a]['status']in ('UNCHANGED','MEASURED'),'unobserved timing')
    return a

def timing_policy(baseline,coef,cut,delayed):
    def act(hist,p):
        if any(a=='catch_later'for _,_,a in hist):return delayed(hist,p)
        y,a=baseline(hist,p)
        if p.tick==12 and a=='catch':
            check(improve37.eligible(p),'timing support')
            if replace(a,cut,coast37.demands(p.obs,coef)[1])=='catch_later':
                return delayed(hist,p)
        return y,a
    return act

def actor(m):
    spec=m['controller']['spec'];coef=np.asarray(spec['coast']['coef'])
    baseline=bridge.actor(m['controller'])
    late=timing_policy(baseline,coef,m['cut'],clock39.program('catch_later',spec['ramp']))
    if not m['early']:return late
    programs={a:advance39.program(a,spec['ramp'])for a in advance39.ARMS if a!='lead_plain'}
    def act(hist,p):
        if p.tick==advance39.START and advance39.eligible(p):
            a=pre.apply_rules(m['early'],pre.sp.point(p,hist[-1][0],coef))
        else:a=next((a for _,_,a in hist if a in programs),None)
        if a:return programs[a](hist,p)
        return late(hist,p)
    return act

def evaluate(name,groups,freeze=None,early=False,noaux=False):
    check(name.isidentifier() and name!='confirm' and len(set(groups))==len(groups),'name and panels')
    spec,rows,ids=data(groups)
    if freeze:
        h=bridge.cv.fit(rows)
        if noaux:h=transfer39.disable_outcome_auxiliary(h)
        cut,details=rule(rows,freeze)
        warm=[];report={}
        if early:
            chosen={q['seed']:offline(q,bridge.offline(h,q,'increment'),cut)for q in rows}
            opts,summary=pre.fit_rules(rows,chosen)
            warm,report=opts['protect'],summary.get('protect',[])
        ctrl=dict(spec=spec,algorithm='increment',scope='wide',
                 heads={str(k):v for k,v in kernel.encode_heads(h).items()})
        m=dict(controller=ctrl,cut=cut,early=warm)
        b=ev.freeze(name,m,'timed39',SOURCES,ids,dict(mode=freeze,early=early,omit_teacher_outputs=noaux,
               groups=groups,n=len(rows),fit=details,guard=report))
        print(name,b['policy_sha'],cut,warm)
        return
    out=D/'reports'/name
    scores=[];selection=[]
    for fold,tr,te in value35.folds(rows):
        check(not {r['tile']for r in tr}&{r['tile']for r in te},'fold overlap')
        heads=bridge.cv.fit(tr)
        for key,h in (('inc',heads),('removed',transfer39.disable_outcome_auxiliary(heads))):
            base={q['seed']:bridge.offline(h,q,'increment')for q in (tr+te)}
            for mode in MODES:
                cut,trace=rule(tr,mode)
                later={r['seed']:offline(r,base[r['seed']],cut)for r in tr}
                opts,detail=pre.fit_rules(tr,later)
                warm=opts['protect']
                label=key+'_'+mode
                selection.append(dict(fold=fold,method=label,cut=cut,calibration=trace,
                                       rules=warm,early=detail.get('protect',[])))
                for r in te:
                    a=offline(r,base[r['seed']],cut)
                    scores.append(select35.score(r,label,a,fold))
                    b=pre.apply_rules(warm,r['lead'])or a
                    scores.append(select35.score(r,label+'_lead',b,fold))
    table(out/'crossfit.csv',scores)
    summary=select35.summarize(scores)
    table(out/'scores.csv',summary)
    for g in groups:table(out/(g+'.csv'),select35.summarize([r for r in scores if r['run']=='energy_'+g]))
    save(out/'definition.json',dict(panels=ids,module=ev.codebook(SOURCES),groups=groups,selection=selection,
         scope='retrospective on training panels; locked development and independent checks required'))
    for s in summary:print(*(s[k]for k in ('method','J','gain','loss','Tgain','both_miss_gain','unsafe')))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('groups',nargs='+',choices=population.LEARN)
    ap.add_argument('--freeze',choices=MODES)
    ap.add_argument('--early',action='store_true')
    ap.add_argument('--noaux',action='store_true')
    args=ap.parse_args()
    evaluate(args.name,args.groups,args.freeze,args.early,args.noaux)

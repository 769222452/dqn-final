"""Defer an early adjustment that anticipates a surplus instead of a speed shortfall.

The decision at 576 s sees only the student's current and preceding measurements.
If deferred, the 624 s light response is exposed only under its own eligibility.
No feedback or score from the teacher enters this path.
"""
from bench import *
import argparse, population, bridge39 as bridge, prelude39 as pre, evaluate34 as ev
import bank37 as bank, value35, select35, return37 as kernel, advance39 as lead, improve36, coast37
from learn34 import at
SOURCES=pre.SOURCES+('defer39',)
BASES=('increment','evidence','veto')
KINDS=('ordinary','defer','limited')

def delay(j,a,v,mode):
    return j==12 and mode!='ordinary' and a=='catch' and v>=0.

def substitute(mode,v,arms):
    if 'light' not in arms:return None
    if mode=='limited' and v>25.:return None
    return 'light'

def offline(r,heads,base,mode):
    waiting=False
    for j,arms in sorted(r['menu'].items()):
        if j==13 and waiting:
            replacement=substitute(mode,r['velocity'][j],arms)
            if replacement:return replacement
        a=bridge.decide(heads.get(j),r['inputs'][j],arms,r['reference'].get(j),base)
        if delay(j,a,r['velocity'].get(j,0.),mode):
            waiting=True
            continue
        if a:
            check(a in arms,'support')
            return a
    return None

def inputs(groups,early):
    if early:spec,rows,ids=pre.attach(groups)
    else:spec,rows,ids=bridge.load(groups,'wide')
    by={r['seed']:r for r in rows};coef=np.asarray(spec['coast']['coef'])
    for g in groups:
        h,anchors=verified(g,True)
        for case in population.cases(g):
            s=case['seed'];r=by[s];key=s+'_I'
            q=unpack(h,key,anchors[key]['sha'])['decisions']
            r['velocity']={j:coast37.demands(at(q[j]).obs,coef)[1] for j in (12,13)if j in r['menu']}
    return spec,rows,ids

def policy(m,baseline,options):
    coef=np.asarray(m['spec']['coast']['coef'])
    mode=m['mode'];check(mode in KINDS,'defer rule')
    def act(hist,p):
        picked=next((a for _,_,a in hist if a),None)
        if picked:return options[picked](hist,p)
        j=p.tick
        if j==lead.START and m['early'] and lead.eligible(p):
            a=pre.apply_rules(m['early'],pre.sp.point(p,hist[-1][0],coef))
            if a:return options[a](hist,p)
        if j==13 and mode!='ordinary' and improve36.eligible(p):
            # Re-evaluate the deferred proposal from its exact original input.
            # There is no look-ahead, mutable cache or additional simulator call.
            before=hist[12][0]
            _,proposed=baseline(hist[:12],before)
            if delay(12,proposed,coast37.demands(before.obs,coef)[1],mode):
                a=substitute(mode,coast37.demands(p.obs,coef)[1],improve36.ARMS)
                if a:return options[a](hist,p)
        y,a=baseline(hist,p)
        if j==12 and delay(j,a,coast37.demands(p.obs,coef)[1],mode):return p.student,None
        return y,a
    return act

def actor(m):
    spec=m['spec'];options=bank.program_table(spec)
    for a in lead.ARMS:options[a]=lead.program(a,spec['ramp'])
    return policy(m,bridge.actor(m['controller']),options)

def train(rows,head,base,mode,early):
    if not early:return [],{}
    later={r['seed']:offline(r,head,base,mode)for r in rows}
    rules,stats=pre.fit_rules(rows,later)
    return rules['protect'],stats['protect']

def run(name,groups,bases,export=None,early=False):
    check(name.isidentifier() and name!='confirm' and len(set(bases))==len(bases)>0,'id')
    spec,rows,ids=inputs(groups,early)
    if export:
        check(len(bases)==1,'only one controller')
        base=bases[0]
        h=bridge.cv.fit(rows)
        auxiliary,trace=train(rows,h,base,export,early)
        sub=dict(algorithm=base,scope='wide',spec=spec,
                 heads={str(k):v for k,v in kernel.encode_heads(h).items()})
        model=dict(spec=spec,controller=sub,mode=export,early=auxiliary)
        b=ev.freeze(name,model,'defer39',SOURCES,ids,dict(n=len(rows),base=base,mode=export,lead=early,
            groups=groups,trace=trace))
        print(name,b['policy_sha'],auxiliary)
        return
    stats=[];audit=[]
    for f,tr,te in value35.folds(rows):
        check(not {r['tile']for r in tr}&{r['tile']for r in te},'leakage')
        h=bridge.cv.fit(tr)
        for base in bases:
            for mode in KINDS:
                warm,detail=train(tr,h,base,mode,early)
                audit.append(dict(base=base,mode=mode,fold=f,rules=warm,detail=detail))
                for r in te:
                    later=offline(r,h,base,mode)
                    label=base+'_'+mode
                    stats.append(select35.score(r,label,later,f))
                    if early:
                        arm=pre.apply_rules(warm,r['lead'])or later
                        stats.append(select35.score(r,label+'_lead',arm,f))
    folder=D/'reports'/name
    table(folder/'crossfit.csv',stats)
    table(folder/'scores.csv',select35.summarize(stats))
    for g in groups:table(folder/(g+'.csv'),select35.summarize([r for r in stats if r['run']=='energy_'+g]))
    save(folder/'definition.json',dict(ids=ids,code=ev.codebook(SOURCES),groups=groups,early=early,
        bases=bases,roles=KINDS,auxiliary=audit,scope='post-hoc training-domain hypothesis, not held-out confirmation'))
    for s in select35.summarize(stats):
        print(*(s[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe')))
if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('name')
    cmd.add_argument('groups',nargs='+',choices=population.LEARN)
    cmd.add_argument('--bases',nargs='+',choices=BASES,default=['increment','evidence'])
    cmd.add_argument('--freeze',choices=KINDS)
    cmd.add_argument('--early',action='store_true')
    a=cmd.parse_args()
    run(a.name,a.groups,a.bases,a.freeze,a.early)

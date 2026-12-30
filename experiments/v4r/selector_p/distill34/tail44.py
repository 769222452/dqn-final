"""Retrospective classification of deficits on all measured training options.

Only complete safe simulations can witness a reachable range, speed or joint
target. All cases remain in the denominators. No learned method can use the
best-after-the-fact arm. An empty witness set does not certify infeasibility.
"""
from bench import *
import coverage44 as cov,compare34 as cp,population,argparse

def quality(r):
    return max(abs(r['d'])/5.,abs(r['v'])/25.)

def feasible(r):
    return (r['time']==1200 and not r['violation'] and
            r['reason']in ('COMPLETED_HIT','COMPLETED_MISS'))

def witness(arms):
    check('I'in arms and feasible(arms['I']),'shortfall must have a completed baseline')
    eligible={k:v for k,v in arms.items() if feasible(v)}
    check(all(x['hit']==(quality(x)<=1.)for x in eligible.values()),'inconsistent tolerance')
    check(all(not x['hit']or feasible(x) for x in arms.values()),'unclear completion')
    x=min(eligible,key=lambda a:(quality(eligible[a]),a!='I',a))
    z=eligible[x]
    dist=any(abs(v['d'])<=5. for v in eligible.values())
    speed=any(abs(v['v'])<=25. for v in eligible.values())
    joint=bool(z['hit'])
    if joint:status='joint'
    elif dist and speed:status='separate'
    elif dist:status='range_only'
    elif speed:status='speed_only'
    else:status='neither'
    return dict(status=status,measured_alternatives=len(arms)-1,n_valid_options=len(eligible)-1,
        nearest=x,normalized=quality(z),d_nearest=z['d'],v_nearest=z['v'],joint=int(joint),
        distance_seen=int(dist),speed_seen=int(speed),
        all_short=int(all(v['d']< -5. for v in eligible.values())),
        all_slow=int(all(v['v']< -25. for v in eligible.values())),
        d_max=max(v['d']for v in eligible.values()),v_max=max(v['v']for v in eligible.values()),
        alternatives_with_both=sum(q['hit']for q in eligible.values()))

def report(g):
    check(g in population.LEARN,'training only')
    folder=D/'reports'/('cover44_'+g)
    pin=read(folder/'source.json')
    check(pin['order']==list(cov.ORDER) and pin['script']==sha(Path(cov.__file__).read_bytes()),'all panels required')
    data={}
    for name,uid in pin['inputs'].items():
        v,db=verified(name,True)
        check(v==uid,'training evidence changed')
        data[name]=db
    cases=cp.sample(g,raw=False)
    prior={v['seed']:v for v in readt(folder/'cases.csv')}
    check(len(cases)==len(prior),'case manifest')
    results=[]
    for x in cases:
        if x['cause']!='short':continue
        seed=x['seed'];key=seed+'_B';s=x['I']
        arms={'I':s}
        counts={}
        for k in cov.ORDER:
            panel=data[k+'_'+g]
            counts[k]=int(key in panel)
            if key not in panel:continue
            for a,t in panel[key]['trials'].items():
                if t['status']=='MEASURED':
                    check(t['G']-s['G']==t['adv'],'unpaired outcome')
                    arms[k+'/'+a]=t
                else:
                    check(t['status']in ('NOT_REACHED','UNCHANGED') and t['adv'] is None,'invalid nonlabel')
        w=witness(arms)
        check(w['joint']==int(prior[seed]['found']) and
            w['measured_alternatives']==int(prior[seed]['MEASURED']),'different witness counts')
        u=unpack(pin['inputs'][g],s['key'],s['sha'])
        supplied={}
        for start in (576,816):
            seq=[r['requested_w']for r in u['data']['requests'] if r['t']>=start]
            check(len(seq)==(1200-start)//12,'time count')
            supplied['zero_'+str(start)]=sum(v==0 for v in seq)/len(seq)
        depth='gt10' if s['d']< -10 else '5to10'
        results.append(dict(group=g,seed=seed,tile=x['tile'],direction=x['direction'],depth=depth,pair=x['pair'],
             d=s['d'],v=s['v'],teacher_hit=x['T']['hit'],teacher_d=x['T']['d'],teacher_v=x['T']['v'],
             **counts,**supplied,**w))
    check(len(results)==len([r for r in prior.values()if r['cause']=='short']),'shortfall count')
    stats=[]
    def summary(gr,q):
        stat=dict(stratum=gr,n=len(q),teacher=sum(x['teacher_hit']for x in q),
             any_teacher_or_option=sum(x['joint']or x['teacher_hit'] for x in q),
             teacher_only=sum(x['teacher_hit']and not x['joint']for x in q),
             both_failure_resolved=sum(x['joint']and not x['teacher_hit']for x in q),
             **{k:sum(v['status']==k for v in q)for k in ('joint','separate','range_only','speed_only','neither')},
             **{k:sum(v[k]for v in q) for k in ('all_short','all_slow')},
             zero_from_576=sum(x['zero_576']==1 for x in q),zero_from_816=sum(x['zero_816']==1 for x in q),
             med_v=float(np.median([x['v']for x in q])),med_d=float(np.median([x['d']for x in q])),
             med_nearest=float(np.median([x['normalized']for x in q])))
        stats.append(stat)
    summary('all',results)
    for k,q in cp.by(results,'depth').items():
        summary(k,q)
        unmet=[v for v in q if not v['joint']]
        if unmet:summary(k+'_unresolved',unmet)
    for k,q in cp.by(results,'direction').items():summary('sector_'+k,q)
    table(folder/'shortfalls.csv',results)
    table(folder/'witnesses.csv',stats)
    save(folder/'witnesses.json',dict(inputs=pin['inputs'],cohort=g,reader=sha(Path(__file__).read_bytes()),
          scope='selection by realized baseline error, not a policy estimate or physical bound'))
    for r in stats[:5]:
        print(g,*(r[k]for k in ('stratum','n','teacher','joint','separate','range_only','speed_only','neither','all_short','all_slow','zero_from_576')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    for g in p.parse_args().groups:report(g)

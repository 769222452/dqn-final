"""Paired decomposition for the frozen research controller. Post hoc diagnosis only.

Keep a student's independent gains, inherit other teacher gains, add joint
recoveries, and charge every regression against both baselines. Derive changed
decisions from the paired trajectories, not an option name or a predicted value.
"""
from bench import *
import account39,compare34 as cp,evaluate34 as ev,population,student34,argparse

def tag(z):
    # Descriptive outcome bands, evaluated after flight. Never policy features.
    cause=cp.kind(z)
    if cause=='early_or_unsafe':return cause
    if cause=='hit':
        # Residual headroom in multiples of each tolerance, not physical clearance.
        slack=1-max(abs(z['d'])/5.,abs(z['v'])/25.)
        return 'hit_outer_fifth' if slack<=.2+1.e-12 else 'hit_inner'
    if cause=='short':return 'short_5_10' if z['d']>=-10 else 'short_gt10'
    if cause=='excess':return 'excess_5_10' if z['d']<=10 else 'excess_gt10'
    return cause

def classify(x,diff):
    i,t,j=(x[a]['hit']for a in 'ITJ')
    check(all(a in (0,1)for a in (i,t,j)) and x['pair']==str(i)+str(t),'binary flags')
    when=diff['plan_s']
    if when is None:
        check(all(diff[k] is None for k in ('physical_s','request_s','execute_s','adv')) and
              all(x['I'][k]==x['J'][k]for k in ('G','hit','d','v','time','reason','violation')),'unchanged result')
    else:
        check(when>=48 and when%48==0 and all(v is None or v>=when for v in
              (diff['request_s'],diff['execute_s'],diff['physical_s'])),'time ordering')
        check(diff['adv']==x['J']['G']-x['I']['G'],'realized value')
    check(diff['recovered']==int(j>i) and diff['lost']==int(i>j),'changed result flags')
    active='no_plan_change' if when is None else 'plan_only' if diff['physical_s'] is None else 'physical_change'
    return dict(seed=x['seed'],tile=x['tile'],pair=x['pair'],direction=x['direction'],
           I_group=tag(x['I']),T_group=tag(x['T']),J_group=tag(x['J']),effect=active,
           first_plan='none' if when is None else str(when),**diff,
           I=i,T=t,J=j,dG_I=x['J']['G']-x['I']['G'],dG_T=x['J']['G']-x['T']['G'],
           kept_I_only=int(i and not t and j),lost_I_only=int(i and not t and not j),
           recovered_T_only=int(t and not i and j),missed_T_only=int(t and not i and not j),
           common_lost=int(i and t and not j),common_kept=int(i and t and j),
           new_hit=int(not i and not t and j),neither=int(not (i or t or j)))

PARTS=('kept_I_only','lost_I_only','recovered_T_only','missed_T_only',
       'common_lost','common_kept','new_hit','neither')

def ledger(z):
    check(len(z)==len({q['seed']for q in z})>0,'repeated record')
    check(all(sum(q[k]for k in PARTS)==1 for q in z),'disjoint endpoints')
    m={k:sum(x[k] for x in z)for k in ('I','T','J')+PARTS}
    m['net_T']=m['kept_I_only']+m['new_hit']-m['missed_T_only']-m['common_lost']
    m['net_I']=m['recovered_T_only']+m['new_hit']-m['lost_I_only']-m['common_lost']
    check(m['net_T']==m['J']-m['T'] and m['net_I']==m['J']-m['I'],'change decomposition')
    check(m['J']==m['kept_I_only']+m['recovered_T_only']+m['common_kept']+m['new_hit'],'student hit accounting')
    return dict(n=len(z),**m,
         mean_dG_I=float(np.mean([a['dG_I']for a in z])),mean_dG_T=float(np.mean([a['dG_T']for a in z])),
         changed_plan=sum(a['plan_s']is not None for a in z),
         changed_flight=sum(a['physical_s']is not None for a in z),
         new_violation=sum(a['new_violation']for a in z))

def produce(name,g):
    z,out,totals,ident=account39.audit(name,g,raw=True)
    src,ival=verified(g,False)
    dst,jval=verified(ev.eval_name(name,g),False)
    trace=readt(out/'trace.csv')
    check(len(trace)==len(z),'trace denominator')
    results=[]
    for x,line in zip(z,trace):
        seed=x['seed']
        u=unpack(src,seed+'_I',ival[seed+'_I']['sha'])
        v=unpack(dst,seed+'_J',jval[seed+'_J']['sha'])
        diff=student34.first_change(u,v)
        check(seed==line['seed'] and all(line[k]==('' if val is None else str(val))
              for k,val in diff.items()),'execution trace does not match evidence')
        results.append(classify(x,diff))
    total=ledger(results)
    metrics=totals['stats']
    check(total['common_lost']+total['missed_T_only']==metrics['loss_T']
          and total['common_lost']+total['lost_I_only']==metrics['loss_I']
          and total['new_hit']==metrics['rescued_both_miss'],'cross-report agreement')
    buckets=[dict(by='all',label='all',**total)]
    for a in ('pair','effect','I_group','J_group','first_plan','direction','tile'):
        parts=cp.by(results,a)
        check(sum(len(v)for v in parts.values())==len(z),'partition size')
        buckets.extend(dict(by=a,label=k,**ledger(v))for k,v in parts.items())
    table(out/'outcomes44.csv',results)
    table(out/'ledger44.csv',buckets)
    save(out/'ledger44.json',dict(policy=name,cohort=g,identity=ident,totals=total,
        code=sha(Path(__file__).read_bytes()),reports={k:sha((out/k).read_bytes())
        for k in ('ledger44.csv','outcomes44.csv','trace.csv','pairs.csv')}))
    print(g,name,total)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('group',choices=population.DEVELOP+population.TEST)
    ap.add_argument('policies',nargs='+')
    args=ap.parse_args()
    for p in args.policies:produce(p,args.group)

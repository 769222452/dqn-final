"""Bottleneck check on the complete F trajectory before any early event.

This is post-processing. No simulated outcomes are imputed to changed actions.
All triggered and non-triggered tasks are retained. Each arm is validated
against the pre-intervention action and observation prefix.
"""
from history83 import *
from collections import Counter
import moments79 as mo
from pulse76 import qrat
from statistics import median

def signature_before(r):
    if not stats80.signature(r)['terminal']:return r['reason']
    a=('short'if r['d']< -5 else 'long'if r['d']>5 else '')
    b=('fast'if r['v']>25 else 'slow'if r['v']< -25 else '')
    flag='_'.join(x for x in (a,b) if x)or 'hit'
    check((flag=='hit')==bool(r['hit']),'terminal class')
    return flag

def first_proposal(row,cfg,allow_down):
    h=[]
    for i,(o,a,b)in enumerate(row['obs']):
        p=make_point(i,o,b,a if i==0 else b)
        key=mo.propose(h,p,cfg['early'])
        if key:
            z=mo.indicator(p,h[i-2][0]); upper=cfg['upper']
            q=qrat(p);kind=key.split('_')[-1]
            reasons=[]
            if kind=='down':
                if not allow_down:reasons.append('direction')
                if z.future<.5*z.K:reasons.append('remaining')
                if z.late+z.spread>upper:reasons.append('late')
                permitted=allow_down and new.burden(z,q,upper)
            else:
                if abs(z.future)>5.:reasons.append('remaining')
                if z.late-z.spread<upper:reasons.append('late')
                permitted=select81.eligible(kind,z,q,upper)
            if q+.06*new.WINDOW>.85:reasons.append('pressure')
            check(permitted==(not reasons),'criterion drift')
            return dict(proposal=key,second=i*48,gate='+'.join(reasons)or 'executed',
                q_obs=q,late=z.late,late_band=z.spread,K=z.K,projected=z.future)
        h.append((p,tuple(a),None))
    return dict(proposal='',second=None,gate='no_proposal',
        q_obs=None,late=None,late_band=None,K=None,projected=None)

def diagnose(tag):
    check(tag in ('dev','refine'),'development only')
    spec,meta,runs=load76(tag)
    k={'dev':'K','refine':'L'}[tag]
    ctrl=spec['recipes'][k]['config']
    f=roles({'F':spec['recipes']['F']})['F']
    actor=actor83(recipe()) if k=='L'else roles({'K':spec['recipes']['K']})['K']
    rows=[]
    for s,u in sorted(runs.items()):
        b,r=u['F'],u[k]
        stats80.validate_endpoint(r);stats80.validate_endpoint(b)
        check(not audit_obs(b,f),'F pulse')
        event=audit_obs(r,actor)
        v=first_proposal(b,ctrl,k=='L')
        trigger=v['gate']=='executed'
        check((v['proposal'] if trigger else '')==event,'trigger replay mismatch')
        if not trigger:
            check(all(b[n]==r[n]for n in ('sequence','plant','G','d','v','reason','events','obs')),'off-policy path')
        else:
            i=v['second']//48
            check(b['obs'][:i]==r['obs'][:i]and b['obs'][i][0]==r['obs'][i][0] and
                  b['obs'][i][2]==r['obs'][i][2]and b['obs'][i][1]!=r['obs'][i][1],'intervention prefix')
        rows.append(dict(seed=s,tile=r['tile'],trial=k,pre_joint=signature_before(b),**v,
              hit_before=b['hit'],hit_after=r['hit'],D0=b['d'],D1=r['d'],V0=b['v'],V1=r['v'],G_diff=r['G']-b['G'],
              q0=b['q_peak_kpa'],q1=r['q_peak_kpa'],new_q=int(b['q_peak_kpa']<=80<r['q_peak_kpa']),
              delta_D_abs=abs(r['d'])-abs(b['d']),delta_V_abs=abs(r['v'])-abs(b['v']),
              pre_t=b['time'],post_t=r['time'],plant_changed=int(b['plant']!=r['plant'])))
    base=ROOT/'paired'/tag
    table(base/'trigger_audit.csv',rows)
    before=[]
    for label in sorted(set(r['pre_joint']for r in rows)):
        group=[r for r in rows if r['pre_joint']==label]
        attempted=[r for r in group if r['gate']=='executed']
        before.append(dict(outcome_F=label,n=len(group),proposed=sum(bool(r['proposal'])for r in group),applied=len(attempted),
            applied_144=sum(r['second']==144 for r in attempted),affected=sum(r['plant_changed']for r in group),
            gained=sum(r['hit_after']>r['hit_before']for r in group),lost=sum(r['hit_after']<r['hit_before']for r in group)))
    table(base/'by_failure_F.csv',before)
    detected=[r for r in rows if r['gate']=='executed']
    safe=[r for r in detected if r['pre_t']==r['post_t']==1200]
    print(tag,'gates on F misses',Counter(x['gate']for x in rows if not x['hit_before']))
    print('class,n,proposed,applied,gained,lost',[(x['outcome_F'],x['n'],x['proposed'],x['applied'],x['gained'],x['lost'])for x in before])
    print('triggered,full cases',len(detected),len(safe))
    for name in ('delta_D_abs','delta_V_abs','G_diff'):
        y=[u[name]for u in safe]
        if y:print(name,'median,mean,decreased,increased',round(median(y),5),round(sum(y)/len(y),5),sum(t<0 for t in y),sum(t>0 for t in y))
    print('max q change over acted-on group',max((t['q1']-t['q0']for t in detected),default=None))
if __name__=='__main__':diagnose(sys.argv[1])

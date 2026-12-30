"""Check every changed decision path. No inferential statistics on targeted probes."""
from results76 import *
from compare81 import BOX
from collections import defaultdict
import numpy as np
import screen79 as sc, select81, review79, deploy78, student34, timed39,stats80
from replay77 import make_point
from pulse76 import HISTORY_PREFIX

def audit_obs(row0,actor):
    h=[];events=[]
    for i,(o,a,b) in enumerate(row0['obs']):
        check(i==0 or o[24:]==row0['obs'][i-1][1],'wrong previous plan')
        p=make_point(i,o,b,a if i==0 else b)
        y,m=student34.choice(actor,h,p)
        check(y==tuple(a),'policy identity failure '+row0['key']+' '+str(i))
        if m:events.append(dict(i=i,student=list(p.student),method=m,changed=y!=p.student))
        h.append((p,y,m))
    check(events==row0['events'],'marker drift')
    pulse=[q for q in events if q['method'].startswith(HISTORY_PREFIX)]
    if not pulse:return ''
    g=pulse[0]['method']
    i=int(g.split('/')[-1].split('_')[0][1:])
    check([x['i']for x in pulse]==list(range(i,min(i+2,len(h))))and all(q['method']==g for q in pulse),'bad trigger')
    return g[len(HISTORY_PREFIX):]

def roles(recipes):
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    j=timed39.actor(m)
    import deploy79
    ag={78:deploy78,79:deploy79,81:select81}
    return {k:ag[r['version']].actor(j,m,r['config']) for k,r in recipes.items()}|{'J':j}
def verify_history(tag,obs=True):
    spec,meta,out=load76(tag,True)
    check(stats80.machine(tag)==stats80.machine('learn'),'platform')
    actors=roles(spec['recipes'])
    events={}
    for s,r in out.items():
        for k,v in r.items():
            stats80.validate_endpoint(v)
            if obs and k in spec['trace']:events[s,k]=audit_obs(v,actors[k])
    return spec,meta,out,events
def subset(ref,arm):
    return dict(hit=int(ref[arm+'_hit']),G=float(ref[arm+'_G']),violation=int(ref[arm+'_violation']),
         time=float(ref[arm+'_time']),d=float(ref[arm+'_d']),v=float(ref[arm+'_v']))
def overview(group,x,y,entries):
    r=review79.compare_summary('all',group,x,y,entries)
    print(group,x,y,'+',r['rescued'],'-',r['lost'],'unsafe',r['new_violation'],'dG',round(r['return_gain'],5))
    return r

def verify():
    spec,meta,out,events=verify_history('verify')
    base=readt(BOX/'action_mask.csv')
    check(spec['mask']==sha((BOX/'action_mask.csv').read_bytes()),'replay list')
    p={r['seed']:r for r in readt(sc.AREA/'diagnostic.csv')}
    check(set(out)=={r['seed']for r in base if int(r['sent'])}|set(read(ROOT/'scout_groups.json')),'mask')
    bygroup=defaultdict(list);summaryrows=[];rows=[]
    for q in base:
        s=q['seed'];g=q['group']
        check(q['group']==p[s]['group'],'wrong group')
        j0=subset(p[s],'J');g0=subset(p[s],'G')
        if s in out:
            d=out[s]
            check(all(abs(d['J'][k]-v)<1.e-6 for k,v in j0.items()),'parent drift '+s)
            for arm in ('K','U'):
                check((q[arm+'_first']!='')==(d[arm]['actions']!=d['J']['actions']),'action replay '+s+' '+arm)
            check(not events[s,'F'],'late-only pulse')
            tag=events[s,'K']
            check((not tag and d['K']['sequence']==d['F']['sequence'])or
                (tag and d['K']['actions']!=d['F']['actions']),'early contrast '+s)
            if tag:check(p[s]['arm']==tag and tag.endswith(('ease','up')),'unexpected timing')
        else:
            check(q['K_first']==q['U_first']==q['U_reason']==q['K_reason']=='' and not int(q['veto']),'reuse forbidden')
            # F is the U algorithm with a narrower trigger. If K and U both
            # exactly preserve the J trajectory, F cannot intervene either.
            d={k:j0 for k in spec['arms']};tag=''
        d=dict(**d,G=g0)
        bygroup[g].append((q,d))
        rows.append(dict(group=g,seed=s,tile=q['tile'],flown=int(s in out),early=tag,veto=q['veto'],
              **{k+'_'+f:d[k][f]for k in ('J','G','F','K','U')for f in j0}))
    check(len(rows)==len(p)==3203,'study size')
    for g,u in bygroup.items():
        for x,y in (('J','K'),('J','F'),('G','F'),('F','K'),('J','U')):
            summaryrows.append(overview(g,x,y,u))
    different=[]
    for s,u in out.items():
        for a in ('F','K','U'):
            z=compare(u['J'],u[a])
            if not z['changed']and not z['moved']:continue
            different.append(dict(seed=s,method=a,early=events.get((s,a),''),**z,**{q+'_'+k:r[k] for q,r in
                  [('J',u['J']),('alt',u[a])]for k in ('d','v','G','hit','q_peak_kpa','time','reason','intervention')}))
    qa=read(ROOT/'scout_groups.json')
    stress=[]
    for s,g in qa.items():
        u=out[s]
        stress.append(dict(group=g,seed=s,early=events[s,'K'],**{a+'_'+k:u[a][k] for a in ('J','F','K','U')
              for k in ('hit','d','v','q_peak_kpa','reason')}))
    for name,ds in [('stress',stress),('hist',rows),('summary',summaryrows),('changes',different)]:table(BOX/(name+'.csv'),ds)
    save(BOX/'seal.json',dict(records=meta['records'],study=digest(spec),summary=digest(summaryrows),
          changed=len(different),audited=len(events),n=meta['total'],n_unique=len(out)))
if __name__=='__main__':verify()

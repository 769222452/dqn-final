"""Auditable cause-of-change tables for the old losses, independent of model selection."""
from results76 import *
from collections import Counter
import raw76,stats80
from audit81 import BOX
from history83 import AREA
from decision85 import PLACE

def trace():
    data=raw76.load_raw('verify','eight')
    old=readt(PLACE/'eight_verified.csv')
    ids={x['seed']for x in old}
    extra='764380350'
    check(len(data)==27 and set(data)=={s+'_'+m for s in ids|{extra} for m in ('J','F','K')},'full nine')
    rows=[];timeline=[]
    for s in sorted(ids|{extra}):
        u,v,w=[data[s+'_'+a]for a in 'JFK']
        change=raw76.first_difference(u,w)
        first=next((48*i for i in range(min(len(u['decisions']),len(w['decisions']))) if
              [e['method']for e in u.get('events34',[])if e['i']==i]!=
              [e['method']for e in w.get('events34',[])if e['i']==i]),None)
        state='same' if change['plan_s']is None else ('early' if change['plan_s']<=336 else 'late'if change['plan_s']>=1008 else 'middle')
        if s==extra:
            check(state=='same' and row(w)['violation'],'baseline violation')
        else:check(change['recovered'] and not row(w)['violation'],'retention')
        rec=dict(seed=s,status=state,event_change_s=first,**change)
        for method,flight in zip('JFK',(u,v,w)):
            results=raw76.safety63.evidence(flight)
            rec.update({method+'_'+k:results[k]for k in ('hit','time','q_peak_kpa','violations','d','v','G')})
            for t in range(0,len(flight['decisions'])*48,48):
                i=t//48;d=flight['data']
                p=flight['decisions'][i]
                events=[e['method']for e in flight.get('events34',[])if e['i']==i]
                if t//12>=len(d['requests'])or t//3>=len(d['execution']):continue
                q=d['requests'][t//12];e=d['execution'][t//3]
                check(q['t']==e['t']==t,'timing')
                timeline.append(dict(seed=s,arm=method,t=t,event='|'.join(events),
                  **dict(zip(['r1','r2','r3','w1','w2','w3'],p['action'])),
                  commanded_w=q['requested_w'],cl=e['certified_cl'],source=e['source'],target=e['target']))
        rows.append(rec)
    check(Counter(x['status']for x in rows)=={'early':3,'middle':2,'late':3,'same':1},'group count')
    table(PLACE/'first_effect.csv',rows);table(PLACE/'plan_history.csv',timeline)
    print(Counter(x['status'] for x in rows))

def recovered():
    baseline=verified('confirm')[1];deployed=verified('eval_confirm_confirm')[1]
    archive=[x for x in readt(BOX/'hist.csv')if x['group']=='confirm']
    dual={u['seed']:u for u in readt(AREA/'replay.csv')if u['group']=='confirm'}
    check(len(archive)==len({x['seed']for x in archive})==1088 and len(dual)==51,'historical denominator')
    groups=Counter()
    transitions=[]
    for r in archive:
        s=r['seed'];i,t=(int(baseline[s+'_'+k]['hit']) for k in 'IT')
        j,f,k=(int(r[a+'_hit']) for a in 'JFK')
        check(j==int(deployed[s+'_J']['hit']),'J drift')
        l=k
        if s in dual:
            check(k==int(dual[s]['old']),'other arm mismatch')
            l=int(dual[s]['alt'])
        groups[i,t,j,f,k,l]+=1
        transitions.append(dict(seed=s,tile=r['tile'],student_I=i,teacher_T=t,parent_J=j,
           middle_late_F=f,early_K=k,opposite_replay_L=l,flown=int(r['flown']),first=r['early'],
           down=dual[s]['arm']if s in dual else ''))
    data=[dict(I=i,T=t,J=j,F=f,K=k,L=l,count=n)for (i,t,j,f,k,l),n in sorted(groups.items())]
    # Set membership is fixed by I and T alone. In particular, the two cases
    # where both succeeded and J failed remain in the I/T intersection.
    by_original=[]
    for i,t in ((1,1),(1,0),(0,1),(0,0)):
        rows=[r for r in data if (r['I'],r['T'])==(i,t)]
        by_original.append(dict(I=i,T=t,n=sum(r['count'] for r in rows),
             **{m+'_hit':sum(r['count']*r[m] for r in rows) for m in 'JFKL'}))
    check([(r['n'],r['J_hit']) for r in by_original]==[(776,774),(36,36),(55,49),(221,38)],'original strata')
    check(sum(r['n']for r in by_original)==len(archive)and sum(r['n']for r in by_original if r['I']or r['T'])==867,'strata denominator')
    table(PLACE/'retention_by_original.csv',by_original)
    check([sum(row[m]*row['count']for row in data)for m in 'ITJFKL']==[812,831,897,905,908,910],'old result check')
    check(sum(row['count']for row in data if (row['I'] or row['T']) and not row['K'])==0,'old losses')
    table(PLACE/'historical_joint.csv',data);table(PLACE/'historical_cases.csv',transitions)
    print('Joint history. Reused for mechanism selection.',[(m,sum(r['count']for r in data if (r['I']or r['T']) and not r[m]),
        sum(r['count']for r in data if not(r['I']or r['T']) and r[m]))for m in 'JFKL'])

if __name__=='__main__':trace();recovered()

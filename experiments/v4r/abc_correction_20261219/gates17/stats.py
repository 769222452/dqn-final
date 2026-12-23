"""Describe fixed-denominator paired comparisons. Keep inferred pairs separate from actual flights."""
from .audit import *
from statistics import mean,median
from functools import lru_cache
import re,json
def frame():
    from collections import defaultdict
    groups=defaultdict(dict)
    for tag in ['anchors',*PANELS]:
        for v in read(tag+'.csv'):
            row={}
            for key,s in v.items():
                if re.fullmatch(r'-?\d+',s):row[key]=int(s)
                elif re.fullmatch(r'[+\-\d.eE]+',s)and any(i.isdigit()for i in s):row[key]=float(s)
                else:row[key]=s
            k=row['k'];m=row['role'];name=row['panel']
            check(k in ids(name)and k not in groups[m],'dup')
            row['simulated']=1
            groups[m][k]=row
    for m in SINGLE:
        i=int(m[1:])//2
        for k,z in groups['zero'].items():
            if k not in groups[m]:
                check(z[f'q{i}']==0,'missing exposed')
                groups[m][k]=dict(z,role=m,simulated=0,sec=0,prior='')
    return groups

@lru_cache(None)
def weights(n):
    return np.random.default_rng(2026122319).multinomial(n,[1/n]*n,size=20000)/n
def interval(d,fresh):
    x=np.array(d,dtype=float)
    if fresh:x=x.reshape(-1,2).mean(axis=1)
    return np.quantile(weights(len(x))@x,[.025,.975]).tolist()

def count(diff):
    return [sum(x>0 for x in diff),sum(x<0 for x in diff),sum(diff)]
def stats(panel,m,ks,A,B,ref):
    a=[A[k]for k in ks];b=[B[k]for k in ks];n=len(b)
    check(len(a)==len(b)==len(ks),'denominator')
    if panel=='fresh':
        check(all(i['targetD']==j['targetD'] and i['targetV']==j['targetV'] for i,j in zip(a[::2],a[1::2])),'pairs')
    hit=[y['hit']-x['hit'] for x,y in zip(a,b)]
    gain=[y['G']-x['G']for x,y in zip(a,b)]
    good,lost,net=count(hit)
    done=[r for r in b if not r['failed']]
    oper=[r for r in b if r['simulated']]
    l,h=interval([100*s for s in hit],panel=='fresh')
    gl,gh=interval(gain,panel=='fresh')
    return dict(panel=panel,role=m,ref=ref,N=n,simulated=len(oper),identical=n-len(oper),
        hits=sum(r['hit']for r in b),pct=100*mean(r['hit']for r in b),reference=sum(r['hit']for r in a),
        improved=good,lost=lost,net=net,pp=100*net/n,lo=l,hi=h,G=mean(r['G']for r in b),gain=mean(gain),glo=gl,ghi=gh,
        completed=len(done),mean_abs_dd=mean(abs(r['dd'])for r in done)if done else None,
        mean_abs_dv=mean(abs(r['dv'])for r in done)if done else None,
        margin_min=min(r['min_margin']for r in b),physical=sum(r['physical']for r in b),failures=n-len(done),
        rejected=sum(r['category']=='CERTIFICATION_REJECTED'for r in b),
        switches=mean(r['switches']for r in b),checks=mean(r['n_checks']for r in b),
        active_s=mean(r['enabled_s']for r in b),toggle=mean(r['changes_after_zero']for r in b),
        any_extra=sum(bool(r['extra'])for r in b),lift_count=sum(bool(r['blend'])for r in b),
        changed_path=sum(r['first_state']!='' for r in b)if all(r['ref']==ref for r in b)else None,
        changed_shape=sum(r['first_shape']!=''for r in b)if all(r['ref']==ref for r in b)else None,
        compute_s=sum(r['sec']for r in oper),any_positive=sum(z>0 for z in gain),any_negative=sum(z<0 for z in gain))
def analyse():
    q=frame()
    rows=[];flips=[];level=[];errors=[];miss=[];sub=[];pulse_data=[];time_data=[]
    for panel in PANELS:
        ks=ids(panel)
        for m in ['zero','legacy','long','seven','dense','guard',*SINGLE,'all']+(PROBES+HIGH if panel=='fit'else[]):
            ref={'dense':'seven','long':'legacy'}.get(m,'highold'+m[7:]if m.startswith('highnew')else'zero')
            a=q[ref];b=q[m]
            select=ks if m not in HIGH else ks[::5]
            item=stats(panel,m,select,a,b,ref)
            rows.append(item)
            for k in select:
                x=a[k];y=b[k]
                if y['hit']!=x['hit'] or (x['G']!=y['G'] and not x['hit']and not y['hit']):
                    flips.append(dict(panel=panel,k=k,control=ref,role=m,before=x['hit'],now=y['hit'],
                        beforeD=x['dd'],nowD=y['dd'],beforeV=x['dv'],nowV=y['dv'],gain=y['G']-x['G'],
                        before_reason=x['category'],now_reason=y['category'],first_shape=y['first_shape'],
                        first_state=y['first_state'],before_events=x['event_times'],now_events=y['event_times']))
                if not y['hit']and y['simulated']:
                    miss.append(dict(panel=panel,k=k,role=m,dd=y['dd'],dv=y['dv'],t=y['end'],category=y['category'],physical=y['physical']))
                if m in SINGLE:
                    sub.append(dict(panel=panel,role=m,k=k,actually_run=y['simulated'],hit=y['hit'],G=y['G'],anchor=x['hit']))
            if m in SINGLE or m=='zero':
                i=int(m[1:])//2 if m!='zero'else 0
                exposed=[k for k in ks if q['zero'][k][f'q{i}']>0]
                check(m=='zero'or len(exposed)==item['simulated'],'exposure')
                level.append(dict(panel=panel,w=LEVELS[i],requested=sum(q['zero'][k][f'q{i}']for k in ks),
                    exposure=len(exposed),baseline=sum(a[k]['hit']for k in exposed),hits=sum(b[k]['hit']for k in exposed),
                    cases_reorder=sum(b[k][f'ch{i}']>0 for k in exposed),
                    queries=sum(b[k][f'c{i}']for k in exposed),reorders=sum(b[k][f'ch{i}']for k in exposed),
                    actual_shape_different=item['changed_shape']if i else None,improved=item['improved'],lost=item['lost']))
            err=Counter(y['category'] if y['failed'] or y['hit']else 'BOTH' if abs(y['dd'])>5 and abs(y['dv'])>25 else
                        'RANGE' if abs(y['dd'])>5 else 'SPEED'for y in [b[k]for k in select])
            errors.extend([dict(panel=panel,role=m,reason=j,count=n)for j,n in sorted(err.items())])
            if m.startswith('highnew'):
                pulse_data.append(dict(w=pulse(m),n=len(select),old_first48=sum(a[k]['req_first48']for k in select),
                    new_first48=sum(b[k]['req_first48']for k in select),new_ever=sum(b[k]['req_first48']>0 for k in select),
                    old_later=sum(a[k]['req_later']for k in select),new_later=sum(b[k]['req_later']for k in select),
                    changed_before=sum(b[k]['changed_tier_early']>0 for k in select),changed_later=sum(b[k]['changed_tier_later']>0 for k in select),
                    paths=item['changed_path'],shapes=item['changed_shape'],base_hits=sum(q['zero'][k]['hit']for k in select),
                    control=item['reference'],hits=item['hits'],rescued=item['improved'],lost=item['lost'],
                    G_before=mean(a[k]['G']for k in select),G_new=item['G']))
        for k in ks:
            x,y,z,l,u,g=(q[m][k]for m in ('seven','dense','legacy','long','zero','guard'))
            time_data.append(dict(panel=panel,k=k,seven=x['hit'],dense=y['hit'],seven_updates=x['changes_after_zero'],dense_updates=y['changes_after_zero'],
                seven_open=x['enabled_s'],dense_open=y['enabled_s'],extra=y['extra'],different_shape=y['first_shape'],different_state=y['first_state'],
                legacy=z['hit'],long=l['hit'],legacy_window=z['chosen_window'],long_window=l['chosen_window'],identical_options=l['ntie'],
                first_change=l['first_shape'],zero=u['hit'],guard=g['hit'],estimate=g['predD'],blend=g['blend']))
    for name,t in [('comparisons',rows),('changes',flips),('failures',errors),('nonhits',miss),('levels',level),
                   ('singleton_pairs',sub),('high',pulse_data),('clock',time_data)]:table(name+'.csv',t)
    for row in rows:
        print(*(row[j] for j in ('panel','role','simulated','hits','improved','lost','failures','physical','changed_shape')),round(row['G'],4))
    print('PULSES',pulse_data)
    for panel in PANELS:
        a=[r for r in time_data if r['panel']==panel]
        print(panel,'tie/long/path',sum(r['identical_options']>1 for r in a),sum(r['legacy_window']!=r['long_window']for r in a),sum(r['first_change']!=''for r in a),
              '25 extra,actual',sum(r['extra']>0 for r in a),sum(r['different_shape']!=''for r in a))
    return rows
def verify():
    n=0
    for tag in ['anchors',*PANELS,'final']:
        line=(ROOT/'transfer'/f'{tag}.sha256').read_text().split()
        check(file_sha256(ROOT.parent/line[1])==line[0],'staged archive')
        if tag!='final':n+=sum(map(len,records(tag).values()))
    end=load(ROOT/'complete.json');q=ROOT/'cloud'
    check(end['flights']==n==len(list((ROOT/'flights').glob('*/*.json.gz'))) and end['protocol']==KEY and
          end['workers']==96 and end['job']==JOB and not end['accessed_test'],'allocation')
    check((q/'exit').read_text().strip()=='0' and (q/'accounting.txt').read_text().startswith(JOB+'|COMPLETED|96|') and
          (q/f'slurm-{JOB}.out').read_text().strip().endswith('VERIFIED_GATES17') and
          (q/'revision.txt').read_text().startswith('2f986d6') and
          load(q/'preflight_gates.json')==load(ROOT/'protocol.json'),'scheduler')
    print(end)
if __name__=='__main__':verify();analyse()

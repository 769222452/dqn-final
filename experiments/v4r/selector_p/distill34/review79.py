"""Audit event-triggered reflight and preservation. These are pre-development diagnostics."""
from results76 import *
import screen79 as sc, safety63, feedback77, deploy79, timed39,student34
from replay77 import make_point
from collections import defaultdict
BASE=sc.AREA

def audit_obs(r,actor):
    check(r['method']=='A' and len(r['obs'])>0,'need candidate history')
    h=[];events=[]
    for i,(o,a,b) in enumerate(r['obs']):
        check(i==0 or o[24:]==r['obs'][i-1][1],'previous plan')
        p=make_point(i,o,b,a if i==0 else b)
        y,m=student34.choice(actor,h,p)
        check(y==tuple(a),'replayed a different decision')
        if m:events.append(dict(i=i,student=list(p.student),method=m,changed=y!=p.student))
        h.append((p,y,m))
    check(events==r['events'],'events drift')
    pulses=[q for q in events if q['method'].startswith(pulse76.HISTORY_PREFIX)]
    if not pulses:return None
    tag=pulses[0]['method']
    i=int(tag.split('/')[-1].split('_')[0][1:])
    check([q['i']for q in pulses]==list(range(i,min(i+2,len(h)))) and all(q['method']==tag for q in pulses),'retrigger')
    return tag[len(pulse76.HISTORY_PREFIX):]

def pair(x,y):
    return [int(y['hit']>x['hit']),int(y['hit']<x['hit']),int(y['violation']>x['violation']),
             y['G']-x['G'],int(y['time']<1200<=x['time'])]

def compare_summary(name,group,b,c,items):
    pairs=[(w[b],w[c])for _,w in items]
    r=np.array([pair(x,y)for x,y in pairs])
    d={k:int(v) for k,v in zip(('rescued','lost','new_violation','early'),r.sum(0)[[0,1,2,4]])}
    return dict(source=group,gate=name,reference=b,candidate=c,n=len(items),
        hit_before=sum(x['hit']for x,y in pairs),hit=sum(y['hit']for x,y in pairs),**d,
        return_gain=float(r[:,3].mean()),violations=sum(y['violation']for x,y in pairs))

def replay_and_merge():
    z,meta,data=load76('probe',True)
    mask=readt(BASE/'mask.csv')
    check(sha((BASE/'mask.csv').read_bytes())==z['mask'],'case mask drift')
    study=read(BASE/'frozen.json')
    learn,prev,ld=load76('learn')
    check(z['model']==digest(study) and prev['records']==study['model_source'],'probe calibration')
    check(study['engine']==sha((D/'moments79.py').read_bytes()),'early policy changed')
    check(z['recipes']['G']==sc.BASE and z['recipes']['A']['config']==deploy79.config(study['config']),'recipe')
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    f=deploy79.actor(timed39.actor(m),m,z['recipes']['A']['config'])
    sent=[r['seed']for r in mask if int(r['sent'])]
    extra=read(ROOT/'scout.json')['tasks']
    check(len(mask)==len({q['seed']for q in mask})==3203 and set(data)==set(sent)|{x['seed'] for x in extra},'sample coverage')
    results=defaultdict(list)
    cases=[]
    for q in mask:
        s=q['seed']
        base=dict(hit=int(q['J_hit']),G=float(q['J_G']),violation=int(q['J_violation']),time=float(q['J_time']),
                  d=float(q['J_d']),v=float(q['J_v']))
        if not int(q['sent']):
            check(q['first']==q['late_step']=='' and s not in data,'replay only after plan identity')
            j,g,a=base,base,base
        else:
            r=data[s]
            j,g,a=r['J'],r['G'],r['A']
            check(all(abs(j[k]-v)<1e-6 for k,v in base.items()),'parent bridge failed '+s)
            if q['group']=='learn':
                check(j['sequence']==ld[s]['J']['sequence'],'linux parent repeated sequence')
            act=audit_obs(a,f)
            check(q['first']==(act or ''),'first decision changed '+s)
            if not act:check(a['sequence']==g['sequence'],'late control contrast')
            if q['late_step']=='':check(j['sequence']==g['sequence'],'guard contrast')
            if act:
                check(j['actions']!=a['actions'],'no actual change')
        arm=q['first']
        d=dict(J=j,G=g,A=a,
               At144=a if arm.startswith('p3_')else g,
               FirstRelease=a if arm.endswith(('up','ease'))else g,
               FirstBurden=a if arm.endswith('down')else g)
        results[q['group']].append((q,d))
        if arm:
            results[q['group']+'_'+arm].append((q,d))
        cases.append(dict(group=q['group'],seed=s,tile=q['tile'],arm=arm,sent=q['sent'],
               late_step=q['late_step'],**{key+'_'+k:v[k]for key,v in d.items()for k in base}))
    table(BASE/'diagnostic.csv',cases)
    return z,meta,results

def run():
    z,meta,results=replay_and_merge()
    totals=[]
    for g in ('learn',*sc.OLD):
        for ref,tst in [('J','G'),('J','A'),('G','A'),('G','At144'),('G','FirstRelease'),('G','FirstBurden')]:
            v=compare_summary('all',g,ref,tst,results[g])
            totals.append(v)
            print(g,ref,tst,'base',v['hit_before'],'net',v['rescued']-v['lost'],'+',v['rescued'],'-',v['lost'],'unsafe',v['new_violation'])
        for name,items in sorted(results.items()):
            if name.startswith(g+'_p'):
                totals.append(compare_summary(name[len(g)+1:],g,'G','A',items))
    table(BASE/'summary.csv',totals)
    save(BASE/'probe_seal.json',dict(records=meta['records'],inputs=digest(z),totals=digest(totals),
         verified=int(meta['total']),casebook=sha((BASE/'diagnostic.csv').read_bytes()),
         note='G/A flown on the union of changes from J and 26 preselected cases. At144, FirstRelease and FirstBurden are logged interventions. If the first eligible event is declined, no later early event is allowed.'))
if __name__=='__main__':run()

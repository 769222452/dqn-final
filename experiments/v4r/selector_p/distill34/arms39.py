"""Physical return and failure diagnostics on the *eligible* denominator for each menu."""
from bench import *
import population,compare34 as cmp
import argparse

def summary(sel):
    eligible=[r for r in sel if r['status']!='NOT_REACHED']
    paired=[r for r in eligible if r['status']=='MEASURED']
    y=dict(n=len(sel),unreached=len(sel)-len(eligible),measured=len(paired),unchanged=len(eligible)-len(paired))
    for key in ('I','T','J','gain','loss','S_only','T_only','shared','neither','teacher_recovered','both_recovered',
                'lost_shared','lost_unique','short_rescued','slow_rescued','new_unsafe','new_early','new_reject'):
        y[key]=sum(r[key] for r in eligible)
    y.update(G_gain=sum(r['D_G']for r in paired)/len(eligible) if eligible else None,
             backed=sum(r['adv']>0 for r in paired),harmful=sum(r['adv']<0 for r in paired),
             equal=sum(r['adv']==0 for r in paired))
    check(y['gain']==y['teacher_recovered']+y['both_recovered']and y['loss']==y['lost_shared']+y['lost_unique']
         and y['I']+y['gain']-y['loss']==y['J'] and y['measured']==y['backed']+y['equal']+y['harmful'],'partition')
    return y

def record(p,arm,z):
    i=p['I'];t=p['T']['hit'];b=i['hit'];r=z['status']
    ans=dict(seed=p['seed'],tile=p['tile'],arm=arm,status=r,I=b,T=t,pair=p['pair'],cause=p['cause'])
    if r=='NOT_REACHED':
        check(z['adv'] is None,'unavailable')
        return ans
    hit=z['hit'];gain=int(hit>b);loss=int(hit<b)
    check(z['recovered']==gain and z['lost']==loss,'bad transition')
    check((r=='MEASURED' and z['adv']==z['G']-i['G'])or
          (r=='UNCHANGED' and z['adv'] is None and z['G']==i['G'] and hit==b),'no label')
    reject=('CERTIFICATION_REJECTED','EXECUTION_REJECTED')
    return dict(**ans,J=hit,D_G=z['G']-i['G'],adv=z['adv'],D0=i['d'],V0=i['v'],D=z['d'],V=z['v'],
        gain=gain,loss=loss,S_only=b*(1-t),T_only=t*(1-b),shared=b*t,neither=(1-b)*(1-t),
        teacher_recovered=t*gain,both_recovered=(1-t)*gain,lost_shared=t*loss,lost_unique=(1-t)*loss,
        short_rescued=int(p['cause']=='short' and gain),slow_rescued=int(p['cause']=='slow' and gain),
        new_unsafe=int(z['violation']>i['violation']),new_early=int(z['time']<1200<=i['time']),
        new_reject=int(z['reason'] in reject and i['reason'] not in reject))

def report(group,side):
    check(group in population.LEARN,'no test')
    q={r['seed']:r for r in cmp.sample(group,raw=False)}
    key=side+'_'+group
    uid,rr=verified(key,True)
    p=read(D/'runs'/key/'plan.json')
    check(p['group']==group and p['reference']==verified(group)[0] and
          set(rr)=={x['seed']+'_B'for x in p['tasks']},'cohort')
    rows=[]
    for k,r in rr.items():
        s=r['seed'];a=q[s]
        check(r['key']==k and all(r[h]==a['I'][h]for h in ('hit','G','v','d','violation','reason')),
           'anchor disagreement')
        check(set(r['trials'])==set(p['programs'][s]),'unmatched menu')
        for name,z in sorted(r['trials'].items()):rows.append(record(a,name,z))
    out=D/'reports'/key
    results=[];changes=[]
    for name,sub in cmp.by(rows,'arm').items():
        check(len(sub)==len(rr),'incomplete exposure')
        results.append(dict(arm=name,**summary(sub)))
        changes.extend(r for r in sub if r.get('loss') or r.get('new_unsafe') or r.get('new_early'))
    table(out/'eligible_summary.csv',results)
    if changes:table(out/'adverse.csv',changes)
    save(out/'evidence39.json',dict(inputs=uid,program=sha(Path(__file__).read_bytes()),receipts=digest(rows)))
    print(key,'n I T J gain loss teacher_recovered both_recovered short_rescued')
    for a in results:
        print(*(a[k]for k in ('arm','n','I','T','J','gain','loss','teacher_recovered','both_recovered','short_rescued')))
if __name__=='__main__':
    g=argparse.ArgumentParser()
    g.add_argument('group',choices=population.LEARN)
    g.add_argument('side',nargs='+',choices=('energy','early','ramp','memory'))
    a=g.parse_args()
    for s in a.side:report(a.group,s)

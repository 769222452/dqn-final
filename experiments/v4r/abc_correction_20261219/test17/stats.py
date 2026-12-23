"""Fixed-denominator estimates and target-clustered uncertainty, no model fitting."""
from .audit import *
from gates17.stats import interval
from statistics import mean,median
import math,json

def family(o):
    parts=[]
    if o['lift']!=0:parts.append('init')
    if o['lam']!=.25:parts.append('shape')
    if o['q']is not None:parts.append('q')
    if o['brake']is not None:parts.append('end')
    return 'joint' if len(parts)>1 else (parts[0]if parts else 'ref')
def finishes(r):return not r['failure']and not r['truth'] and r['t_end']==1200
def radius(r):
    return max(abs(r['dd'])/5,abs(r['dv'])/25)if finishes(r)else float('inf')
def rank(r):return radius(r),-r['G'],abs(r['dd'])/5+abs(r['dv'])/25,r['switches']
def probe_stats():
    panel=index('probes');tests=read('probes.csv')
    metadata={(a['arm'],int(a['seed'])):a for a in tests}
    rows=[];details=[];groups=[]
    for k in CORE:
        a={m:r[k]for m,r in panel.items()}
        base=a['zero']
        check(all(x['hit']==(radius(x)<=1)for x in a.values()),'hit')
        for m,r in a.items():
            o=PROBES[m];mrow=metadata[m,k]
            details.append(dict(seed=k,role=m,group=family(o),**o,dd=r['dd'],dv=r['dv'],hit=int(r['hit']),
                 category=r['category'],G=r['G'],gain=r['G']-base['G'],guard=r['guard'],margin=r['safety'],
                 first_shape=mrow['first_shape'],first_state=mrow['first_state'],first_cert=mrow['first_certcl'],
                 pre_changed=mrow['pre_changed'],desired_changed=mrow['desired_changed'],cert_changed=mrow['changed_certcl'],
                 normalized_error=radius(r) if finishes(r)else '',end=r['t_end']))
        good=[m for m,r in a.items()if r['hit']]
        for f in ['all','ref','init','shape','q','end','joint']:
            ss=[m for m in a if f=='all'or family(PROBES[m])==f]
            ok=[m for m in ss if finishes(a[m])]
            check(len(ss)>0,'empty family')
            best=min(ok,key=lambda m:rank(a[m]))if ok else None
            key=lambda x:min(ok,key=lambda m:abs(a[m][x]))if ok else None
            pick=lambda m,x:a[m][x]if m else ''
            d,v=key('dd'),key('dv')
            hits=[m for m in ss if m in good]
            groups.append(dict(seed=k,family=f,total=len(ss),completed=len(ok),hits=len(hits),physical=sum(a[m]['truth']for m in ss),
                dist_only=sum(abs(a[m]['dd'])<=5 and abs(a[m]['dv'])>25 for m in ok),
                vel_only=sum(abs(a[m]['dd'])>5 and abs(a[m]['dv'])<=25 for m in ok),
                terminals=len(set((a[m]['dd'],a[m]['dv'])for m in ok)),changed=sum(bool(metadata[m,k]['first_state'])for m in ss),
                best=best,bdd=pick(best,'dd'),bdv=pick(best,'dv'),bG=pick(best,'G'),
                closest_D=d,dDD=pick(d,'dd'),dDV=pick(d,'dv'),closest_V=v,vDD=pick(v,'dd'),vDV=pick(v,'dv'),
                min_radius=radius(a[best]) if best else '',schedules=' '.join(hits)))
            if f=='all':rows.append(groups[-1])
    table('probe_detail.csv',details);table('probe_stats.csv',groups)
    print('PROBES',Counter(r['category']for r in details))
    for a in rows:print(a)
def paired(keys,v,b):
    def delta(field):
        x=[float(v[k][field])-float(b[k][field])for k in keys]
        return mean(x),interval(x,True)
    hits=delta('hit');sw=delta('switches');rew=delta('G')
    resc=[k for k in keys if v[k]['hit'] and not b[k]['hit']]
    lost=[k for k in keys if not v[k]['hit'] and b[k]['hit']]
    return dict(rescued=len(resc),lost=len(lost),pp=100*hits[0],lo=100*hits[1][0],hi=100*hits[1][1],
        ds=sw[0],dslo=sw[1][0],dshi=sw[1][1],dG=rew[0],glo=rew[1][0],ghi=rew[1][1],
        changed=sum((v[k]['dd'],v[k]['dv'])!=(b[k]['dd'],b[k]['dv'])for k in keys),
        recover=' '.join(map(str,resc)),loss=' '.join(map(str,lost)))
def describe(v):
    a=list(v.values())
    h=[float(r['hit'])for r in a];low,hi=interval(h,True)
    count=lambda fn:sum(fn(r)for r in a)
    avg=lambda key:mean(float(r[key])for r in a)
    return dict(n=len(a),hits=int(sum(h)),pct=mean(h)*100,lo=100*low,hi=100*hi,
        fail=count(lambda r:r['failure']),physical=count(lambda r:r['truth']),
        miss=count(lambda r:finishes(r)and not r['hit']),G=avg('G'),
        maeD=mean(abs(r['dd'])for r in a),maeV=mean(abs(r['dv'])for r in a),
        switches=avg('switches'),early2=avg('early2'),w2switch=avg('w2switch'),
        close2=avg('close2'),margin=min(r['safety']for r in a),guard=avg('guard'),
        weak=count(lambda r:r['weak']),active=count(lambda r:bool(r['times'])),engaged=count(lambda r:r['use2']>0),
        ends=' '.join(str(r['seed'])for r in a if not r['hit']))
def evaluate(tag,base):
    keys=sorted(CO if tag=='prior'else NEW)
    check(len(keys)==240 and all(C[x]['target']['range_km']==C[y]['target']['range_km']and
          C[x]['target']['speed_mps']==C[y]['target']['speed_mps']for x,y in zip(keys[::2],keys[1::2])),'pairing')
    raw=index(tag)
    groups={'ref':{k:base[k]for k in keys}}
    for m in [tag+w for w in [*ARMS,'energy']if tag+w in raw]:
        a=raw[m]
        name=m.removeprefix(tag)
        if name=='energy':check(set(a)=={k for k in keys if base[k]['weak']},'screen')
        else:check(set(a)==set(keys),'partial arm')
        groups[name]={k:a.get(k,base[k])for k in keys}
    metrics=[];pairs=[];cases=[]
    for name,v in groups.items():
        actual=v if name=='ref'else raw[tag+name]
        metrics.append(dict(panel=tag,arm=name,simulated=len(actual),cpu_wall_sum=sum(r['seconds']for r in actual.values()),**describe(v)))
        if name!='ref':
            for m in ['ref']+({'keep':['w2'],'gate':['keep','w2']}.get(name,[])):
                pairs.append(dict(panel=tag,arm=name,vs=m,**paired(keys,v,groups[m])))
        for k,r in v.items():
            cases.append(dict(panel=tag,seed=k,arm=name,simulated=int(k in actual),
                S=C[k]['target']['range_km'],V=C[k]['target']['speed_mps'],base=base[k]['hit'],
                **{f:x for f,x in r.items()if f not in ('seed','times')}))
    return metrics,pairs,cases
def main():
    end=verify();base=index('reference')['ref']
    probe_stats()
    results=[evaluate(t,base)for t in ('prior','replication')]
    metrics,pairs,cases=[sum(part,[])for part in zip(*results)]
    table('arms.csv',metrics);table('paired.csv',pairs);table('cases.csv',cases)
    rule=load(ROOT/'rule.json')
    table('screen.csv',[dict(role=m,chosen=m==rule['selected'],**v)for m,v in rule['candidates'].items()])
    save(R/'summary.json',dict(job=end,arms=metrics,pairs=pairs,rule=rule,cluster='120 targets x 2 L2',
         resamples=20000,seed=2026122319,ci='paired target bootstrap; exploratory; unadjusted'))
    for v in metrics:print(v['panel'],v['arm'],v['hits'],round(v['switches'],2),v['fail'],v['physical'])
if __name__=='__main__':main()
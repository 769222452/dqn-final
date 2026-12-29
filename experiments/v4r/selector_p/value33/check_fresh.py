"""Independent check of the frozen online rule and retained actions on all new records."""
import json,csv
from collections import Counter
from fresh import F,D,B,CLOCKS,read,unpack,enc,sha,check,table,save,info
from value import features
import numpy as np
def run():
    meta=read(F/'frozen.json')
    uid=sha(enc(meta))
    check(uid=='3a11f6ced74048bc866477328f684b8516e8ff39a7381b3ce2e096b603dc0f1c','new manifest')
    # The frozen v2 runner wrote its CSV to the original folder. Mirror only after
    # independently authenticating every row against the fresh_v2 records.
    report=D/'fresh/results.csv'
    with report.open(encoding='utf-8-sig') as fp:results=list(csv.DictReader(fp))
    check(len(results)==len(meta['cases'])==16,'n')
    out=[]
    for c,r in zip(meta['cases'],results):
        s=c['seed']
        check(s==r['seed'],'case order')
        a,b=[unpack(F/'raw'/s/(k+'.gz')) for k in ('I','ONLINE')]
        check(a['stamp']['uid']==b['stamp']['uid']==uid and a['stamp']['case']==b['stamp']['case'],'identity')
        pick=0
        for i,q in enumerate(b['decisions']):
            if i==0:check(q==a['decisions'][0],'opening');continue
            if not pick:check(q['state_sha256']==a['decisions'][i]['state_sha256'],'paired prefix')
            chosen=q['base']
            if not pick and i in CLOCKS:
                l=b['labels'][i]
                if l[3] in ('FEASIBLE_HOLD','ACCEPTED_IMPROVEMENT') and l[2]!=q['base']:
                    m=meta['models'][str(i)]['reg']
                    z=features(i,q['obs'],q['base'],l[2])
                    val=m['bias']+sum((x-mu)*w/d for x,mu,w,d in zip(z,m['mu'],m['coef'],m['scale'],strict=True))
                    if val>0:
                        chosen=l[2]
                        pick=i*48
            check(q['action']==chosen,'unfrozen action')
        check(int(r['selected'])==pick,'unexpected clock')
        old,new=map(lambda u:info(u['data']['row']),(a,b))
        check((old['hit'],new['hit'])==(int(r['hit0']),int(r['hit1'])) and new['g']-old['g']==float(r['adv']),'bad outcome')
        for j,y in enumerate([old,new]):
            for key in ('d','v','g','margin','physical'):
                check(float(r[key+str(j)])==y[key],'metric drift')
            check(r['reason'+str(j)]==y['reason'],'reason drift')
        check(r['group']==old['group'] and r['tile']==c['tile'] and r['panel']==c['panel'],'strata')
        out.append((r['panel'],pick,old,new))
    summary=[]
    for group in ('all','focus','adjacent','sentinel'):
        z=[(i,a,b) for panel,i,a,b in out if group in ('all',panel)]
        summary.append(dict(panel=group,n=len(z),base=sum(a['hit'] for i,a,b in z),online=sum(b['hit'] for i,a,b in z),
            win=sum(b['hit']>a['hit'] for i,a,b in z),lost=sum(b['hit']<a['hit'] for i,a,b in z),
            changed=sum(bool(i) for i,a,b in z),mean_deltaG=float(np.mean([b['g']-a['g'] for i,a,b in z])),
            positive=sum(b['g']>a['g']+1e-10 for i,a,b in z),negative=sum(b['g']<a['g']-1e-10 for i,a,b in z),
            violation=sum(a['physical']+b['physical'] for i,a,b in z),
            maeD0=np.mean([abs(a['d']) for i,a,b in z]),maeD1=np.mean([abs(b['d']) for i,a,b in z]),
            maeV0=np.mean([abs(a['v']) for i,a,b in z]),maeV1=np.mean([abs(b['v']) for i,a,b in z])))
    print('choices',Counter(i for p,i,a,b in out),'outcomes',Counter(a['group'] for p,i,a,b in out))
    print(summary[0])
    save(F/'results.csv',report.read_bytes())
    table('fresh_v2/summary.csv',summary)
if __name__=='__main__':run()

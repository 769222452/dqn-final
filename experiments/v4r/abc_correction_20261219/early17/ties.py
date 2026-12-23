"""Post-run comparison of distinct summations. Never refit or modify reported flights."""
from .analysis import *
from .offline_check import replay_scores,activation
def main():
    r=load(ROOT/'frozen.json')['rule']
    rows=[];stats={}
    for tag in ('fit','hold','dev','repeat'):
        tied=changed=0
        for k in ids(tag):
            d=get('final',k)
            m=activation(d,r,SPEC)
            check(m==predict(r,d['trace']),'selector mismatch')
            t0=ACTIONS[m][0] if m!='base' else 1200
            for t in TIMES:
                if t>t0 or t//48>=len(d['trace']):break
                item=d['trace'][t//48]
                if item[1][17:19]!=[0.,1.]:continue
                h=r['heads'][str(t)]
                name,loc,ref,equal,scores=replay_scores(h,item,COLS,r['setting'])
                if name=='base':continue
                tied+=int(len(equal)>1)
                changed+=int(name!=ref)
                rows.append(dict(split=tag,k=k,start=t,chosen=name,fsum_choice=ref,columns=' '.join(equal),
                    count=len(equal),spread=max(scores[h['names'].index(v)]for v in equal)-min(scores[h['names'].index(v)]for v in equal),
                    hit=d['row']['hit']))
        stats[tag]=dict(tied=tied,changed=changed,n=len(ids(tag)))
    table('ties.csv',rows)
    save(R/'ties.json',stats)
    print(stats)
if __name__=='__main__':main()

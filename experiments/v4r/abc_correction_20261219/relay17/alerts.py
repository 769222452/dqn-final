"""Stage wise warning confusion and fit-only policy sensitivity."""
from .audit import *
from . import predictor as t
def perf(which,flags,labels):
    counts=Counter(zip(list(flags),list(labels)))
    return dict(panel=which,true_alerts=counts[True,True],false_alerts=counts[True,False],missed=counts[False,True],
                correct_no_alarm=counts[False,False],n=len(flags))
def loo():
    a=rows('actions');base=rows('baseline')
    probes={(r['k'],r['role']):r for r in a}
    outcomes=[]
    for r in base:
        k=r['k'];p=r['start']
        decision=ZERO
        if p:
            subset=[b for b in base if b['k']!=k and b['start']==p]
            eligible=[m for m in options() if all(not probes[b['k'],m]['failed'] and not probes[b['k'],m]['physical']for b in subset)]
            table_=[[[b['predD'],b['predV']],[probes[b['k'],m]['G']-b['G']for m in eligible],
                           [options()[m]['action']for m in eligible]]for b in subset]
            if eligible:decision=pick(table_,[r['predD'],r['predV']])
        m=next((m for m,i in options().items()if i['action']==decision),'base')
        alt=r if m=='base' else probes[k,m]
        outcomes.append(dict(k=k,role=m,hit=alt['hit'],baseline=r['hit'],gain=alt['G']-r['G'],failed=alt['failed']))
    table('仅对选择器留一.csv',outcomes)
    print('leave-one-out choice only',sum(z['hit']for z in outcomes),'gain',sum(z['gain']for z in outcomes)/120)
def crossed():
    x,z,y,h=t._data()
    ground=np.any(abs(y)>[5,25],axis=1)
    predicted=[None]*len(y)
    for f in range(5):
        keep=np.arange(len(y))%5!=f
        for tick in TIMES:
            j=tick//48
            head=t._regress(x[keep,j],y[keep]-z[keep,j])
            hat=t._evaluate(head,x[~keep,j],z[~keep,j])
            for i,p in zip(np.flatnonzero(~keep),hat):
                if predicted[i]is None and gate(tick,*p):predicted[i]=[tick,*p]
    alerts=[dict(seed=k,miss=bool(m),t=u[0]if u else '',dD=u[1]if u else '',dV=u[2]if u else '')for k,m,u in zip(t.SEEDS,ground,predicted)]
    table('首次预警五折.csv',alerts)
    ans=perf('fit_oof',[p is not None for p in predicted],ground)
    save(R/'首次预警五折.json',ans)
    print(ans)
if __name__=='__main__':
    crossed()
    if (R/'actions.csv').exists():loo()

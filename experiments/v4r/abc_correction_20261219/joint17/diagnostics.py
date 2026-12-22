"""Explain training-only prediction failures without changing any decisions or labels."""
from .learner import *
def analyze():
    M=read(ROOT/'calibration.json')
    data=unpack(ROOT/'training_matrix.json.gz');pred=unpack(ROOT/'oof_rows.json.gz')
    def key(a):return (a['k'],a['t'],a['tag'])
    lookup={key(r):r for r in data};sc={key(p):p['scores'] for p in pred}
    check(len(lookup)==len(sc)==3364 and set(lookup)==set(sc),'OOF cardinality')
    records=[];summary={}
    rescue=sorted({r['k'] for r in data if r['y'][2]==1})
    check(len(rescue)==2,'prior audit')
    for m in ('nets','control','ridge'):
        report=calibrate(data,pred,m)
        check(M[m]==report,'calibration mismatch')
        s=report['selected'];decisions={k:(t,a) for k,t,a in s['decisions']}
        pool=[]
        for k,t,a in lookup:
            z=lookup[k,t,a];b=sc[k,t,a]
            valid=b['supported'];d=b.get(m,{})
            u=d.get('score')
            first=decisions.get(k)
            positive=u is not None and u>s['rule'][0]
            gate=valid and (m=='control' or d['risk']>=s['rule'][1])
            pool.append(dict(method=m,k=k,t=t,tag=a,train_parent_hit=z['base_hit'],
                        gain=z['y'][0],flip=z['y'][2],score=u,supported=valid,
                        exceeds=positive,risk_ok=gate,eligible=positive and gate,
                        earlier=bool(first and first[0]<t),chosen=first==(t,a)))
        records+=pool
        def describe(rr):
            return {f:sum(bool(r[f])for r in rr)for f in ('supported','exceeds','risk_ok','eligible','earlier','chosen')}|dict(n=len(rr))
        picks=[r for r in pool if r['chosen']]
        check(len(picks)==len(decisions) and all(r['eligible'] and not r['earlier'] for r in picks),'OOF decisions')
        check(sum(r['flip']==1 for r in picks)==s['new'] and sum(r['flip']==-1 for r in picks)==s['lost'],'flip counts')
        summary[m]=dict(chosen=s['selected'],positive=s['positive'],negative=s['negative'],
                  zero=sum(abs(r['gain'])<=1e-8 for r in picks),lifted=s['new'],lost=s['lost'],
                  applied_to_parent_miss=sum(not r['train_parent_hit'] for r in picks),G=s['G'],
                  changed_hits=describe([r for r in pool if r['flip']==1]),
                  changed_losses=describe([r for r in pool if r['flip']==-1]),
                  recoveries={str(k):dict(pick=decisions.get(k),actuals=describe([r for r in pool if r['k']==k and r['flip']==1]))for k in rescue})
    write_table('oof_diagnostic.csv',records)
    save(ROOT/'oof_diagnostic.json',summary)
    for m,d in summary.items():print(m,d,flush=True)
if __name__=='__main__':analyze()

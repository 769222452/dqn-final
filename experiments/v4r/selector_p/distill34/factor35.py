"""Separate auxiliary feature, penalty and action-coverage changes. Does not create a flight label."""
from bench import *
import response35 as last, response34 as orig
import argparse, population
from collections import defaultdict

def features(pools,teacher=False):
    rows=[];seen=defaultdict(dict)
    for k in pools:
        check(k in ('historical','pilot','probe35') or
             (teacher and k in ('rescue_fit','fresh_fit')),'no development or audit data')
        uid,db=verified(k,True)
        for x in read(D/'runs'/k/'plan.json')['tasks']:
            s=x['seed']
            key=s+('_T'if teacher else '_I'if k=='historical' else '_B')
            u=unpack(uid,key,db[key]['sha'])
            for w in [u]+[z for z in u.get('trials',{}).values()if z]:
                d=w['data']
                for key2,new,truth,l,i in last.samples(w):
                    token=key2 if key2 else ('T',i)
                    if token in seen[s]:
                        check(np.array_equal(truth,seen[s][token]),'dedup mismatch')
                        continue
                    seen[s][token]=truth
                    o=d['labels'][i][0] if teacher else w['decisions'][i]['obs']
                    r=d['plans'][i][1][2];level=d['requests'][4*i]['requested_w']
                    old=orig.response_inputs(o,r,level)
                    rows.append((s,l,old,new,truth))
    return rows

def coeffs():
    final=read(D/'fit35/response.json')
    first=read(D/'runs/pilot/plan.json')['aux']
    allsets=[('student',('historical',)),('plus_pilot',('pilot',)),('plus_pulse',('pilot','probe35'))]
    bank=[]
    for label,pools in allsets:
        z=features(pools)
        y=np.stack([x[-1] for x in z])
        for design,j in [('base',2),('expanded',3)]:
            X=np.stack([x[j]for x in z])
            for ridge in (3.,2.5):
                coef=orig.train(X,y,ridge)
                if (label,j,ridge)==('student',2,3.):
                    check(np.allclose(coef[:,0],first['beta'],rtol=1.e-9,atol=1.e-10),'baseline mismatch')
                if (label,j,ridge)==('plus_pulse',3,2.5):
                    check(np.array_equal(coef,np.asarray(final['beta'])),'final mismatch')
                bank.append((dict(data=label,features=design,ridge=ridge,n=len(z),level5=sum(r[1]==5 for r in z)),j,coef))
    return bank

def report(k,bank):
    check(k in population.LEARN,'training diagnostics only')
    w=features((k,),True)
    measured=np.stack([x[-1]for x in w])
    out=[];labels=np.array([x[1]for x in w]);seeds=np.array([x[0] for x in w])
    for cfg,j,coef in bank:
        val=np.stack([x[j]for x in w])@coef
        for name,m in [('all',labels>=0),('max',labels==5),('other',labels<5)]:
            if not np.any(m):continue
            err=val[m,0]-measured[m,0]
            energy=val[m,1]-measured[m,1]
            keys=seeds[m]
            row=dict(**cfg,eval=k,scope=name,steps=len(err),tasks=len(set(keys)),
                bias=float(err.mean()),mae=float(abs(err).mean()),p95=float(np.quantile(abs(err),.95)),
                energy_mae=float(abs(energy).mean()),
                task_mean_mae=float(np.mean([abs(err[keys==s]).mean()for s in sorted(set(keys))])))
            out.append(row)
    table(D/'reports'/('aux_'+k)/'factorial.csv',out)
    save(D/'reports'/('aux_'+k)/'identity.json',dict(program=sha(Path(__file__).read_bytes()),
         sources={g:verified(g)[0]for g in (k,'historical','pilot','probe35')},
         caveat='Measured one-interval response. Teacher trajectories only for evaluation. Not a terminal success test.'))
    for z in out:
        if z['ridge']!=2.5 or z['scope']=='other':continue
        print(k,z['data'],z['features'],z['n'],z['level5'],z['scope'],z['steps'],z['tasks'],round(z['mae'],5))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    a=p.parse_args();bank=coeffs()
    for k in a.groups:report(k,bank)

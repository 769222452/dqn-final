"""Where the teacher-only margin appears. All quantities are retrospective comparisons."""
from bench import *
import compare34 as cp, population
import argparse
CUT=(0,384,576,816,1008,1200)
FIELDS=('D_km','V','H_m','r_capped','w_requested','requested_change','switches_started','source_changes')
def segment(z,start,end):
    j=end//3-1
    v=z['steps']
    if j>=len(v) or v[j][1]!=end:return None
    p=z['requests'][start//12:end//12]
    a=v[start//3:j+1]
    check(len(a)*3==end-start and len(p)*12==end-start,'time grid')
    check(all(h['t']==start+12*i for i,h in enumerate(p)),'request clock')
    req=[h['requested_w']for h in p]
    offset=start//12
    n=sum(z['requests'][k]['requested_w']!=z['requests'][k-1]['requested_w']
             for k in range(max(1,offset),end//12))
    shifts=sum(v[k][8]!=v[k-1][8]for k in range(max(1,start//3),end//3))
    switches=v[j][10]-(v[start//3-1][10]if start else 0)
    check(switches>=0 and all(h[7]==p[i//4]['requested_w']for i,h in enumerate(a)),'request ledger')
    pressure=[h['capped'][int(h['t']//400)] for h in p]
    return dict(D_km=v[j][5]/1000.,V=v[j][3],H_m=v[j][2],r_capped=float(np.mean(pressure)),
              w_requested=float(np.mean(req)),requested_change=n,switches_started=switches,source_changes=shifts)

def contrasts(z,x,y,label):
    out=[]
    for start,end in zip(CUT,CUT[1:]):
        a=segment(x,start,end);b=segment(y,start,end)
        ok=bool(a and b)
        w={field:(b[field]-a[field]if ok else None)for field in FIELDS}
        out.append(dict(pair=z['pair'],seed=z['seed'],cause=z['cause'],tile=z['tile'],direction=z['direction'],
            contrast=label,t0=start,t1=end,available=int(ok),**w))
    return out

def summarize(c):
    a=[]
    for g,z in cp.by(c,'pair').items():
        for mode,s in cp.by(z,'contrast').items():
            for t,w in cp.by(s,'t1').items():
                for name,rows in [('all',w)]+list(cp.by(w,'cause').items()):
                    n=sum(x['available'] for x in rows)
                    check(len(rows)==len({r['seed']for r in rows}),'duplicate measurement')
                    y=dict(pair=g,contrast=mode,end=t,cause=name,n=len(rows),available=n)
                    for f in FIELDS:
                        v=np.asarray([x[f]for x in rows if x['available']])
                        y.update({f+'_mean':float(np.mean(v)) if n else None,f+'_median':float(np.median(v)) if n else None,
                                  f+'_positive':int(sum(v>0)),f+'_negative':int(sum(v<0))})
                    a.append(y)
    return a

def load(group,policy=None):
    check(group in population.LEARN+population.DEVELOP+population.TEST,'cohort')
    uid,r=cp.source(group,True)
    if policy:
        import evaluate34 as ev
        fn=ev.eval_name(policy,group)
        alt,js=verified(fn,True)
        check(digest(ev.artifact(policy))==read(D/'runs'/fn/'plan.json')['frozen_id'],'frozen artifact')
    kind=policy or 'base'
    sub=D/'reports'/('phase39_'+kind+'_'+group)
    c=[]
    for z in cp.sample(group,raw=False):
        key=z['seed']
        a,b=[unpack(uid,k,r[k]['sha'])['data']for k in (key+'_I',key+'_T')]
        c+=contrasts(z,a,b,'T-I')
        if policy:
            j=unpack(alt,key+'_J',js[key+'_J']['sha'])['data']
            c+=contrasts(z,a,j,'J-I')
    a=summarize(c)
    table(sub/'separation.csv',a)
    # Retain raw evidence upstream. Exact per-case paired changes can be reconstructed.
    save(sub/'source.json',dict(source=uid,comparison=alt if policy else None,raw_digest=digest(c),
                code=sha(Path(__file__).read_bytes()),unit='km,m/s,m, dimensionless, requests or index changes',
                scope='Measured associations only. Deltas use the second role minus the original student.'))
    for x in a:
        if x['pair']=='01' and x['cause']=='short' and x['available']:
            print(group,x['contrast'],x['end'],x['available'],*(round(x[k+'_median'],3)for k in FIELDS[:5]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN+population.DEVELOP+population.TEST)
    p.add_argument('--policy')
    z=p.parse_args()
    for g in z.groups:load(g,z.policy)

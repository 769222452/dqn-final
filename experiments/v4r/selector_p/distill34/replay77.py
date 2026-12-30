"""First proposal changes for a recorded history only. No inferred post-change success."""
from bench import *
from student34 import Observation
import terminal77 as tr
import pulse76
from response34 import variables

def make_point(i,o,base,student=None):
    # p.student on the initial step includes the prior opening correction.
    check(len(o)==30 and len(base)==6 and abs(o[3]*1200-i*48)<1.e-7,'history clock')
    lo=np.array([.3,.3,.3,0.,0.,0.])
    hi=np.array([.95,.95,.95,1.,1.,1.])
    delta=np.array([.08,.08,.30,.10,.25,.30])
    prev=np.asarray(o[24:])
    if i:lo=np.maximum(lo,prev-delta);hi=np.minimum(hi,prev+delta)
    if student is None:student=base
    return Observation(i,tuple(o),tuple(student),tuple(lo),tuple(hi))

def late_changes(dec,beta,modes=('box','buffer','two')):
    out=[]
    for i,q in enumerate(dec):
        if i<21:continue
        p=make_point(i,q['obs'],q['base'])
        a=tuple(q['action'])
        drops=tr.prediction(p,a,beta)
        lo,hi=tr.residual(p,a[5],drops)
        for mode in modes:
            y=tr.apply(p,a,beta,mode)
            if y==a:continue
            z1,z2=tr.residual(p,y[5],drops)
            out.append(dict(mode=mode,tick=i,time=i*48,r=a[2],w=a[5],w_after=y[5],grade=tr.tier(a[5]),
                grade_after=tr.tier(y[5]),Dmin=lo[0],Dmax=hi[0],Vmin=lo[1],Vmax=hi[1],
                alt_Dmin=z1[0],alt_Dmax=z2[0],alt_Vmin=z1[1],alt_Vmax=z2[1]))
    return out

def estimate(name,streams,beta):
    rows=[]
    for s,x in streams:
        policies=set()
        for record in late_changes(x['decisions'],beta):
            k=record['mode']
            if k in policies:continue
            policies.add(k)
            r=row(x)
            rows.append(dict(seed=s,calculation='first action only',parent_hit=r['hit'],
                       parent_d=r['d'],parent_v=r['v'],**record))
    if rows:table(D/'reports/stage76'/('first_change_'+name+'.csv'),rows)
    for mode in ('box','buffer','two'):
        w=[r for r in rows if r['mode']==mode]
        print(name,mode,len(w),'on hits',sum(r['parent_hit'] for r in w),
             'on misses',sum(not r['parent_hit'] for r in w))

def preview():
    import raw76
    beta=np.asarray(pulse76.verify_parent(read(D/'freeze/confirm.json'))['controller']['spec']['ramp']['one']['beta'])
    z=raw76.load_raw('scout','diagnostic')
    estimate('scout',((k.split('_')[0],u)for k,u in z.items() if k.endswith('_J')),beta)

if __name__=='__main__':preview()

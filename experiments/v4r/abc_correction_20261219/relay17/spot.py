"""Independently re-rank sampled proposed equal-lift matches offline, never feed truth into the actor."""
from .audit import *
def spot(tag):
    sim=ca.runtime()
    db=sim.db
    check(sim.start==1262 and np.array_equal(db.candidates,np.arange(2091)),'wrong database')
    per=0;checks=[]
    for x in rows(tag):
        if not x['calls']:continue
        per+=1
        d=get(x['role'],x['k'])
        lam=float(x['regularization'])
        samples=d['relay']['samples']
        # Cover first, middle and final queries for each activated flight.
        for i in sorted({0,len(samples)//2,len(samples)-1}):
            t,m,cl,prev,old,new=samples[i]
            alpha,cd,ok=db.equal_lift(m,cl)
            def select(cost):
                j=int(np.argmin(cost))
                return int(prev)if prev is not None and ok[prev] and abs(cost[prev]-cost[j])<=1e-12 else j
            check(select(cd)==old,'original rank')
            cost=np.full(len(cd),np.inf)
            # Interpolate reference on both channels and compare the drag channel to the scalar code path.
            at=PchipInterpolator(db.A,db.curves(m,[sim.start])[0],axis=0,extrapolate=False)
            cost[ok]=cd[ok]+lam*(at(alpha[ok])[:,1]-cd[ok])
            check(select(cost)==new,'adjusted rank')
            vc,vd=db.coefficients_k(new,m,alpha[new])
            _,ref=db.coefficients_k(1262,m,alpha[new])
            check(abs(vc-cl)<1e-9 and abs(vd-cd[new])<1e-12 and abs(cost[new]-vd-lam*(ref-vd))<1e-12,'lookup')
            checks.append(dict(k=x['k'],role=x['role'],query=i,t=t,mach=m,lift=cl,nominal=old,regularized=new,
                   ref_cd=float(ref),cd=float(vd),lift_error=float(vc-cl),feasible=int(ok.sum())))
    if checks:table('检查选形_'+tag+'.csv',checks)
    print('CHECKED',tag,len(checks),'queries from',per,'flights',flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:spot(tag)

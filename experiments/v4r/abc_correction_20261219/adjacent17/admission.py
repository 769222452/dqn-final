"""Closed-loop admission across DAgger generations. Never choose per case or from development."""
from .common import *
from collections import Counter

def compare(base,candidate,ids):
    check(set(base)==set(candidate)==set(ids) and len(ids)==len(set(ids))>0,"cohort mismatch")
    def rows(d):
        x=np.array([[r['hit'],r['G'],r['physical_violation'],r['failed'],abs(r['dD_km']),
                    abs(r['dV_mps']),r['n_switches']]for r in (d[k]for k in ids)],float)
        check(np.isfinite(x).all(),"invalid terminal result")
        return x
    a,b=rows(base),rows(candidate)
    v=b-a
    more=sum(v[:,0]>0); lost=sum(v[:,0]<0)
    newfail=[k for k,t in zip(ids,v) if t[2]>0 or t[3]>0]
    accepted=bool(more>lost and v[:,1].sum()>0 and not newfail)
    return dict(n=len(ids),before=int(a[:,0].sum()),after=int(b[:,0].sum()),gains=int(more),
                losses=int(lost),delta_G=float(v[:,1].mean()),avg_G=float(b[:,1].mean()),
                physical=int(b[:,2].sum()),failures=int(b[:,3].sum()),
                new_failures=newfail,admit=accepted)

def history():
    items=[json.loads(x)for x in (root(2)/ARM/"round_01"/"flights.jsonl").read_bytes().splitlines()]
    check(len(items)==160,"visits missing")
    logs={}
    for v in range(1,16):
        if v==15:
            raw=[unpack(OUT/"hold_v15"/f"{k}.json.gz")['row']for k in keys('hold')]
        else:
            raw=list(map(json.loads,(root(v+1)/ARM/f"round_{v:02d}"/"flights.jsonl").read_bytes().splitlines()))
            check(len(raw)==160,"history incomplete")
            raw=[r for r in raw if r['seed'] in keys('hold')]
        check(len(raw)==40 and all(x['controller']['policy_sha256']==model(v)['sha256'] for x in raw),
              'Wrong actor for validation')
        logs[v]={x["seed"]:x for x in raw}
    return logs

def run():
    hist=history()
    rows=[]; ref=1
    for v in range(1,16):
        r=compare(hist[ref],hist[v],keys("hold"))
        prev=compare(hist[max(1,v-1)],hist[v],keys("hold"))
        previous=ref
        if r["admit"]:
            ref=v
        rows.append(dict(v=v,incumbent=previous,**r,new_vs_last=prev["gains"],
                         lost_vs_last=prev["losses"],selected=ref))
    table("admission_hold.csv",rows)
    decision=dict(version=ref,weights=model(ref)['sha256'],protocol="Strict hit and G, no new failed or unsafe case; ties keep incumbent.")
    save(OUT/"historical_guard.json",decision)
    print(decision)
    # Only after selection, evaluate what that rule retained on the old development archive.
    for v in sorted({ref,15}):
        b=[r['row'] for _,r in archive(v,True)]
        print(v,c.summary(b))

if __name__=='__main__':
    run()

"""Effects at training intervention points, preserving the denominator and unobserved cases."""
from collections import Counter
from .rollout import *

def delta(a,b,i):
    x=a["execution"][i*4:i*4+4]; y=b["execution"][i*4:i*4+4]
    def seq(r,attr):return [u[attr] for u in r]
    return [seq(x,key)!=seq(y,key) for key in ('target','source','certified_index','channel')]

def effects(partial=False):
    rows=[];nochange=[]
    for k in keys('fit'):
        p=OUT/'train'/f'{k}.json.gz'
        if partial and not p.exists():
            continue
        z=unpack(p)
        if not partial:
            validate_pair(z,k)
        a=z["flight"]
        if not z["event"]:
            nochange.append(k)
            continue
        e=z["event"];b=z["alternative"];j=int(e["t"]//12)
        tar,src,cert,channel=delta(a,b,j)
        def disp(field):return b["row"][field]-a["row"][field]
        seq=any(delta(a,b,l)[0] for l in range(j,max(len(a["requests"]),len(b["requests"]))))
        r=dict(k=k,t=e['t'],phase=1+int(e['t']>=400)+int(e['t']>=800),
          direction=e["alt"]-e["a"],initial=W[e["a"]%6],new=W[e["alt"]%6],
          target_changed=tar,source_changed=src,any_target_change=seq,cl_index_changed=cert,
          channel_changed=channel,baseline=a['row']['hit'],alternative=b['row']['hit'],
          plus=int(disp("hit")),dG=disp("G"),dD=disp("dD_km"),dV=disp("dV_mps"),
          baseline_cat=a['row']['failure_category'],alternate_cat=b['row']['failure_category'],
          sign=int(np.sign(disp('G'))),control_replay='noop' in z)
        rows.append(r)
    def one(xs):
        return dict(n=len(xs),positive=sum(x["sign"]>0 for x in xs),
                   negative=sum(x["sign"]<0 for x in xs),zero=sum(x["sign"]==0 for x in xs),
                   both_hits_zero=sum(x["baseline"] and x["alternative"] and not x["sign"]for x in xs),
                   target_changed=sum(x["target_changed"]for x in xs),
                   ever_changed=sum(x['any_target_change']for x in xs),
                   cl_change=sum(x["cl_index_changed"]for x in xs),
                   changed_endpoint_zero=sum(not x["sign"]and(abs(x["dD"])>1e-6 or abs(x["dV"])>1e-5) for x in xs),
                   new_hits=sum(x["plus"]==1 for x in xs),lost_hits=sum(x["plus"]==-1 for x in xs),
                   rejected=sum(x["alternate_cat"]=='CERTIFICATION_REJECTED' for x in xs),
                   physical=sum(x["alternate_cat"]=='PHYSICAL_CONSTRAINT_VIOLATION'for x in xs),
                   avg_adv=float(np.mean([x['dG']for x in xs])) if xs else None)
    stats=dict(all=one(rows),phase={str(p):one([r for r in rows if r["phase"]==p])for p in (1,2,3)},
               direction={str(z):one([r for r in rows if r['direction']==z]) for z in (-1,1)},
               no_trigger=nochange,controls=[r["k"]for r in rows if r["control_replay"]])
    if not partial:
        check(len(rows)+len(nochange)==120,"paired denominator")
        table("execution_effects.csv",rows)
        save(OUT/"effects.json",stats)
    print(stats["all"],stats["phase"])
    return stats

if __name__=="__main__":
    effects("partial"in sys.argv)

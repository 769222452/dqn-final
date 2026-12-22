"""Evaluate the immutable improvement on the original simulator and retain even rejected variants."""
from .advantage import frozen
from .rollout import *
from .admission import compare
from collections import Counter

def evaluation(k):
    split=CASES[k]["split"]
    check(split in ("hold","dev"),"training case in evaluation")
    ident,selector=frozen()
    path=OUT/(split+"_policy")/f"{k}.json.gz"
    if not path.exists():
        p=simulate(k,selector=selector)
        p.update(frozen=ident,eval_code=file_sha256(Path(__file__)))
        save(path,p)
    p=unpack(path)
    check(p["run"]==run_id() and p["k"]==k and p["frozen"]==ident and p["eval_code"]==file_sha256(Path(__file__)), "stale evaluation")
    validate(p["flight"],CASES[k])
    e=p["event"]
    if e:
        check(selector(e["x"])==e["decision"],"unreproducible selector decision")
    used=bool(e and e["decision"]["apply"])
    req=p['flight']['requests']
    check(sum('unmodified_action'in q for q in req)==int(used),"wrong number of interventions")
    if used:
        q=req[int(e['t']/12)]
        check(q['action']==e['alt']==neighbor(e['t'],e['raw_w'],e['a']) and q['unmodified_action']==e['a'],"decision error")
    return p["flight"]["row"]["hit"],used,round(p["elapsed"],2)

def report(split):
    codes=keys(split)
    check(split in ("hold","dev"),"Unknown split")
    if split=="hold":
        refs={k:unpack(OUT/"hold_v15"/f"{k}.json.gz") for k in codes}
    else:
        refs=dict(archive(15,True))
    rows=[]; old={}; new={}
    for k in codes:
        evaluation(k)
        p=unpack(OUT/(split+"_policy")/f"{k}.json.gz")
        b=p["flight"];a=refs[k];e=p["event"]
        validate(a,CASES[k])
        check(a["row"]["controller"]["policy_sha256"]==model(15)["sha256"],"parent mismatch")
        x,y=a["row"],b["row"]
        old[k]=x;new[k]=y
        acted=bool(e and e["decision"]["apply"])
        if not acted:
            equivalence(a,b)
        else:
            j=int(e['t']/12)
            check([i['action'] for i in a['requests'][:j]]==[i['action']for i in b['requests'][:j]]
                  and a['requests'][j]['action']==e['a'] and b['requests'][j]['action']==e['alt'],"not same onset")
            for field in ('target','source','certified_index','channel'):
                check([i[field]for i in a['execution'][:4*j]]==[i[field]for i in b['execution'][:4*j]],"pre-intervention drift")
        rows.append(dict(k=k,eligible=e is not None,intervened=acted,t=e["t"] if e else None,
            w=W[e["a"]%6] if e else None,other=W[e["alt"]%6] if e else None,
            score=e["decision"]["score"] if e else None,mean=e["decision"]["mu"] if e else None,
            sd=e["decision"]["sd"] if e else None,
            baseline=x["hit"],candidate=y["hit"],gain=int(y["hit"])-int(x["hit"]),
            reward_gain=y["G"]-x["G"],before_G=x['G'],after_G=y['G'],
            before_category=x["failure_category"],after_category=y["failure_category"],
            before_dD=x["dD_km"],after_dD=y["dD_km"],before_dV=x["dV_mps"],after_dV=y["dV_mps"],
            before_switches=x['n_switches'],after_switches=y['n_switches'],
            margin=y["min_margin"],seconds=p['elapsed']))
    table(split+"_pairs.csv",rows)
    s=compare(old,new,codes)
    rng=np.random.default_rng(PROTOCOL["resample_seed"])
    values=np.array([[r["gain"],r["reward_gain"]]for r in rows])
    z=values[rng.integers(0,len(rows),(20000,len(rows)))].mean(axis=1)
    s.update(parent=c.summary(list(old.values())),candidate=c.summary(list(new.values())),
             ci95=np.quantile(z,[.025,.975],axis=0).T.tolist(),
             eligible=sum(x["eligible"]for x in rows),applied=sum(x["intervened"]for x in rows),
             recovered=[x["k"] for x in rows if x["gain"]>0],lost=[x["k"]for x in rows if x["gain"]<0],
             frozen=frozen()[0],inference_only=True)
    save(OUT/(split+"_result.json"),s)
    print(split,s)
    return s

if __name__=="__main__":
    split=sys.argv[1]
    check(split in ("hold","dev"),"Invalid set")
    if split=="dev":
        check(read(OUT/"hold_result.json")['frozen']==frozen()[0],"holdout first")
    if len(sys.argv)==2:
        pool(keys(split),evaluation)
    s=report(split)
    if split=="dev":
        save(OUT/"decision.json",dict(frozen=frozen()[0],promote=bool(s["admit"] and read(OUT/"hold_result.json")["admit"]),
                                    test_access=False,unchanged_parent=model(15)["sha256"]))

"""Separate closed-loop ablation, warm start + retention only. Never reuses the v15 advantage labels."""
from .admission import compare
from .rollout import *
from . import retention

@lru_cache(None)
def patch():
    d=read(OUT/"warm_trust_offline.json")
    v=d["data"]
    check(digest(v)==d["sha256"] and v["parent"]==model(14)["sha256"]
          and v["initial_and_scaling"]==model(15)["sha256"] and v["spec"]==retention.SPEC
          and v["train"]==digest(keys("fit")) and v["panel"]==digest(keys("hold"))
          and v["code"]==file_sha256(Path(retention.__file__)) and v["experiment"]==META["id"],
          "Unverified patch")
    return d

class Warm(ca.Student):
    def __init__(self,env):
        super().__init__(env,model(15))
        p=patch()["data"]
        check(np.array_equal(p['scale']['mean'],self.mean) and np.array_equal(p['scale']['std'],self.std),
              'Incompatible scale')
        self.heads[1]=[np.asarray(a)for a in p["weights"]]

def job(k):
    check(k in keys("hold"),"Only the holdout was authorized for the offline head ablation")
    path=OUT/"hold_head"/f"{k}.json.gz"
    if not path.exists():
        tic=time.perf_counter()
        c.clear()
        env=ca.Flight(CASES[k],True)
        actor=Warm(env)
        plans=[]
        while not env.done:
            env.step(step(actor,env,plans))
        d=finish(env,actor,plans,CASES[k],"warm_trust_ablation",tic)
        d.update(experiment=run_id(),code=file_sha256(Path(__file__)),head_sha256=patch()['sha256'])
        save(path,d)
    d=unpack(path)
    validate(d,CASES[k])
    check(d['head_sha256']==patch()['sha256'] and d["experiment"]==run_id()
          and d["code"]==file_sha256(Path(__file__)),"ablation mismatch")
    a=unpack(OUT/"hold_v15"/f"{k}.json.gz")
    check(a["plans"][0]==d["plans"][0] and a["requests"][:4]==d["requests"][:4],"initial policy changed")
    return d['row']['hit'],d['row']['G']

def summary():
    codes=keys('hold')
    before={k:unpack(OUT/"hold_v15"/f"{k}.json.gz")['row']for k in codes}
    after={k:unpack(OUT/"hold_head"/f"{k}.json.gz")['row']for k in codes}
    result=compare(before,after,codes)
    result.update(parent=c.summary(list(before.values())),candidate=c.summary(list(after.values())),
                  head=patch()['sha256'])
    save(OUT/"head_result.json",result)
    table("hold_head.csv",[dict(k=k,hit=after[k]['hit'],base=before[k]['hit'],
         G=after[k]['G'],G0=before[k]['G'],dD=after[k]['dD_km'],dV=after[k]['dV_mps'],
         cat=after[k]['failure_category'],margin=after[k]['min_margin'])for k in codes])
    print(result)
if __name__=="__main__":
    pool(keys("hold"),job)
    summary()

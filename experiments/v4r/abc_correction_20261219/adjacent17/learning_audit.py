"""Measure the concentration and fit / out-of-fold generalization of the paired signal."""
from .advantage import *
from .report import rows

def run():
    sha,net=frozen()
    y={int(r['k']):r for r in rows('oof.csv')}
    examples=[];results={}
    for r in rows("pairs.csv"):
        if not r["advantage"]:
            check(r["eligible"]=="False" and not r["x"],"unobserved code")
            continue
        k=int(r["k"])
        q=y[k]
        a=float(r['advantage'])
        check(float(q['adv'])==a,"mislabeled fold")
        f=net(json.loads(r["x"]))
        examples.append(dict(k=k,t=r['t'],w=r['w'],adjacent=r['neighbor'],advantage=a,
              delta_hit=int(r['alt_hit']=="True")-int(r['hit']=="True"),fit=f['mu'],score_fit=f['score'],
              oof=float(q["mu"]),score_oof=float(q["score"]),ridge=float(q["ridge"]),fold=int(q['fold'])))
    check(len(examples)==len(y)==111,"training cohort")
    A=np.array([e['advantage']for e in examples])
    H=np.array([e['delta_hit']for e in examples])
    for predictor,sc in (("fit","score_fit"),("oof","score_oof"),("ridge","ridge"),("no_change",None)):
        vals=np.array([e[predictor]for e in examples]) if sc else np.zeros_like(A)
        chosen=np.array([e[sc]>FIT['gate']for e in examples]) if sc else np.zeros_like(A,bool)
        s=dict(n=int(chosen.sum()),positive=int(sum(chosen&(A>0))),negative=int(sum(chosen&(A<0))),
               gains=int(sum(chosen&(H>0))),losses=int(sum(chosen&(H<0))),
               avg_adv=float(A[chosen].sum()/120),mse=float(np.square(A-vals).mean()))
        results[predictor]=s
    check(results["oof"]["n"]==read(OUT/"fit_report.json")["apply"]["n"],"selection discrepancy")
    total=np.square(A).sum()
    summary=dict(frozen=sha,n=len(A),hit_changes=int(sum(H!=0)),positive_transitions=int(sum(H>0)),
                 square_share=float(np.square(A[H!=0]).sum()/total),predictions=results)
    table("contrast_learnability.csv",examples)
    save(OUT/"learnability.json",summary)
    print(summary)
if __name__=="__main__":run()

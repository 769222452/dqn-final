"""Cross-calibrated, training-only false-alarm accounting. No savings inferred from a mean prediction."""
from bench import D,read,table,check,save,digest,sha
from pathlib import Path
import math
import retention64 as audit, value35, timed39

OUT=D/'reports'/'lower65'
RULES=('original','mean05','lower05','lower00')


def debit(rs):
    check(all(math.isfinite(v) for v in rs),'nonfinite calibration')
    q=(95*(len(rs)+1)+99)//100
    return sorted(rs)[q-1] if q<=len(rs) else math.inf


def parts(splits,i):
    tr=[];ca=[];te=[]
    for k,s in enumerate(splits):
        (te if k==i else ca if k==(i+1)%len(splits) else tr).extend(s)
    sets=[{r['tile'] for r in part} for part in (tr,ca,te)]
    check(all(sets) and sum(map(len,sets))==len(set.union(*sets)),'tiles overlap')
    return tr,ca,te


def trial(sample,f,h,aux):
    for r in sample:
        use=audit.first(r,h,aux)
        v=next(audit.evaluate(r,f,use))
        b=r['base']
        yield dict(seed=v['seed'],tile=v['tile'],fold=f,arm=v['arm'],I=v['I'],T=v['T'],J=v['hit'],
          M_I=b['margin'],M_J=v['margin'],prediction=v['predicted_option_margin'],
          G_I=b['G'],G_J=v['G'],violation_I=b['violation'],violation_J=v['violation'],
          early_I=int(b['time']<1200),early_J=int(v['early']),reject_I=int(b['reason']in audit.REJECT),
          reject_J=int(v['reject']))


def adjust(v,shift):
    value=v['prediction']
    m=None if value is None else value-shift
    return dict(v,lower=None if m is None or not math.isfinite(m) else m,
             unbounded=int(m is not None and not math.isfinite(m)),active=int(m is not None),
             under=int(m is not None and v['M_J']<m),original=0,
             mean05=int(value is not None and value<.05),
             lower05=int(m is not None and m<.05),lower00=int(m is not None and m<0.))


def report(rows,rule):
    check(len(rows)==len({q['seed']for q in rows})>0 and rule in RULES,'duplicate cases')
    alerts=[r for r in rows if r[rule]]
    active=[r for r in rows if r['active']]
    check(all(r['active'] for r in alerts),'inactive alert')
    tp=sum(r['M_J']<.05 for r in alerts)
    low=sum(r['M_J']<.05 for r in active)
    hits=sum(r['I'] if r[rule] else r['J'] for r in rows)
    gained=sum(r['I']>r['J']for r in alerts)
    lost=sum(r['I']<r['J']for r in alerts)
    check(hits==sum(r['J']for r in rows)+gained-lost,'bad pairing')
    return dict(method=rule,n=len(rows),active=len(active),under=sum(r['under']for r in active),
       active_low=low,also_low_I=sum(r['M_J']<.05 and r['M_I']<.05 for r in active),
       alerts=len(alerts),tp=tp,fp=len(alerts)-tp,fn=low-tp,
       alert_with_both_low=sum(r['M_J']<.05 and r['M_I']<.05 for r in alerts),
       final_low=sum((r['M_I']if r[rule]else r['M_J'])<.05 for r in rows),hits=hits,
       gained=gained,lost=lost,mean_G=math.fsum(r['G_I']if r[rule]else r['G_J']for r in rows)/len(rows),
       lost_I=sum(not r[rule] and r['J']<r['I']for r in rows),
       uncovered_T=sum((r['I']if r[rule]else r['J'])<r['T']for r in rows),
       new_adverse=sum(any(r[k+'_I']>r[k+'_J']for k in ('early','violation','reject'))for r in alerts))


def main():
    _,rows,ids=timed39.data(audit.fit.GROUPS)
    check(read(D/'freeze/timing.json')['training']==ids and len(rows)==868,'training registry')
    split=[test for _,_,test in value35.folds(rows)]
    diagnostics=[];cases=[]
    for i in range(len(split)):
        tr,ca,te=parts(split,i)
        h=audit.fit.model(tr);aux=audit.fit_aux(tr)
        errors=[x['prediction']-x['M_J'] for x in trial(ca,i,h,aux) if x['prediction'] is not None]
        q=debit(errors)
        z=[adjust(x,q) for x in trial(te,i,h,aux)]
        diagnostics.append(dict(fold=i,n_train=len(tr),n_calibration=len(ca),n_active_calibration=len(errors),
               n_eval=len(te),active=sum(r['active'] for r in z),residual=q if math.isfinite(q) else None,
               under=sum(r['under'] for r in z)))
        cases.extend(z)
    check(len(cases)==len(rows),'denominator')
    results=[report(cases,m)for m in RULES]
    for k,v in [('cases',cases),('folds',diagnostics),('summary',results)]:table(OUT/(k+'.csv'),v)
    save(OUT/'receipt.json',dict(registration=sha((D/'LOWER65_ZH.md').read_bytes()),
       source=digest(ids),code=sha(Path(__file__).read_bytes()),audit=sha(Path(audit.__file__).read_bytes()),
       files={k:sha((OUT/k).read_bytes())for k in ('cases.csv','folds.csv','summary.csv')}))
    for r in results: print(*(r[k]for k in ('method','active','active_low','tp','fp','fn','hits','gained','lost','final_low')))


if __name__=='__main__':main()

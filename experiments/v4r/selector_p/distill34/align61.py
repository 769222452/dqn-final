"""Training-only cross-fitted study of real action credit. No deployment artifacts."""
from bench import D, read, readt, save, check, digest, table, sha, np
from pathlib import Path
import math
import timed39 as timed, bridge39 as bridge, contrast39 as cv, transfer39, value35
from sparse39 import outcome

GROUPS=['historical','rescue_fit','fresh_fit']
ROOT=D/'reports'/'align61'
BAD={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}


def align(r):
    if 'catch' not in r['menu'].get(12,[]):return r
    if timed.offline(r,'catch',0.)=='catch':return r
    check(r['reference'].get(12)!='catch','reference treatment changed')
    for a in ('catch','catch_later'):
        z=outcome(r,a)
        check(math.isfinite(z['G']),'bad evidence')
    # Keep original records unchanged. Use the label for the actual substance of this one option.
    return dict(r,trials=dict(r['trials'],catch=r['trials']['catch_later']))


def model(rows):
    return transfer39.disable_outcome_auxiliary(cv.fit(rows))


def evaluate(h,r):
    a=timed.offline(r,bridge.offline(h,r,'increment'),0.)
    return a or 'I',outcome(r,a)


def compare(group,r,raw,alt):
    a,x=evaluate(raw,r)
    b,y=evaluate(alt,r)
    old,teacher=r['base']['hit'],r['teacher']['hit']
    return dict(seed=r['seed'],fold=group,tile=r['tile'],source=r['group'],I=old,T=teacher,
          original=a,aligned=b,hit0=x['hit'],hit1=y['hit'],G0=x['G'],G1=y['G'],
          win=int(y['hit']>x['hit']),loss=int(y['hit']<x['hit']),
          new_early=int(y['time']<1200<=x['time']),
          new_violation=int(y['violation']>x['violation']),
          new_reject=int(y['reason']in BAD and x['reason']not in BAD))


def summarize(rows):
    n=len(rows)
    check(n==len({x['seed']for x in rows})>0,'duplicate evidence')
    out=dict(n=n,decisions_changed=sum(x['original']!=x['aligned']for x in rows),
        **{k:sum(x[k] for x in rows) for k in ('I','T','win','loss','new_early','new_violation','new_reject')})
    for i,s in enumerate(('original','aligned')):
        hits=lambda x:x['hit'+str(i)]
        out[s+'_hits']=sum(map(hits,rows))
        out[s+'_G']=math.fsum(x['G'+str(i)]for x in rows)/n
        for k in 'IT':out[s+'_lost_'+k]=sum(hits(x)<x[k]for x in rows)
        out[s+'_rescued_both_misses']=sum(hits(x) and not x['I']and not x['T']for x in rows)
    check(out['win']-out['loss']==out['aligned_hits']-out['original_hits'],'paired scores')
    return out


def main():
    f=read(D/'freeze/timing.json')
    spec,rows,ids=timed.data(GROUPS)
    check(ids==f['training'] and digest(spec)==digest(f['policy']['controller']['spec']) and
          len(rows)==f['description']['n']==868 and f['policy']['cut']==0.,'training bank')
    swap=[r for r in rows if align(r) is not r]
    counts={k:sum(r['trials'][k]['status']=='MEASURED'for r in swap) for k in ('catch','catch_later')}
    out=[]
    for i,tr,te in value35.folds(rows):
        check({x['tile'] for x in tr}.isdisjoint({x['tile']for x in te}),'overlapping tiles')
        h0=model(tr);h1=model([align(x) for x in tr])
        for j in h0:
            check(np.array_equal(h0[j]['x'],h1[j]['x']) and h0[j]['arms'].keys()==h1[j]['arms'].keys(),'different support options')
            for a,v in h0[j]['arms'].items():
                if (j,a)!=(12,'catch'):
                    check(all(np.array_equal(z,h1[j]['arms'][a][k]) for k,z in v.items()),'unrelated coefficient drift')
        out += [compare(i,r,h0,h1)for r in te]
    check(set(x['seed'] for x in out)==set(x['seed']for x in rows),'panel')
    total=summarize(out)
    check(total['original_hits']==743 and total['original_lost_I']==3,'reference fold reproduction')
    stats=[dict(subset='all',**total)]
    for by in ('source','fold'):
        for v in sorted({x[by]for x in out}):stats.append(dict(subset=str(v),**summarize([q for q in out if q[by]==v])))
    table(ROOT/'cases.csv',out)
    table(ROOT/'summary.csv',stats)
    save(ROOT/'receipt.json',dict(n_relabel_options=len(swap),actually_measured=counts,registration=sha((D/'ALIGN61_ZH.md').read_bytes()),
          source=digest(ids),policy=f['policy_sha'],code=sha(Path(__file__).read_bytes()),
          tables={k:sha((ROOT/k).read_bytes()) for k in ('cases.csv','summary.csv')}))
    print('TRAINING ONLY',len(swap),counts,total)


if __name__=='__main__':main()
